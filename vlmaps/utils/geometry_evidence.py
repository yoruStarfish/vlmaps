"""Conservative free-space evidence for existing VLMap voxels (no new geometry)."""

import heapq

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def voxel_ids(points, index, cell_size):
    """Use the same truncation and native axes as base_pos2grid_id_3d."""
    rr = index.shape[0] // 2 - np.trunc(points[0] / cell_size).astype(np.int32)
    cc = index.shape[1] // 2 - np.trunc(points[1] / cell_size).astype(np.int32)
    zz = np.trunc(points[2] / cell_size).astype(np.int32)
    valid = ((points[2] >= 0) & (rr >= 0) & (rr < index.shape[0])
             & (cc >= 0) & (cc < index.shape[1]) & (zz >= 0) & (zz < index.shape[2]))
    ids = index[rr[valid], cc[valid], zz[valid]]
    return ids[ids >= 0]


def frame_evidence(depth, intrinsic, camera_tf, index, cell_size, *, pixel_stride=8,
                   min_depth=0.5, max_depth=3.0, max_valid_depth=6.0, surface_margin=0.1,
                   hit_margin_cells=1):
    """Return unique hit/miss IDs per frame, giving a surface hit precedence.

    Sample rays in 3D at <= half a voxel, stopping before measured surfaces.
    Invalid depths provide no free evidence. Valid depths beyond max_depth
    provide free evidence up to max_depth, but never create an endpoint there.
    Only IDs already stored in index are returned; this pass cannot add voxels.
    """
    if pixel_stride < 1 or cell_size <= 0 or not 0 < min_depth < max_depth <= max_valid_depth:
        raise ValueError('Invalid ray sampling or depth bounds')
    if surface_margin < cell_size:
        raise ValueError('Surface margin must be at least one voxel')
    if not isinstance(hit_margin_cells, int) or not 0 <= hit_margin_cells <= 2:
        raise ValueError('Hit margin must be an integer between zero and two voxels')
    yy, xx = np.mgrid[0:depth.shape[0]:pixel_stride, 0:depth.shape[1]:pixel_stride]
    d = depth[::pixel_stride, ::pixel_stride].reshape(-1)
    valid = np.isfinite(d) & (d >= min_depth) & (d <= max_valid_depth)
    d = d[valid].astype(np.float64)
    if not len(d):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    pixel = np.vstack((xx.reshape(-1)[valid] + .5, yy.reshape(-1)[valid] + .5,
                       np.ones(len(d))))
    rays = np.linalg.solve(intrinsic, pixel)
    directions = camera_tf[:3, :3] @ rays
    origin = camera_tf[:3, 3, None]
    endpoints = directions[:, d <= max_depth] * d[d <= max_depth] + origin
    # A surface can move across a voxel boundary through depth/pose rounding.
    # Protect adjacent EXISTING voxels as well; this never inserts geometry.
    hit_ids = []
    for dx in range(-hit_margin_cells, hit_margin_cells + 1):
        for dy in range(-hit_margin_cells, hit_margin_cells + 1):
            for dz in range(-hit_margin_cells, hit_margin_cells + 1):
                shifted = endpoints + np.array([dx, dy, dz])[:, None] * cell_size
                hit_ids.append(voxel_ids(shifted, index, cell_size))
    hits = np.unique(np.concatenate(hit_ids))

    # Z-depth step is adjusted for the longest oblique ray to bound 3D spacing.
    step = cell_size * .5 / np.linalg.norm(rays, axis=0).max()
    steps = np.arange(min_depth, max_depth + step * .1, step)
    stop = np.minimum(d - surface_margin, max_depth)
    free_ids = []
    for offset in range(0, len(steps), 16):
        z = steps[offset:offset + 16]
        ray, sample = np.where(z[None, :] <= stop[:, None])
        points = directions[:, ray] * z[sample] + origin
        ids = voxel_ids(points, index, cell_size)
        if len(ids):
            free_ids.append(np.unique(ids))
    misses = np.unique(np.concatenate(free_ids)) if free_ids else np.empty(0, np.int64)
    return hits, np.setdiff1d(misses, hits, assume_unique=True)


def update_evidence(state, hits, misses, frame, options):
    """Count a voxel at most once per frame; inputs may come from many pixels."""
    hits = np.unique(hits)
    misses = np.setdiff1d(np.unique(misses), hits, assume_unique=True)
    lo, hi = np.log(.1192 / (1 - .1192)), np.log(.971 / (1 - .971))
    for ids, key, probability in [(hits, 'hits', options['hit_probability']),
                                  (misses, 'misses', options['miss_probability'])]:
        state[key][ids] += 1
        state['last_' + key][ids] = frame
        state['log_odds'][ids] = np.clip(
            state['log_odds'][ids] + np.log(probability / (1 - probability)), lo, hi)


def removable_voxels(state, options):
    probability = 1 / (1 + np.exp(-state['log_odds']))
    return ((state['misses'] >= options['min_free_frames'])
            & (probability < options['clear_probability'])
            & (state['last_misses'] > state['last_hits']))


def candidate_mask(original, positions, clearable, grid_size, crop_origin, cell_size,
                   min_height, max_height, fragment_min_cells=60,
                   clear_patch_min_cells=0, clear_patch_opening=0, gaussian_sigma=0):
    """Delete only cells whose EVERY stored voxel in the height band can clear.

    If deleting makes new small fragments, restore only original connecting
    pixels as needed. Unknown/unobserved voxels always block deletion.
    """
    height = positions[:, 2] * cell_size
    band = (height > min_height) & (height < max_height)
    pos = positions[band]
    cells = pos[:, 0] * grid_size + pos[:, 1]
    total = np.bincount(cells, minlength=grid_size ** 2)
    cleared = np.bincount(cells[clearable[band]], minlength=grid_size ** 2)
    can_clear = ((total > 0) & (cleared == total)).reshape(grid_size, grid_size)
    rmin, cmin = crop_origin
    can_clear = can_clear[rmin:rmin + original.shape[0], cmin:cmin + original.shape[1]]
    return stabilize_deletions(original,can_clear,fragment_min_cells,
        clear_patch_min_cells,clear_patch_opening,gaussian_sigma)


def stabilize_deletions(original,can_clear,fragment_min_cells=60,
                       clear_patch_min_cells=0,clear_patch_opening=0,gaussian_sigma=0,
                       fragment_policy='restore',protected=None,observed=None):
    """Keep deletion patches coherent without inflating supported fragments.

    In ``remove`` mode, ``protected`` is a margin around obstacles, whereas
    ``observed`` marks actual occupied cells. Only occupied evidence can exempt
    a small fragment from the area filter. That fragment keeps its measured
    size: the minimum area is never a quota for adding original pixels back.
    Callers without a separate observation mask retain the old protected-mask
    interpretation. The legacy ``restore`` mode is unchanged.
    """
    original=np.asarray(original,bool)
    can_clear=np.asarray(can_clear,bool)
    if original.ndim!=2 or original.shape!=can_clear.shape:
        raise ValueError('Deletion evidence must use the same grid as the original mask')
    for mask in (protected,observed):
        if mask is not None and np.asarray(mask).shape!=original.shape:
            raise ValueError('Protection and occupancy evidence must use the original grid')
    support=observed if observed is not None else protected
    if support is not None:
        support=np.asarray(support,bool)
    if observed is not None:
        # Occupancy wins if a caller supplies contradictory masks, just as a
        # depth endpoint wins over a miss in the per-frame evidence update.
        can_clear=can_clear & ~support
    proposed = (original & can_clear).astype(np.uint8)
    if clear_patch_opening > 0:
        proposed = cv2.morphologyEx(proposed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8),
                                    iterations=clear_patch_opening)
    if clear_patch_min_cells > 0:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(proposed)
        keep = np.zeros(count, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= clear_patch_min_cells
        proposed = keep[labels]
    proposed = proposed.astype(bool)
    result = original & ~proposed
    if gaussian_sigma > 0 and proposed.any():
        # Keep the old smoothing style as a veto on ragged deletions. It may
        # restore original cells, never add pixels or remove unproven cells.
        h, w = original.shape
        large = cv2.resize(result.astype(float), (w * 2, h * 2))
        smooth = gaussian_filter(large, sigma=gaussian_sigma, truncate=3) > .5
        smooth = cv2.resize(smooth.astype(float), (w, h)) > 0
        result = original & ~(proposed & ~smooth)
    if fragment_policy not in ('restore','remove'):
        raise ValueError('Unknown fragment policy')
    if fragment_min_cells > 0 and fragment_policy=='remove':
        count,labels,stats,_=cv2.connectedComponentsWithStats(result.astype(np.uint8))
        for child in range(1,count):
            if stats[child,cv2.CC_STAT_AREA]>=fragment_min_cells: continue
            fragment=labels==child
            if support is None or not np.any(fragment&support):
                result[fragment]=False
    elif fragment_min_cells > 0:
        _, parents, parent_stats, _ = cv2.connectedComponentsWithStats(original.astype(np.uint8))
        count, children, stats, _ = cv2.connectedComponentsWithStats(result.astype(np.uint8))
        affected = set()
        for child in range(1, count):
            if stats[child, cv2.CC_STAT_AREA] >= fragment_min_cells:
                continue
            y, x = np.argwhere(children == child)[0]
            parent = parents[y, x]
            if stats[child, cv2.CC_STAT_AREA] < min(
                    fragment_min_cells, parent_stats[parent, cv2.CC_STAT_AREA]):
                affected.add(int(parent))
        for parent in affected:
            x, y, w, h, area = parent_stats[parent]
            allowed = parents[y:y + h, x:x + w] == parent
            local = result[y:y + h, x:x + w]
            minimum = min(fragment_min_cells, area)
            if int(local[allowed].sum()) < minimum:
                local[allowed] = True
                continue
            count, labels, sizes, _ = cv2.connectedComponentsWithStats(
                (local & allowed).astype(np.uint8))
            big = [i for i in range(1, count) if sizes[i, cv2.CC_STAT_AREA] >= minimum]
            if big:
                anchor = np.isin(labels, big)
            else:
                anchor = labels == (1 + np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
            for child in range(1, count):
                fragment = labels == child
                if sizes[child, cv2.CC_STAT_AREA] >= minimum or np.any(anchor & fragment):
                    continue
                bridge = _original_bridge(allowed, local, fragment, anchor)
                local[bridge] = True
                anchor |= bridge | fragment
    assert not np.any(result & ~original), 'Evidence pass must not add obstacles'
    return result


def _original_bridge(allowed, current, fragment, anchor):
    """Connect a fragment using the fewest restored original obstacle pixels."""
    height, width = allowed.shape
    distance = np.full(allowed.shape, np.inf)
    previous = np.full(allowed.shape, -1, np.int64)
    queue = []
    for y, x in np.argwhere(fragment):
        distance[y, x] = 0
        heapq.heappush(queue, (0., int(y), int(x)))
    end = None
    while queue:
        cost, y, x = heapq.heappop(queue)
        if cost != distance[y, x]:
            continue
        if anchor[y, x]:
            end = (y, x)
            break
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if (dy == dx == 0 or not 0 <= yy < height or not 0 <= xx < width
                        or not allowed[yy, xx]):
                    continue
                # Restoring a cell costs far more than traversing a retained cell.
                new = cost + (0 if current[yy, xx] else 1) + 1e-6
                if new < distance[yy, xx]:
                    distance[yy, xx] = new
                    previous[yy, xx] = y * width + x
                    heapq.heappush(queue, (new, yy, xx))
    if end is None:
        raise ValueError('Original connected component has no path to its anchor')
    bridge = np.zeros(allowed.shape, bool)
    y, x = end
    while True:
        bridge[y, x] = True
        prev = previous[y, x]
        if prev < 0:
            break
        y, x = divmod(int(prev), width)
    return bridge
