"""Offline semantic relation hypotheses; scores are costs, not probabilities.

No ROS calls, camera models, map mutation, or motion. Surface labels provide
positive support only: disconnected semantic table fragments are not proof of
different physical tables.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint


@dataclass
class RelationCandidate:
    index: int
    polygon: object                 # Original grid row/col units, not world XY.
    voxel_count: int
    xy_count: int
    span_m: tuple
    z_range_m: tuple
    margin: float
    quality: float
    accepted: bool
    reason: str
    surface_ids: frozenset = frozenset()


def connected_groups(points):
    """26-neighbour connectivity of integer 3-D voxels, without dilation."""
    if not len(points):
        return []
    parent = np.arange(len(points))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(np.sqrt(3) + 1e-6):
        ra, rb = root(a), root(b)
        parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for i in range(len(points)):
        groups.setdefault(root(i), []).append(i)
    return [np.asarray(group, dtype=int) for group in groups.values()]


def build_relation_candidates(positions, scores, categories, weights, names, cs,
                              filter_candidates=True, infer_surfaces=True):
    """Build hypotheses for exact runtime categories from original voxels.

    Small-object extent limits are explicit heuristics, not learned instance
    recognition. Oversized connected components are retained in diagnostics but
    cannot send a goal when filter_candidates=True. The live nearest/nonoverlap
    search disables these gates and surface inference; it retains every whole
    raw connected component. Components are never split to satisfy size limits.
    """
    positions, scores = np.asarray(positions), np.asarray(scores)
    if (positions.ndim != 2 or positions.shape[1] != 3 or
            scores.ndim != 2 or len(scores) != len(positions) or
            scores.shape[1] < len(categories) or scores.shape[1] < 2 or
            not np.all(np.isfinite(positions)) or
            not np.all(np.isfinite(scores)) or not np.isfinite(cs) or cs <= 0):
        raise ValueError("關係搜尋的原始語意資料或解析度無效。")
    weights = np.asarray(weights)
    if (weights.shape != (len(positions),) or
            not np.all(np.isfinite(weights)) or np.any(weights < 0)):
        raise ValueError("關係搜尋的觀測權重無效。")
    winner = scores.argmax(axis=1)
    # Keep raw table connectivity independent of target/reference labels.
    table_points = (positions[winner == categories.index('table')]
                    if infer_surfaces and 'table' in categories else np.empty((0, 3)))
    surface_tree = cKDTree(table_points[:, :2]) if len(table_points) else None
    surface_labels = np.full(len(table_points), -1, dtype=int)
    for index, group in enumerate(connected_groups(table_points)):
        surface_labels[group] = index
    result = {}
    for name in names:
        if name not in categories:
            raise RuntimeError(f"關係搜尋尚未載入類別：{name}；中止指令。")
        category_id = categories.index(name)
        ids = np.flatnonzero(winner == category_id)
        other = np.max(np.delete(scores[ids], category_id, axis=1), axis=1)
        margins = scores[ids, category_id] - other
        candidates = []
        for index, group in enumerate(connected_groups(positions[ids])):
            points = positions[ids[group]]
            xy = np.unique(points[:, :2], axis=0)
            # Half-cell envelope of the raw core, never the dilated class mask.
            # Convex envelope of actual cell corners avoids miter-buffer
            # spikes at acute angles while remaining conservative for docking.
            corners = (xy[:, None, :] + np.array([
                [-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]))
            polygon = MultiPoint(corners.reshape(-1, 2)).convex_hull
            span = (np.ptp(points, axis=0) + 1) * cs
            margin = float(np.median(margins[group]))
            quality = float((min(len(group)/12, 1) +
                             min(max(margin, 0)/0.2, 1) +
                             min(float(np.median(weights[ids[group]]))/3, 1))/3)
            reason = ''
            if len(group) < 3 or len(xy) < 2:
                reason = '原始觀測點不足，待確認'
            elif margin <= 1e-6 or quality < 0.40:
                reason = '語意或觀測支持不足，待確認'
            # Class-specific priors; a large projected laptop is allowed.
            limits = {'paper cup': (0.45, 0.50), 'laptop': (2.0, 1.20)}
            if name in limits:
                max_xy, max_z = limits[name]
                if max(span[:2]) > max_xy + 1e-9 or span[2] > max_z + 1e-9:
                    reason = '原始區塊尺寸過大，疑似外溢，待確認'
            if not filter_candidates:
                reason = ''
            surface_ids = set()
            if surface_tree is not None:
                # Require nearby table-labelled voxels at/below the core's
                # bottom. Equal heights alone do not imply the same table.
                nearby = set()
                for point in xy:
                    nearby.update(surface_tree.query_ball_point(point, 0.20/cs))
                if nearby:
                    nearby = np.asarray(sorted(nearby), dtype=int)
                    dz = (points[:, 2].min() - table_points[nearby, 2])*cs
                    nearby = nearby[(dz >= -cs) & (dz <= 0.20)]
                    labels, counts = np.unique(surface_labels[nearby], return_counts=True)
                    surface_ids.update(int(label) for label, count in zip(labels, counts)
                                       if count >= 3)
            candidates.append(RelationCandidate(
                index, polygon, len(group), len(xy), tuple(span),
                (float(points[:, 2].min()*cs), float(points[:, 2].max()*cs)),
                margin, quality, not reason, reason, frozenset(surface_ids)))
        result[name] = candidates
    return result


def rank_relation_pairs(targets, references, cs, near_distance_m):
    """Jointly rank pairs; retain one best reference per distinct target.

    score_m = core gap + support penalty + overlap penalty + height gap
              - optional shared-table evidence bonus.
    All terms are metre-equivalent heuristics, not estimated physical errors.
    """
    pairs = []
    for target in targets:
        if not target.accepted:
            continue
        for reference in references:
            if not reference.accepted:
                continue
            distance = target.polygon.distance(reference.polygon)*cs
            if distance > near_distance_m:
                continue
            overlap = (target.polygon.intersection(reference.polygon).area /
                       min(target.polygon.area, reference.polygon.area))
            z_gap = max(0, target.z_range_m[0]-reference.z_range_m[1],
                        reference.z_range_m[0]-target.z_range_m[1])
            shared_surface = bool(target.surface_ids & reference.surface_ids)
            support_penalty = 0.20*(2-target.quality-reference.quality)
            score = (distance + support_penalty + 0.25*overlap + z_gap -
                     (0.05 if shared_surface else 0))
            pairs.append(dict(target=target.index, reference=reference.index,
                              distance_m=float(distance), score_m=float(score),
                              overlap_fraction=float(overlap), z_gap_m=float(z_gap),
                              support_penalty_m=float(support_penalty),
                              shared_surface=shared_surface))
    pairs.sort(key=lambda pair: (pair['score_m'], pair['target'], pair['reference']))
    best_targets = {}
    for pair in pairs:
        best_targets.setdefault(pair['target'], pair)
    return list(best_targets.values()), pairs
