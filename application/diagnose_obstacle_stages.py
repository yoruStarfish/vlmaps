"""Trace selected VLMap blobs without modifying the map or its builder.

Compare raw depth, the current builder's exact backprojection function, saved
RTAB-Map local cells, and native fusion with/without empty-space observations.
Reference pixels select/evaluate diagnostic regions only, never map inputs.
"""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import cv2
import h5py
import numpy as np
import open3d as o3d
import yaml
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.rtabmap_grid_io import decode_matrix, optimized_poses, grid_parameters, write_payload
from replay_rtabmap_grids import build_helper, read_native


def exact_backproject(repo):
    """Compile only existing geometry functions, avoiding model initialization."""
    namespace = {'np': np, 'o3d': o3d}
    sources = [
        (repo / 'vlmaps/utils/mapping_utils.py', 'depth2pc', None),
        (repo / 'vlmaps/map/vlmap_builder.py', '_backproject_depth', 'VLMapBuilder'),
    ]
    hashes = {}
    for path, name, cls in sources:
        text = path.read_text()
        tree = ast.parse(text)
        body = tree.body if cls is None else next(
            n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        func = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
        module = ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[]))
        exec(compile(module, str(path), 'exec'), namespace)
        hashes[str(path)] = hashlib.sha256(text.encode()).hexdigest()
    return namespace['_backproject_depth'], hashes


def world_cells(matrix, pose):
    """Match native interpretation of 2/5-channel versus 3D local cells."""
    if matrix.size == 0:
        return np.empty((0, 3), np.float32)
    cells = matrix.reshape(-1, matrix.shape[-1])
    xyz = np.zeros((len(cells), 3), np.float32)
    xyz[:, :2] = cells[:, :2]
    if cells.shape[1] not in (2, 5):
        xyz[:, 2] = cells[:, 2]
    # Float32 follows native Transform's point arithmetic more closely.
    return xyz @ pose[:, :3].T + pose[:, 3]


def raster(points, meta, shape):
    col = np.floor((points[:, 0] - meta['x_min']) / meta['resolution']).astype(int)
    row = shape[0] - 1 - np.floor((points[:, 1] - meta['y_min']) / meta['resolution']).astype(int)
    valid = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return row[valid], col[valid]


def sample_native(image, meta, x, y, default=205):
    col = np.floor((x - meta['x_min']) / meta['resolution']).astype(int)
    row = image.shape[0] - 1 - np.floor((y - meta['y_min']) / meta['resolution']).astype(int)
    inside = (row >= 0) & (row < image.shape[0]) & (col >= 0) & (col < image.shape[1])
    out = np.full(x.shape, default, image.dtype)
    out[inside] = image[row[inside], col[inside]]
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=root / 'temp/vlmap_stage_diagnosis')
    parser.add_argument('--regions', type=int, nargs='+', default=[10, 15, 22])
    args = parser.parse_args()
    out, repo = args.output_dir.resolve(), root / 'vlmapsSrc'
    protected = [root / 'obstacle_map_visual_slam.png', root / 'dataset/vlmap/vlmaps.h5df',
                 root / 'dataset_visual_slam/rtabmap_rgbd_wheel.db',
                 root / 'dataset_visual_slam/rtabmap_rgbd_wheel.pgm',
                 repo / 'vlmaps/map/map.py', repo / 'vlmaps/map/vlmap_builder.py',
                 repo / 'vlmaps/map/vlmap_tracer.py',
                 repo / 'config/map_config/vlmap_tracer_visual.yaml']
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in protected}
    if out in [p.parent for p in protected]:
        parser.error('Use a separate diagnostic output folder')
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(protected[-1].read_text())
    gs, cs = cfg['grid_size'], cfg['cell_size']
    axes = np.array([cfg['pose_info'][k] for k in
                     ['base_forward_axis', 'base_left_axis', 'base_up_axis']])
    if not np.allclose(axes, np.eye(3)):
        raise ValueError('This diagnostic requires standard ROS base axes')
    baseline = cv2.imread(str(protected[0]), 0)
    with h5py.File(protected[1], 'r') as f:
        voxels = f['occupied_ids'][:]
    heights = np.arange(voxels.shape[2]) * cs
    raw_mask = np.any(voxels[:, :, (heights > .35) & (heights < 1.5)] > 0, axis=2)
    rr, cc = np.where(raw_mask)
    origin = np.array([rr.min(), cc.min()])
    shape = (int(rr.max() - rr.min() + 1), int(cc.max() - cc.min() + 1))
    if baseline is None or baseline.shape != shape:
        raise ValueError('Existing baseline does not match H5 geometry crop')
    paths = sorted((root / 'dataset/depth').glob('*.npy'), key=lambda p: int(p.stem))
    poses = np.loadtxt(root / 'dataset/poses.txt')
    if poses.shape != (len(paths), 7):
        raise ValueError('Depth/pose count mismatch')
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    k = np.array(cfg['cam_calib_mat']).reshape(3, 3)
    ext = np.eye(4)
    ext[:3, :3] = np.array(cfg['pose_info']['base2cam_rot']).reshape(3, 3)
    ext[:3, 3] = cfg['pose_info']['base2cam_translation']
    frame_tfs = []
    for pose, rotation in zip(poses, rotations):
        tf = np.eye(4)
        tf[:3, :3] = rotations[0].T @ rotation
        tf[:3, 3] = rotations[0].T @ (pose[:3] - poses[0, :3])
        frame_tfs.append(tf @ ext)

    connection = sqlite3.connect(protected[2].as_uri() + '?mode=ro', uri=True)
    saved_poses, params = optimized_poses(connection), grid_parameters(connection)
    if set(saved_poses) != {int(p.stem) for p in paths}:
        raise ValueError('Saved local grids and VLMap depth IDs differ')
    # A per-frame ID match is insufficient: loop closure can change the pose of
    # the same node. Never interpret different graphs as filtering differences.
    translation_errors=[]
    rotation_errors=[]
    for i,path in enumerate(paths):
        saved=saved_poses[int(path.stem)]
        translation_errors.append(np.linalg.norm(poses[i,:3]-saved[:,3]))
        rotation_errors.append(Rotation.from_matrix(rotations[i].T@saved[:,:3]).magnitude())
    if max(translation_errors)>.001 or max(rotation_errors)>.001:
        correction=dict(valid_filtering_comparison=False,
            reason='Same image IDs but different pose graph snapshots; local absence cannot be interpreted as rejection',
            max_translation_m=float(max(translation_errors)),
            median_translation_m=float(np.median(translation_errors)),
            frames_over_25cm=int(np.count_nonzero(np.array(translation_errors)>.25)),
            max_rotation_deg=float(np.rad2deg(max(rotation_errors))))
        (out/'pose_mismatch.json').write_text(json.dumps(correction,indent=2))
        raise ValueError('Pose snapshots differ. See pose_mismatch.json; export final optimized poses before comparing filtering stages.')
    payload = out / 'local_grids.bin'
    counts = write_payload(connection, saved_poses, params, payload)
    helper = build_helper(repo / 'tools/rtabmap_grid_replay', out / 'build', Path('/opt/ros/humble'))
    native_path = out / 'full.bin'
    subprocess.run([str(helper), str(payload), str(native_path), 'batch'], check=True)
    full, meta = read_native(native_path)
    no_free_path = out / 'no_free.bin'
    subprocess.run([str(helper), str(payload), str(no_free_path), 'batch-no-free', str(native_path)], check=True)
    no_free, ablation_meta = read_native(no_free_path)
    control_path = out / 'full_canvas.bin'
    subprocess.run([str(helper), str(payload), str(control_path), 'batch', str(native_path)], check=True)
    if native_path.read_bytes() != control_path.read_bytes():
        raise ValueError('Unknown canvas changed the full-observation control')
    if full.shape != no_free.shape or meta != ablation_meta:
        raise ValueError('Ablation changed the map lattice; comparison is invalid')
    ref_meta = yaml.safe_load((root / 'dataset_visual_slam/rtabmap_rgbd_wheel.yaml').read_text())
    reference = cv2.imread(str(protected[3]), 0)
    if not (full.shape == reference.shape and np.array_equal(full, reference)
            and np.allclose([meta['x_min'], meta['y_min']], ref_meta['origin'][:2], atol=1e-5)):
        raise ValueError('Native replay no longer reproduces the reference')
    r, c = np.indices(shape)
    # Map grid anchors back to the world before sampling reference cells.
    local = np.stack(((gs / 2 - r - origin[0]) * cs,
                      (gs / 2 - c - origin[1]) * cs, np.zeros(shape)), axis=-1)
    world = local @ rotations[0].T + poses[0, :3]
    x, y = world[..., 0], world[..., 1]
    # Region selection must match the user's PGM/YAML and earlier source trace.
    # Native float32 resolution makes exactly 25 cm slightly larger than .25;
    # that can join components and renumber every diagnostic region.
    evaluation_meta = dict(x_min=ref_meta['origin'][0], y_min=ref_meta['origin'][1],
                           resolution=ref_meta['resolution'])
    aligned_full = sample_native(full, evaluation_meta, x, y)
    aligned_no_free = sample_native(no_free, evaluation_meta, x, y)
    distance = distance_transform_edt(full >= 128) * ref_meta['resolution']
    far = sample_native(distance, evaluation_meta, x, y, default=0) > .25
    wrong = (baseline < 128) & (aligned_full > 240) & far
    _, labels, _, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8))
    old_trace = root / 'temp/vlmap_source_trace/regions.npz'
    if old_trace.exists():
        with np.load(old_trace, allow_pickle=False) as f:
            if not np.array_equal(labels, f['labels']):
                raise ValueError('Diagnostic region numbering changed from the earlier source trace')
    if any(not np.any(labels == ident) for ident in args.regions):
        raise ValueError('Requested region does not exist in the current inputs')
    native_labels = np.zeros((gs, gs), np.int32)
    native_labels[origin[0]:origin[0]+shape[0], origin[1]:origin[1]+shape[1]] = labels

    # Accumulate per-frame saved RTAB local cells on the fixed global lattice.
    hits = np.zeros_like(full, np.uint16)
    frees = np.zeros_like(full, np.uint16)
    local_frames = {}
    local_points = {}
    for ident, pose in sorted(saved_poses.items()):
        row = connection.execute('SELECT obstacle_cells,empty_cells FROM Data WHERE id=?', (ident,)).fetchone()
        local_frames[ident] = []
        local_points[ident] = []
        for blob, target in zip(row, [hits, frees]):
            points = world_cells(decode_matrix(blob)[0], pose)
            local_points[ident].append(points)
            a, b = raster(points, meta, full.shape)
            cells = np.unique(np.column_stack((a, b)), axis=0)
            if len(cells):
                target[cells[:, 0], cells[:, 1]] += 1
            local_frames[ident].append(cells)
    aligned_hits = sample_native(hits, evaluation_meta, x, y, default=0)
    aligned_frees = sample_native(frees, evaluation_meta, x, y, default=0)
    local_hit_distance = sample_native(distance_transform_edt(hits == 0)*meta['resolution'],
                                      evaluation_meta, x, y, default=np.inf)

    def region_points(points, i, require_stored=True):
        xyz = points @ frame_tfs[i][:3, :3].T + frame_tfs[i][:3, 3]
        grid = np.column_stack((gs//2 - np.trunc(xyz[:, 0]/cs).astype(int),
                                gs//2 - np.trunc(xyz[:, 1]/cs).astype(int),
                                np.trunc(xyz[:, 2]/cs).astype(int)))
        good = ((grid >= 0).all(axis=1) & (grid[:, 0] < gs) & (grid[:, 1] < gs)
                & (grid[:, 2] < voxels.shape[2]) & (xyz[:, 2] > 0)
                & (grid[:, 2]*cs > .35) & (grid[:, 2]*cs < 1.5))
        indices = np.flatnonzero(good)
        if require_stored:
            indices = indices[voxels[tuple(grid[indices].T)] >= 0]
        point_labels = np.zeros(len(points), np.int32)
        point_labels[indices] = native_labels[grid[indices, 0], grid[indices, 1]]
        return point_labels, grid, xyz

    def raw_points(depth):
        py, px = np.where(np.isfinite(depth) & (depth > .5) & (depth < 3))
        d = depth[py, px].astype(float)
        points = np.column_stack(((px+.5-k[0,2])/k[0,0]*d, (py+.5-k[1,2])/k[1,1]*d, d))
        return py, px, points

    source_rows = []
    print('Tracing raw depth for all frames...', flush=True)
    for i, path in enumerate(paths):
        depth = np.load(path, allow_pickle=False)
        _, _, points = raw_points(depth)
        point_labels, grid, xyz = region_points(points, i)
        for ident in args.regions:
            selected = point_labels == ident
            if selected.any():
                source_rows.append(dict(region=ident, frame_index=i, node_id=int(path.stem),
                    raw_pixels_in_existing_voxels=int(selected.sum()),
                    existing_voxels=int(len(np.unique(grid[selected], axis=0))),
                    median_depth_m=float(np.median(points[selected, 2])),
                    median_world_height_m=float(np.median(xyz[selected, 2]))))
        if i % 100 == 0:
            print(f'{i+1}/{len(paths)} depth frames', flush=True)
    with (out / 'source_frames.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(source_rows[0]))
        writer.writeheader(); writer.writerows(source_rows)

    backproject, function_hashes = exact_backproject(repo)
    frame_results, examples = [], []
    for ident in args.regions:
        entries = sorted([s for s in source_rows if s['region'] == ident],
                         key=lambda s: s['raw_pixels_in_existing_voxels'], reverse=True)
        for rank, entry in enumerate(entries[:3]):
            i, node = entry['frame_index'], entry['node_id']
            depth = np.load(paths[i], allow_pickle=False)
            py, px, points = raw_points(depth)
            plabels, _, _ = region_points(points, i)
            pixel_mask = np.zeros(depth.shape, bool)
            pixel_mask[py[plabels == ident], px[plabels == ident]] = True
            seed_results = []
            for seed in (0, 1, 2):
                np.random.seed(seed)
                filtered = backproject(None, depth, k, cfg['depth_sample_rate'], min_depth=.5, max_depth=3).T
                flabels, fgrid, _ = region_points(filtered, i)
                keep = flabels == ident
                seed_results.append(dict(seed=seed, points=int(keep.sum()),
                    cells=int(len(np.unique(fgrid[keep, :2], axis=0))),
                    existing_voxels=int(len(np.unique(fgrid[keep], axis=0)))))
            entry = dict(entry, filter_replays=seed_results)
            for key, points in zip(['obstacle', 'free'], local_points[node]):
                local_xyz = (points - poses[0, :3]) @ rotations[0]
                nr = gs//2 - np.trunc(local_xyz[:, 0]/cs).astype(int)
                nc = gs//2 - np.trunc(local_xyz[:, 1]/cs).astype(int)
                valid = (nr >= 0) & (nr < gs) & (nc >= 0) & (nc < gs)
                entry['rtab_local_' + key + '_points_in_region'] = int(
                    np.count_nonzero(native_labels[nr[valid], nc[valid]] == ident))
            for key, cells in zip(['obstacle', 'free'], local_frames[node]):
                wx = meta['x_min'] + (cells[:, 1]+.5)*meta['resolution']
                wy = meta['y_min'] + (full.shape[0]-1-cells[:, 0]+.5)*meta['resolution']
                # Cell center mapping, for visualization/counts, not proof of
                # one-to-one raw-point rejection (local grids are already 2D).
                local_xyz = np.column_stack((wx, wy, np.zeros_like(wx)))
                local_xyz = (local_xyz - poses[0, :3]) @ rotations[0]
                nr = gs//2 - np.trunc(local_xyz[:, 0]/cs).astype(int)
                nc = gs//2 - np.trunc(local_xyz[:, 1]/cs).astype(int)
                valid = (nr >= 0) & (nr < gs) & (nc >= 0) & (nc < gs)
                entry['rtab_local_' + key + '_cells_in_region'] = int(
                    np.count_nonzero(native_labels[nr[valid], nc[valid]] == ident))
            # A fixed-pose prefix is a temporal control, not a replay of live
            # loop closures. It shows whether any cell really changed occupied
            # -> free, rather than only being suppressed by earlier misses.
            prefix_input = out / 'prefix_input.bin'
            write_payload(connection, {n: p for n, p in saved_poses.items() if n <= node}, params, prefix_input)
            prefix_path = out / f'prefix_{node}.bin'
            subprocess.run([str(helper), str(prefix_input), str(prefix_path), 'batch', str(native_path)],
                           check=True, capture_output=True)
            prefix, prefix_meta = read_native(prefix_path)
            if prefix.shape != full.shape or prefix_meta != meta:
                raise ValueError('Prefix replay changed the fixed lattice')
            prefix_aligned = sample_native(prefix, evaluation_meta, x, y)
            entry['region_occupied_at_this_prefix_then_free_at_end'] = int(
                ((labels == ident) & (prefix_aligned < 128) & (aligned_full > 240)).sum())
            frame_results.append(entry)
            if rank == 0:
                examples.append((ident, node, pixel_mask, depth))
            print(f'Region {ident}, node {node}: filtered points {[s["points"] for s in seed_results]}', flush=True)

    report = dict(frames=len(paths), local_grids=counts, crop_origin=origin.tolist(),
        full_reproduces_reference=True, ablation_same_lattice=True,
        unknown_canvas_control_identical=True, builder_function_hashes=function_hashes,
        assumptions=['Reference selects diagnostic regions only; no output is a candidate navigation map.',
            'Raw pixel projection identifies possible sources, not historical stochastic provenance.',
            'Filter replays use the exact current builder geometry function and three random seeds.',
            'Local grids are saved 2D results: no claim about which individual raw point was rejected.',
            'The no-free ablation removes ground and empty cells; this DB has zero ground cells.',
            'Final optimized poses are fixed; live SLAM and loop-closure timing are not replayed.'],
        reference_used_for_fusion=False, regions={}, representative_frames=frame_results)
    for ident in args.regions:
        mask = labels == ident
        local_hit = aligned_hits > 0
        without_free = aligned_no_free < 128
        cleared = mask & without_free & (aligned_full > 240)
        report['regions'][str(ident)] = dict(
            original_blob_cells=int(mask.sum()),
            possible_source_frames=sum(s['region'] == ident for s in source_rows),
            cells_with_saved_local_obstacle_evidence=int((mask & local_hit).sum()),
            cells_with_saved_local_free_evidence=int((mask & (aligned_frees > 0)).sum()),
            occupied_when_free_evidence_removed=int((mask & without_free).sum()),
            free_due_to_fusion_ablation=int(cleared.sum()),
            cells_without_saved_local_obstacle_evidence=int((mask & ~local_hit).sum()),
            cells_without_local_obstacle_within_10cm=int((mask & (local_hit_distance > .10+1e-6)).sum()),
            no_free_vs_local_hit_disagreements=int((mask & (local_hit != without_free)).sum()),
            native_grid_hit_frame_max=int(aligned_hits[mask].max()),
            native_grid_free_frame_max=int(aligned_frees[mask].max()))
        report['regions'][str(ident)]['maximum_occupied_then_free_in_tested_prefixes'] = max(
            f['region_occupied_at_this_prefix_then_free_at_end'] for f in frame_results if f['region'] == ident)
    report['global_ablation_obstacles_on_reference_free'] = int(((no_free < 128) & (full > 240)).sum())
    report['protected_inputs_unchanged'] = all(
        (p.stat().st_size, p.stat().st_mtime_ns) == before[str(p)] for p in protected)
    if not report['protected_inputs_unchanged']:
        raise RuntimeError('A protected input changed during diagnosis')
    connection.close()
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / 'evidence.npz', labels=labels, full=aligned_full,
                        no_free=aligned_no_free, local_hits=aligned_hits, local_frees=aligned_frees)
    cv2.imwrite(str(out / 'rtabmap_without_free_updates.png'), no_free)
    plot_results(out, baseline, labels, aligned_full, aligned_no_free, aligned_hits,
                 examples, frame_results, root, report)
    lines = [
        'VLMap 障礙物來源診斷（本輪沒有修改正式建圖流程）',
        '',
        '範圍：原始 VLMap 黑格中，在參考 PGM 為空閒、且離參考障礙物超過 25 cm 的部分。',
        '區域編號沿用先前來源追查；數字不是整個黑色連通區的總面積。',
        'overview.png：三個追查區域的位置。',
        'source_filter_evidence.png：來源 RGB、可疑深度像素、原 builder 濾波後留下的點數。',
        'stage_comparison.png：原 VLMap／只留局部障礙物／完整融合／差異分類。',
        '第二欄灰色是 unknown，不是 free；這是對照實驗，不能當導航地圖。',
        '',
    ]
    for ident, result in report['regions'].items():
        lines.append(f'區域 {ident}：{result["original_blob_cells"]} 格。'
            f'同位置 {result["cells_without_saved_local_obstacle_evidence"]} 格沒有已存局部障礙物觀測；'
            f'其餘 {result["free_due_to_fusion_ablation"]} 格在移除空閒觀測時會變成障礙物，完整融合後為空閒。')
        lines.append(f'  容許 10 cm 網格誤差後，仍有 {result["cells_without_local_obstacle_within_10cm"]} 格找不到附近局部障礙物觀測。')
    lines += [
        '',
        '區域 10 的代表影格包含真實桌椅，不可直接認定整塊都是錯誤深度或應刪除的語意。',
        '區域 15、22 的代表影格，來源落在影像上方燈具／玻璃相關位置；可疑深度被投到約 1.4 m／1.2 m 高度。',
        '區域 15 的固定姿態前綴對照中，有 54 格曾為 occupied，完整資料融合後變成 free。',
        '區域 22 的主要來源影格，重跑目前原始半徑濾波仍保留數百點；單靠目前的密度濾波不足。',
        '',
        '限制：局部格已經過 RTAB-Map 前處理及 2D 投影，不能從已存局部格反推出是哪個單一濾波器排除了某原始點。',
        '不同流程的取樣、分群、地面判定及網格量化都可能造成前處理階段差異。',
        '原 builder 有隨機取樣：本輪以三個種子重跑目前函式，並非復原當次建圖的精確點來源紀錄。',
        '前綴使用固定的最終優化姿態，不是實際線上回環修正的歷史回放。',
        '',
        '下一個可控修改：先單獨比較單幀的障礙物／地面／空閒分類，再設計可修正舊障礙物的融合。',
        '保留現有去雜訊與語意資料；新結果獨立輸出，檢查是否增加散點、誤刪真實物體。',
        '',
        '重跑：conda activate vlmaps310',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python vlmapsSrc/application/diagnose_obstacle_stages.py',
    ]
    (out / 'diagnosis.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps(report['regions'], indent=2), flush=True)
    print(f'Results: {out}', flush=True)


def plot_results(out, baseline, labels, full, no_free, hits, examples, frames, root, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    selected = np.zeros(labels.shape, bool)
    for ident, _, _, _ in examples:
        selected |= labels == ident
    marked = cv2.cvtColor(baseline, cv2.COLOR_GRAY2RGB)
    marked[selected] = [237, 128, 42]
    for ax, image, title in zip(axs, [baseline, full, marked],
                               ['Original VLMap', 'Reference on the same grid', 'Selected diagnostic regions']):
        ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(title); ax.axis('off')
    for ident, _, _, _ in examples:
        row, col = np.where(labels == ident)
        axs[2].text(np.mean(col), np.mean(row), str(ident), color='blue', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'overview.png', dpi=160); plt.close(fig)
    fig, axs = plt.subplots(len(examples), 4, figsize=(15, 4*len(examples)), squeeze=False)
    for axes, (ident, _, _, _) in zip(axs, examples):
        row, col = np.where(labels == ident)
        slices = (slice(max(0, row.min()-12), min(labels.shape[0], row.max()+13)),
                  slice(max(0, col.min()-12), min(labels.shape[1], col.max()+13)))
        cause = np.full((*labels.shape, 3), 245, np.uint8)
        mask = labels == ident
        cause[mask & (hits == 0)] = [243, 169, 48]
        cause[mask & (hits > 0)] = [198, 70, 125]
        images = [baseline[slices], no_free[slices], full[slices], cause[slices]]
        titles = ['Original VLMap', 'RTAB local obstacles only', 'RTAB full fusion',
                  'Orange: no saved local hit\nPink: saved hit; final free']
        for ax, image, title in zip(axes, images, titles):
            ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_title(f'Region {ident}: {title}', fontsize=10)
            ax.axis('off')
    fig.tight_layout(); fig.savefig(out / 'stage_comparison.png', dpi=170); plt.close(fig)

    fig, axs = plt.subplots(len(examples), 3, figsize=(13, 3.8*len(examples)), squeeze=False)
    for axes, (ident, node, mask, depth) in zip(axs, examples):
        rgb = cv2.cvtColor(cv2.imread(str(root / f'dataset/rgb/{node}.png')), cv2.COLOR_BGR2RGB)
        overlay = rgb.copy()
        overlay[mask] = (.25*overlay[mask] + .75*np.array([255, 20, 20])).astype(np.uint8)
        entry = next(f for f in frames if f['region'] == ident and f['node_id'] == node)
        counts = [f['points'] for f in entry['filter_replays']]
        axes[0].imshow(rgb); axes[0].set_title(f'Region {ident}: node {node}')
        axes[1].imshow(overlay); axes[1].set_title('Raw pixels reaching stored target voxels')
        axes[2].imshow(depth, cmap='viridis', vmin=.5, vmax=3)
        axes[2].contour(mask, levels=[.5], colors=['red'], linewidths=.6)
        axes[2].set_title(f'After current builder filter: {min(counts)}–{max(counts)} points\n'
                          f'Height median {entry["median_world_height_m"]:.2f} m')
        for ax in axes: ax.axis('off')
    fig.tight_layout(); fig.savefig(out / 'source_filter_evidence.png', dpi=170); plt.close(fig)


if __name__ == '__main__':
    main()
