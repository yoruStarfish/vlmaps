"""Make a deletion-only VLMap obstacle candidate without building LSeg features.

Raw RGB-D and final base poses provide 3D visibility evidence. The RTAB-Map
reference is used only for evaluation, never to choose which cells to remove.
Outputs are diagnostics, not an automatically installed navigation map.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import h5py
import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.geometry_evidence import (
    candidate_mask, frame_evidence, removable_voxels, update_evidence,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_options(o):
    if not (0 < o['min_depth'] < o['max_depth'] <= o['max_valid_depth']):
        raise ValueError('Require 0 < min_depth < max_depth <= max_valid_depth')
    if not (.5 < o['hit_probability'] < 1 and 0 < o['miss_probability'] < .5):
        raise ValueError('Hits must increase occupancy, misses must decrease it')
    if not (0 < o['clear_probability'] < .5 and o['min_free_frames'] >= 1):
        raise ValueError('Clearing requires conservative probability and frame thresholds')
    if o['pixel_stride'] < 1 or not 0 <= o['min_height'] < o['max_height']:
        raise ValueError('Invalid pixel stride or obstacle height band')
    for key in ['pixel_stride', 'min_free_frames', 'fragment_min_cells',
                'clear_patch_min_cells', 'clear_patch_opening', 'hit_margin_cells']:
        if not isinstance(o[key], int) or o[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')


def evaluate(reference_yaml, original, candidate, origin, cfg, first_pose):
    """Reference affects this report only. Keep VLMap's native row/column axes."""
    meta = yaml.safe_load(reference_yaml.read_text())
    ref = cv2.imread(str(reference_yaml.parent / meta['image']), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise ValueError('Cannot read reference image')
    rr, cc = np.indices(original.shape)
    local = np.stack(((cfg['grid_size'] / 2 - rr - origin[0]) * cfg['cell_size'],
                      (cfg['grid_size'] / 2 - cc - origin[1]) * cfg['cell_size'],
                      np.zeros_like(rr)), axis=-1)
    world = local @ Rotation.from_quat(first_pose[3:]).as_matrix().T + first_pose[:3]
    xy = world[..., :2] - np.asarray(meta['origin'][:2])
    yaw = meta['origin'][2]
    xy = xy @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    col = np.floor(xy[..., 0] / meta['resolution']).astype(int)
    row = ref.shape[0] - 1 - np.floor(xy[..., 1] / meta['resolution']).astype(int)
    inside = (row >= 0) & (row < ref.shape[0]) & (col >= 0) & (col < ref.shape[1])
    aligned = np.full(original.shape, 205, np.uint8)
    aligned[inside] = ref[row[inside], col[inside]]
    distance = distance_transform_edt(ref >= 128) * meta['resolution']
    far = np.zeros(original.shape, bool)
    far[inside] = distance[row[inside], col[inside]] > .25
    ref_free = (aligned > 240) & far
    near_obstacle = inside & ~far & (aligned != 205)
    return aligned, {
        'original_obstacles_in_reference_free_far_from_walls': int((original & ref_free).sum()),
        'candidate_obstacles_in_reference_free_far_from_walls': int((candidate & ref_free).sum()),
        'removed_near_reference_obstacles': int((original & ~candidate & near_obstacle).sum()),
        'removed_on_reference_occupied_cells': int((original & ~candidate & (aligned < 128)).sum()),
        'reference_used_for_clearing': False,
    }


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=root / 'dataset')
    parser.add_argument('--config', type=Path, default=root / 'vlmapsSrc/config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--options', type=Path, default=root / 'vlmapsSrc/config/geometry_evidence.yaml')
    parser.add_argument('--baseline', type=Path, default=root / 'obstacle_map_visual_slam.png')
    parser.add_argument('--reference', type=Path, default=root / 'dataset_visual_slam/rtabmap_rgbd_wheel.yaml')
    parser.add_argument('--output-dir', type=Path, default=root / 'temp/vlmap_geometry_evidence')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    options = yaml.safe_load(args.options.read_text())
    validate_options(options)
    if cfg['pose_info']['pose_type'] != 'mobile_base' or cfg['pose_info']['rot_type'] != 'quat':
        raise ValueError('This pass requires mobile-base quaternion poses')
    axes = np.array([cfg['pose_info'][key] for key in
                     ['base_forward_axis', 'base_left_axis', 'base_up_axis']])
    if not np.allclose(axes, np.eye(3)):
        raise ValueError('This pass currently requires standard ROS base axes')
    paths = sorted((args.data / 'depth').glob('*.npy'), key=lambda p: int(p.stem))
    rgb_ids = {p.stem for p in (args.data / 'rgb').glob('*.png')}
    poses = np.loadtxt(args.data / 'poses.txt', ndmin=2)
    if not paths or poses.shape != (len(paths), 7) or {p.stem for p in paths} != rgb_ids:
        raise ValueError('Require matching numeric RGB/depth IDs and one 7-value pose per frame')
    if not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-3):
        raise ValueError('Invalid poses/quaternions')
    baseline = cv2.imread(str(args.baseline), cv2.IMREAD_GRAYSCALE)
    if baseline is None:
        raise ValueError('Cannot read the existing baseline obstacle image')
    original = baseline < 128
    map_path = args.data / 'vlmap/vlmaps.h5df'
    with h5py.File(map_path, 'r') as f:
        index, positions = f['occupied_ids'][:], f['grid_pos'][:]
    gs, cs = int(cfg['grid_size']), float(cfg['cell_size'])
    if gs % 2 or index.shape[:2] != (gs, gs):
        raise ValueError('Stored map/grid configuration mismatch')
    if index.max() >= len(positions):
        raise ValueError('Stored voxel indices are inconsistent')
    h = np.arange(index.shape[2]) * cs
    raw = np.any(index[:, :, (h > options['min_height']) & (h < options['max_height'])] > 0, axis=2)
    rr, cc = np.where(raw)
    if not len(rr):
        raise ValueError('No stored geometry in the requested height band')
    origin = (int(rr.min()), int(cc.min()))
    shape = (int(rr.max() - rr.min() + 1), int(cc.max() - cc.min() + 1))
    if shape != baseline.shape:
        raise ValueError('Baseline crop does not match stored geometry; do not resize it')
    intrinsic = np.array(cfg['cam_calib_mat'], dtype=float).reshape(3, 3)
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = np.array(cfg['pose_info']['base2cam_rot']).reshape(3, 3)
    extrinsic[:3, 3] = cfg['pose_info'].get('base2cam_translation', [.25, 0, cfg['pose_info']['camera_height']])
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    if not np.allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError('Camera extrinsic rotation is not orthonormal')
    stat = map_path.stat()
    manifest = {'version': 2, 'config_sha256': sha(args.config), 'poses_sha256': sha(args.data / 'poses.txt'),
                'map': [str(map_path.resolve()), stat.st_size, stat.st_mtime_ns],
                'depth_files': [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths],
                'sampling': {k: options[k] for k in ['pixel_stride', 'min_depth', 'max_depth',
                             'max_valid_depth', 'surface_margin', 'hit_margin_cells',
                             'hit_probability', 'miss_probability']}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'candidate.png').resolve() == args.baseline.resolve():
        raise ValueError('Candidate output must not overwrite the baseline')
    cache = args.output_dir / 'evidence.npz'
    state = None
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if json.loads(str(f['manifest'])) == manifest:
                state = {k: f[k].copy() for k in ['hits', 'misses', 'last_hits', 'last_misses', 'log_odds']}
                print('Reusing matching geometry evidence cache.', flush=True)
    if state is None:
        n = len(positions)
        state = {'hits': np.zeros(n, np.uint32), 'misses': np.zeros(n, np.uint32),
                 'last_hits': np.full(n, -1, np.int32), 'last_misses': np.full(n, -1, np.int32),
                 'log_odds': np.full(n, np.log(.7 / .3), np.float32)}
        started = time.monotonic()
        shape0 = None
        for i, path in enumerate(paths):
            depth = np.load(path, allow_pickle=False)
            if depth.ndim != 2 or depth.dtype.kind != 'f':
                raise ValueError(f'Expected 2D depth in meters: {path}')
            if shape0 is None:
                shape0 = depth.shape
            if depth.shape != shape0:
                raise ValueError('Depth resolution changed within the dataset')
            tf = np.eye(4)
            tf[:3, :3] = rotations[0].T @ rotations[i]
            tf[:3, 3] = rotations[0].T @ (poses[i, :3] - poses[0, :3])
            hits, misses = frame_evidence(
                depth, intrinsic, tf @ extrinsic, index, cs,
                **{k: options[k] for k in ['pixel_stride', 'min_depth', 'max_depth',
                                          'max_valid_depth', 'surface_margin', 'hit_margin_cells']})
            update_evidence(state, hits, misses, i, options)
            if i % 50 == 0 or i == len(paths) - 1:
                print(f'{i + 1}/{len(paths)} frames, {time.monotonic() - started:.1f}s', flush=True)
        temp_cache = cache.with_name('evidence.pending.npz')
        np.savez_compressed(temp_cache, manifest=json.dumps(manifest), **state)
        temp_cache.replace(cache)

    clearable = removable_voxels(state, options)
    result = candidate_mask(original, positions, clearable, gs, origin, cs,
                            options['min_height'], options['max_height'], options['fragment_min_cells'],
                            clear_patch_min_cells=options['clear_patch_min_cells'],
                            clear_patch_opening=options['clear_patch_opening'],
                            gaussian_sigma=cfg['gaussian_sigma'])
    out = args.output_dir / 'candidate.png'
    if not cv2.imwrite(str(out), np.where(result, 0, 255).astype(np.uint8)):
        raise OSError(f'Cannot write {out}')
    removed = original & ~result
    report = {'frames': len(paths), 'original_occupied_cells': int(original.sum()),
              'candidate_occupied_cells': int(result.sum()), 'removed_cells': int(removed.sum()),
              'added_cells': int((result & ~original).sum()), 'clearable_stored_voxels': int(clearable.sum()),
              'crop_origin': origin, 'options': options, 'baseline_sha256': sha(args.baseline),
              'semantic_h5_modified': False}
    def small_components(mask):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        return int((stats[1:, cv2.CC_STAT_AREA] < options['fragment_min_cells']).sum())
    report['original_small_components'] = small_components(original)
    report['candidate_small_components'] = small_components(result)
    assert report['candidate_small_components'] <= report['original_small_components']
    aligned = None
    if args.reference.exists():
        aligned, metrics = evaluate(args.reference, original, result, origin, cfg, poses[0])
        report.update(metrics)
        report['passes_reference_guard'] = (
            metrics['removed_on_reference_occupied_cells'] == 0
            and metrics['candidate_obstacles_in_reference_free_far_from_walls']
            < metrics['original_obstacles_in_reference_free_far_from_walls'])
        if not report['passes_reference_guard']:
            report['review_note'] = (
                'Not adopted: improvement is insufficient or deletions overlap reference obstacles. '
                'Inspect the comparison; do not replace the baseline with this candidate.')
    else:
        report['passes_reference_guard'] = None
        report['review_note'] = 'Reference comparison was not performed; candidate is unvalidated.'
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4 if aligned is not None else 3, figsize=(15, 5))
    images = [np.where(original, 0, 255), np.where(result, 0, 255), np.where(removed, 0, 255)]
    titles = ['Original (unchanged)', 'Evidence candidate (deletions only)', 'Removed cells']
    if aligned is not None:
        images.append(aligned)
        titles.append('RTAB-Map reference (evaluation only)')
    for ax, image, title in zip(axs, images, titles):
        ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)
    print(f'Candidate only: {out}. Original image and semantic H5 were not changed.')


if __name__ == '__main__':
    main()
