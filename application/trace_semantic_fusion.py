"""Read-only seeded replay of geometry sampling for selected H5 voxels.

Unlike reverse projection of voxel corners, forward replay retains actual
sampled camera points. Replay fidelity is measured against stored H5 weights;
the seed alone is not treated as proof of historical equivalence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from application.benchmark_semantic_methods import protected_state
from application.check_semantic_projection import pose_matrices, world_points
from application.diagnose_scene_projection import project_world
from vlmaps.utils.pose_snapshot import validate_map_snapshot


def voxel_keys(positions, grid_size=1000, height_count=40):
    p = np.asarray(positions, np.int64)
    return (p[:, 0]*grid_size+p[:, 1])*height_count+p[:, 2]


def pixel_indices(points, intrinsic, scale_x=1., scale_y=1.):
    k = np.array(intrinsic, copy=True)
    k[0] *= scale_x
    k[1] *= scale_y
    uv = k @ points
    return np.trunc((uv[:2]/uv[2])-.5).astype(np.int64).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO.parent/'dataset_optimized')
    parser.add_argument('--config', type=Path, default=REPO/'config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--candidate-trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.output.resolve()
    if out == data or data in out.parents:
        raise ValueError('Keep replay outputs outside the active dataset')
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.config)
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    before = protected_state(data)
    with h5py.File(data/'vlmap/vlmaps.h5df', 'r') as h5:
        positions = h5['grid_pos'][:]
        weights = h5['weight'][:]
        height_count = h5['occupied_ids'].shape[2]
    gs, cs = int(cfg.grid_size), float(cfg.cell_size)
    paths = sorted((data/'rgb').glob('*.png'), key=lambda p: int(p.stem))
    transforms = pose_matrices(np.loadtxt(data/'poses.txt'), cfg)
    k = np.array(cfg.cam_calib_mat).reshape(3, 3)
    by_id = {int(p.stem): i for i, p in enumerate(paths)}
    trace = json.loads(args.candidate_trace.read_text())
    groups = {name: record['voxel_positions'] for name, record in trace['groups'].items() if name.startswith('bowl_')}
    # Diagnostic cup footprint; it never selects mapping pixels or changes poses.
    reference_depth = np.load(data/'depth/1110.npy', allow_pickle=False)
    yy, xx = np.mgrid[246:300, 204:245]
    world, valid = world_points(np.column_stack([xx.ravel(), yy.ravel()]), reference_depth, k,
                               transforms[by_id[1110]], float(cfg.min_depth), float(cfg.max_depth))
    q = world[valid]
    ref_pos = np.column_stack([gs//2-np.trunc(q[:, 0]/cs), gs//2-np.trunc(q[:, 1]/cs), np.trunc(q[:, 2]/cs)]).astype(int)
    ref_keys = np.unique(voxel_keys(ref_pos, gs, height_count))
    all_keys = voxel_keys(positions, gs, height_count)
    groups['reference_cup_region'] = positions[np.isin(all_keys, ref_keys)].tolist()
    # Include the largest known pitcher/cup-confusion region for comparison.
    groups['paper_cup_pitcher_region'] = trace['groups']['paper_cup_0']['voxel_positions']
    target_positions = np.unique(np.concatenate([np.array(p) for p in groups.values()]), axis=0)
    target_keys = voxel_keys(target_positions, gs, height_count)
    order = np.argsort(target_keys)
    target_keys, target_positions = target_keys[order], target_positions[order]
    source_index = {int(key): i for i, key in enumerate(all_keys)}
    original_ids = np.array([source_index[int(key)] for key in target_keys])
    expected_weight = weights[original_ids].astype(float)
    world_targets = np.column_stack([(gs/2-target_positions[:, 0])*cs,
                                    (gs/2-target_positions[:, 1])*cs, target_positions[:, 2]*cs])
    from vlmaps.map.vlmap_builder import VLMapBuilder
    builder = VLMapBuilder.__new__(VLMapBuilder)
    np.random.seed(args.seed)
    total = np.zeros(len(target_keys), float)
    # Match the builder's float32 accumulator as well as a float64 control.
    total32 = np.zeros(len(target_keys), np.float32)
    count = np.zeros(len(target_keys), int)
    frame_count = np.zeros(len(target_keys), int)
    first_seen = np.full(len(target_keys), -1, int)
    frame_records = []
    for i, path in enumerate(paths):
        depth = np.load(data/'depth'/(path.stem+'.npy'), allow_pickle=False)
        uv, z = project_world(world_targets, transforms[i], k)
        # No occlusion rejection: a voxel corner can project to the wrong side
        # of a depth discontinuity even though an original point hit the voxel.
        possible = (np.isfinite(uv).all(1) & (z > float(cfg.min_depth)-.15) & (z < float(cfg.max_depth)+.2)
                    & (uv[:, 0] > -64) & (uv[:, 0] < depth.shape[1]+64)
                    & (uv[:, 1] > -64) & (uv[:, 1] < depth.shape[0]+64))
        if not possible.any():
            shuffle = np.arange(depth.size)
            np.random.shuffle(shuffle)
            continue
        local = builder._backproject_depth(depth, k, int(cfg.depth_sample_rate),
            min_depth=float(cfg.min_depth), max_depth=float(cfg.max_depth))
        world = transforms[i][:3, :3] @ local+transforms[i][:3, 3, None]
        valid = world[2] > 0
        local, world = local[:, valid], world[:, valid]
        p = np.column_stack([gs//2-np.trunc(world[0]/cs), gs//2-np.trunc(world[1]/cs), np.trunc(world[2]/cs)]).astype(np.int64)
        inside = ((p[:, 0] >= 0) & (p[:, 0] < gs) & (p[:, 1] >= 0) & (p[:, 1] < gs)
                  & (p[:, 2] >= 0) & (p[:, 2] < height_count))
        keys = voxel_keys(p, gs, height_count)
        found = np.searchsorted(target_keys, keys)
        selected = inside & (found < len(target_keys))
        selected &= target_keys[np.minimum(found, len(target_keys)-1)] == keys
        if not selected.any():
            continue
        ids, selected_local = found[selected], local[:, selected]
        alpha = np.exp(-np.square(selected_local).sum(0)/1.2)
        np.add.at(total, ids, alpha)
        np.add.at(total32, ids, alpha)
        np.add.at(count, ids, 1)
        unique_ids = np.unique(ids)
        frame_count[unique_ids] += 1
        first_seen[unique_ids[first_seen[unique_ids] < 0]] = int(path.stem)
        pixels = pixel_indices(selected_local, k)
        # Exact default LSeg output dimensions for the recorded 640x480 frames.
        # Store local points too so feature coordinates can be recomputed if needed.
        np.savez_compressed(out/(path.stem+'_samples.npz'), target_indices=ids,
            camera_points=selected_local.T, pixels=pixels, alpha=alpha)
        frame_records.append(dict(frame=int(path.stem), samples=len(ids), target_voxels=len(unique_ids),
            weight_by_target=np.bincount(ids, weights=alpha, minlength=len(target_keys)).tolist()))
        if len(frame_records) % 20 == 0:
            print(f'Forward replay: {i+1}/{len(paths)}, {len(frame_records)} contributing frames', flush=True)
    records = [dict(position=position.tolist(), original_id=int(oid), stored_weight=float(expected),
        replay_weight=float(actual), replay_float32_weight=float(actual32), absolute_weight_error=float(abs(actual32-expected)),
        samples=int(n), frames=int(nf), first_seen_frame=int(first)) for position, oid, expected, actual, actual32, n, nf, first
        in zip(target_positions, original_ids, expected_weight, total, total32, count, frame_count, first_seen)]
    report = dict(seed=args.seed, groups=groups, voxels=records, contributing_frames=frame_records,
        replay_fidelity=dict(maximum_absolute_weight_error=float(np.max(abs(total32-expected_weight))),
            all_weights_match_at_rtol_1e_4_atol_1e_5=bool(np.allclose(total32, expected_weight, rtol=1e-4, atol=1e-5))),
        notes=['Replay weights must match before assuming the seeded sampling reproduces historical contributions.',
               'Feature votes have not been replayed by this geometry-only tool.',
               'Original observations could differ if builder versions, RNG state or Open3D behavior changed.'],
        active_maps_unchanged=before == protected_state(data))
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if not report['active_maps_unchanged']:
        raise RuntimeError('Active map files changed during replay')
    print(json.dumps(report['replay_fidelity']), flush=True)


if __name__ == '__main__':
    main()
