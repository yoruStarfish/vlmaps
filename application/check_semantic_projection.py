"""Read-only geometric checks alongside the semantic benchmark.

Image correspondences are filtered by descriptor ratios, mutual matches and
image-space fundamental-matrix RANSAC, never by agreement with stored poses.
Object rectangles are only evaluation references. Detector boxes are not masks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from application.benchmark_semantic_methods import protected_state, box_iou
from vlmaps.utils.pose_snapshot import validate_map_snapshot


def pose_matrices(poses, cfg):
    poses = np.atleast_2d(poses)
    base = np.tile(np.eye(4), (len(poses), 1, 1))
    base[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    base[:, :3, 3] = poses[:, :3]
    axis = np.eye(4)
    axis[:3, :3] = np.array([cfg.pose_info.base_forward_axis, cfg.pose_info.base_left_axis,
                            cfg.pose_info.base_up_axis])
    ext = np.eye(4)
    ext[:3, :3] = np.array(cfg.pose_info.base2cam_rot).reshape(3, 3)
    ext[:3, 3] = cfg.pose_info.get('base2cam_translation', [.25, 0, cfg.pose_info.camera_height])
    first = axis @ base[0] @ np.linalg.inv(axis)
    return [np.linalg.inv(first) @ (axis @ p @ np.linalg.inv(axis)) @ axis @ ext for p in base]


def world_points(xy, depth, k, transform, minimum, maximum, stable=False):
    xy = np.asarray(xy, float).reshape(-1, 2)
    height, width = depth.shape
    pixels = np.clip(np.rint(xy).astype(int), [0, 0], [width-1, height-1])
    z = depth[pixels[:, 1], pixels[:, 0]]
    valid = np.isfinite(z) & (z > minimum) & (z < maximum)
    if stable:
        for i, (x, y) in enumerate(pixels):
            patch = depth[max(0, y-1):y+2, max(0, x-1):x+2]
            valid[i] &= bool(np.isfinite(patch).all() and patch.min() > minimum and np.ptp(patch) < .10)
    rays = np.linalg.inv(k) @ np.column_stack([xy+.5, np.ones(len(xy))]).T
    camera = rays*z
    return (transform[:3, :3] @ camera+transform[:3, 3, None]).T, valid


def box_location(box, depth, k, transform, minimum, maximum):
    x0, y0, x1, y1 = box
    # Central half of a box reduces surrounding wall/table contamination.
    # This remains an approximate surface location, not an instance centroid.
    cx, cy = (x0+x1)/2, (y0+y1)/2
    xa, xb = max(0, int(cx-(x1-x0)/4)), min(depth.shape[1], int(cx+(x1-x0)/4)+1)
    ya, yb = max(0, int(cy-(y1-y0)/4)), min(depth.shape[0], int(cy+(y1-y0)/4)+1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    raw = depth[ya:yb, xa:xb]
    measured = raw[np.isfinite(raw) & (raw > 0)]
    points, valid = world_points(np.column_stack([xx.ravel(), yy.ravel()]), depth, k, transform, minimum, maximum)
    return dict(valid_depth_fraction=float(valid.mean()) if len(valid) else 0.,
        raw_median_depth_m=float(np.median(measured)) if len(measured) else None,
        median_world_m=np.median(points[valid], axis=0).tolist() if valid.any() else None,
        valid_pixels=int(valid.sum()))


def feature_pair(a, b, frames, k, minimum, maximum, out):
    fa, fb = frames[a], frames[b]
    detector = cv2.SIFT_create(nfeatures=4000)
    ka, da = detector.detectAndCompute(cv2.cvtColor(fa['image'], cv2.COLOR_BGR2GRAY), None)
    kb, db = detector.detectAndCompute(cv2.cvtColor(fb['image'], cv2.COLOR_BGR2GRAY), None)
    report = dict(frames=[a, b])
    if da is None or db is None or min(len(da), len(db)) < 2:
        return dict(**report, status='insufficient_features')
    bf = cv2.BFMatcher()
    forward = {m.queryIdx: m for pair in bf.knnMatch(da, db, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < .7*n.distance}
    reverse = {m.queryIdx: m.trainIdx for pair in bf.knnMatch(db, da, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < .7*n.distance}
    matches, seen = [], set()
    for m in forward.values():
        if reverse.get(m.trainIdx) != m.queryIdx:
            continue
        # SIFT can assign multiple orientations to one physical keypoint.
        signature = tuple(round(v, 1) for v in (*ka[m.queryIdx].pt, *kb[m.trainIdx].pt))
        if signature not in seen:
            matches.append(m)
            seen.add(signature)
    report['mutual_ratio_matches'] = len(matches)
    if len(matches) < 8:
        return dict(**report, status='insufficient_matches')
    pa = np.array([ka[m.queryIdx].pt for m in matches])
    pb = np.array([kb[m.trainIdx].pt for m in matches])
    cv2.setRNGSeed(0)
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1., .999)
    if mask is None:
        return dict(**report, status='image_ransac_failed')
    inliers = mask.ravel().astype(bool)
    wa, va = world_points(pa, fa['depth'], k, fa['tf'], minimum, maximum, stable=True)
    wb, vb = world_points(pb, fb['depth'], k, fb['tf'], minimum, maximum, stable=True)
    valid = inliers & va & vb
    report.update(image_ransac_inliers=int(inliers.sum()), stable_depth_pairs=int(valid.sum()))
    if not valid.any():
        return dict(**report, status='no_stable_depth_pairs')
    distances = np.linalg.norm(wa[valid]-wb[valid], axis=1)
    camera_b = (np.linalg.inv(fb['tf']) @ np.column_stack([wa[valid], np.ones(valid.sum())]).T)[:3]
    projection = k @ camera_b
    projected = (projection[:2]/projection[2]).T-.5
    errors = np.linalg.norm(projected-pb[valid], axis=1)
    report.update(status='measured', world_distance_m=dict(median=float(np.median(distances)),
        p90=float(np.percentile(distances, 90))), reprojection_error_px=dict(median=float(np.median(errors)),
        p90=float(np.percentile(errors, 90))), note='Consistency measurement; no global accuracy guarantee')
    selected_matches = [m for m, keep in zip(matches, valid) if keep]
    panel = cv2.drawMatches(fa['image'], ka, fb['image'], kb, selected_matches[:100], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(out/(a+'_'+b+'_matches.jpg')), panel)
    np.savez_compressed(out/(a+'_'+b+'_matches.npz'), pixels_a=pa[valid], pixels_b=pb[valid],
        world_a=wa[valid], world_b=wb[valid], distances_m=distances, reprojection_error_px=errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO.parent/'dataset_optimized')
    parser.add_argument('--config', type=Path, default=REPO/'config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra-pair', nargs=2, action='append', default=[],
                        help='Additional image pair for geometry only; no object annotations required')
    args = parser.parse_args()
    data, out = args.data.resolve(), args.output.resolve()
    if out == data or data in out.parents:
        raise ValueError('Write projection diagnostics outside the active dataset')
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.config)
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    before = protected_state(data)
    annotations = json.loads(args.annotations.read_text())['frames']
    benchmark = json.loads(args.benchmark.read_text())
    paths = sorted((data/'rgb').glob('*.png'), key=lambda p: int(p.stem))
    transforms = pose_matrices(np.loadtxt(data/'poses.txt'), cfg)
    if len(paths) != len(transforms):
        raise ValueError('Pose and image count mismatch')
    tf = {p.stem: t for p, t in zip(paths, transforms)}
    k = np.array(cfg.cam_calib_mat).reshape(3, 3)
    minimum, maximum = float(cfg.min_depth), float(cfg.max_depth)
    geometry_frames = set(annotations) | {f for pair in args.extra_pair for f in pair}
    frames = {f: dict(image=cv2.imread(str(data/'rgb'/(f+'.png'))),
        depth=np.load(data/'depth'/(f+'.npy'), allow_pickle=False), tf=tf[f]) for f in geometry_frames}
    tracks = defaultdict(list)
    for frame, annotation in annotations.items():
        state = frames[frame]
        detections = benchmark['frames'].get(frame, {}).get('dino', {}).get('detections', [])
        for obj in annotation['objects']:
            reference = box_location(obj['box'], state['depth'], k, state['tf'], minimum, maximum)
            record = dict(frame=frame, target=obj['name'], reference=reference)
            candidates = [d for d in detections if d['name'] == obj['name']]
            best = max(candidates, key=lambda d: box_iou(d['box'], obj['box']), default=None)
            if best and box_iou(best['box'], obj['box']) >= .3:
                record['detector'] = box_location(best['box'], state['depth'], k, state['tf'], minimum, maximum)
                record['detector']['box_iou'] = box_iou(best['box'], obj['box'])
            tracks[obj['track']].append(record)
    track_results = {}
    for name, observations in tracks.items():
        summaries = {}
        for kind in ['reference', 'detector']:
            points = [r[kind]['median_world_m'] for r in observations if kind in r and r[kind]['median_world_m'] is not None]
            summaries[kind] = dict(valid_views=len(points),
                max_pairwise_surface_distance_m=float(pdist(np.array(points)).max()) if len(points) > 1 else None)
        track_results[name] = dict(observations=observations, summary=summaries)
    pairs = [('599', '683'), ('599', '948'), ('599', '1306'), ('599', '1426'),
             ('1089', '1110'), ('1110', '1141'), ('879', '1571')]+[tuple(p) for p in args.extra_pair]
    pair_reports = []
    for a, b in pairs:
        if a in frames and b in frames:
            result = feature_pair(a, b, frames, k, minimum, maximum, out)
            pair_reports.append(result)
            print(json.dumps(result), flush=True)
    report = dict(tracks=track_results, feature_pairs=pair_reports, notes=[
        'Printed objects project to the physical supporting surface.',
        'Central box depth is approximate; detections are not segmentation masks.',
        'No detections are fused into the active H5 or used to edit obstacles.',
        'Small image pairs only test sampled local consistency, not global registration accuracy.'],
        active_maps_unchanged=before == protected_state(data))
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if not report['active_maps_unchanged']:
        raise RuntimeError('Active maps changed during projection check')


if __name__ == '__main__':
    main()
