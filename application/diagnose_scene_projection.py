"""Read-only scene geometry and source-visibility audit; no semantic inference.

Region rectangles are user-referenced diagnostic map bounds, never corrections.
Visibility is approximate depth agreement with H5 voxel centers, not a record of
the original random sampling/fusion. Recorded poses are tested, not assumed true.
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
from vlmaps.utils.pose_snapshot import validate_map_snapshot


def project_world(points, camera_to_world, intrinsic):
    camera = (points-camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    uv = camera @ intrinsic.T
    z = camera[:, 2]
    uv = np.divide(uv[:, :2], z[:, None], out=np.full((len(points), 2), np.nan),
                   where=np.abs(z[:, None]) > 1e-12)-.5
    return uv, z


def depth_supported_pixels(points, camera_to_world, intrinsic, depth, tolerance=.12):
    uv, z = project_world(points, camera_to_world, intrinsic)
    h, w = depth.shape
    valid = np.isfinite(uv).all(1) & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    indices = np.flatnonzero(valid)
    pixels = np.trunc(uv[indices]).astype(int)
    measured = depth[pixels[:, 1], pixels[:, 0]]
    supported = np.isfinite(measured) & (measured > .5) & (measured < 3.) & (np.abs(measured-z[indices]) <= tolerance)
    return indices[supported], pixels[supported]


def diverse_sources(records, count=5, separation=30):
    selected = []
    for record in sorted(records, key=lambda r: -r['supported_voxels']):
        if all(abs(record['frame']-p['frame']) >= separation for p in selected):
            selected.append(record)
            if len(selected) == count:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO.parent/'dataset_optimized')
    parser.add_argument('--config', type=Path, default=REPO/'config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--frame', type=int, default=1110)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.output.resolve()
    if out == data or data in out.parents:
        raise ValueError('Keep diagnostic outputs outside active dataset')
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.config)
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    before = protected_state(data)
    paths = sorted((data/'rgb').glob('*.png'), key=lambda p: int(p.stem))
    poses = np.loadtxt(data/'poses.txt')
    if len(paths) != len(poses):
        raise ValueError('Frame/pose count mismatch')
    transforms = pose_matrices(poses, cfg)
    by_frame = {int(p.stem): i for i, p in enumerate(paths)}
    k = np.array(cfg.cam_calib_mat).reshape(3, 3)
    metadata = json.loads((data/'segmentation/segmentation_map.json').read_text())
    rmin, cmin = metadata['rmin'], metadata['cmin']
    cs, gs = float(cfg.cell_size), int(cfg.grid_size)
    frame = args.frame
    tf = transforms[by_frame[frame]]
    depth = np.load(data/'depth'/(str(frame)+'.npy'), allow_pickle=False)
    rgb = cv2.imread(str(data/'rgb'/(str(frame)+'.png')))
    # Evaluation regions selected from the inspected frame, not model masks.
    rois = {'paper cup': [204, 246, 245, 300], 'bowl picture': [285, 194, 338, 256],
            'tablecloth': [350, 292, 405, 310], 'chair back': [455, 310, 565, 342],
            'background frame': [270, 75, 280, 135], 'background panel': [390, 160, 450, 220],
            'curtain': [575, 100, 620, 160], 'floor': [20, 425, 90, 470]}
    if frame != 1110:
        raise ValueError('Current scene ROI annotation is for frame 1110 only')
    regions = {'A': [80, 135, 80, 135], 'B': [65, 115, 135, 190]}
    with h5py.File(data/'vlmap/vlmaps.h5df', 'r') as f:
        positions = f['grid_pos'][:]
    points = np.column_stack([(gs/2-positions[:, 0])*cs, (gs/2-positions[:, 1])*cs, positions[:, 2]*cs])
    region_points = {}
    for name, (a, b, c, d) in regions.items():
        selected = ((positions[:, 0] >= rmin+a) & (positions[:, 0] < rmin+b)
                    & (positions[:, 1] >= cmin+c) & (positions[:, 1] < cmin+d)
                    & (points[:, 2] >= .5) & (points[:, 2] <= 1.2))
        region_points[name] = points[selected]
    # Query a dense surface covering the entire approximate A rectangle, rather
    # than relying on its center or any one semantic point.
    a, b, c, d = regions['A']
    rr, cc = np.mgrid[a:b, c:d]
    surface = np.column_stack([(gs/2-rmin-rr.ravel())*cs, (gs/2-cmin-cc.ravel())*cs,
                               np.full(rr.size, .75)])
    uv, z = project_world(surface, tf, k)
    positive = z > 0
    in_view = positive & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0])
    report = dict(reference_frame=frame, inference_used=False, user_expected_table='A',
        map_region_crop_bounds=regions, camera_world_m=tf[:3, 3].tolist(), camera_forward_world=tf[:3, 2].tolist(),
        expected_A_surface_frustum=dict(test_height_m=.75, sampled_points=len(surface),
            in_view_points=int(in_view.sum()), points_in_front=int(positive.sum()),
            maximum_horizontal_pixel_among_in_front=float(uv[positive, 0].max()) if positive.any() else None),
        scene_rois={}, source_visibility={})
    clouds = {}
    for name, box in rois.items():
        x0, y0, x1, y1 = box
        yy, xx = np.mgrid[y0:y1, x0:x1]
        p, valid = world_points(np.column_stack([xx.ravel(), yy.ravel()]), depth, k, tf, .5, 3.)
        clouds[name] = p[valid]
        record = dict(box=box, valid_depth_fraction=float(valid.mean()), valid_pixels=int(valid.sum()))
        if valid.any():
            q = p[valid]
            record.update(median_world_m=np.median(q, axis=0).tolist(),
                height_p10_p50_p90_m=np.percentile(q[:, 2], [10, 50, 90]).tolist())
        report['scene_rois'][name] = record
    # Reverse trace both regions throughout the complete, unchanged image set.
    visibility = {name: [] for name in regions}
    for i, path in enumerate(paths):
        d = np.load(data/'depth'/(path.stem+'.npy'), allow_pickle=False)
        for name, p in region_points.items():
            kept, pixels = depth_supported_pixels(p, transforms[i], k, d)
            if len(kept):
                visibility[name].append(dict(frame=int(path.stem), supported_voxels=len(kept),
                    unique_image_pixels=len(np.unique(pixels, axis=0))))
        if i % 150 == 0:
            print('Geometry source trace '+str(i)+'/'+str(len(paths)), flush=True)
    for name in regions:
        top = diverse_sources(visibility[name])
        report['source_visibility'][name] = dict(region_voxels=len(region_points[name]),
            frames_with_support=len(visibility[name]), selected_sources=top, all_frame_counts=visibility[name])
        panels = []
        for record in top:
            f = record['frame'];i = by_frame[f]
            image = cv2.imread(str(data/'rgb'/(str(f)+'.png')))
            d = np.load(data/'depth'/(str(f)+'.npy'), allow_pickle=False)
            kept, pixels = depth_supported_pixels(region_points[name], transforms[i], k, d)
            overlay = image.copy()
            overlay[pixels[:, 1], pixels[:, 0]] = [0, 0, 255] if name == 'A' else [255, 255, 0]
            image = cv2.addWeighted(image, .55, overlay, .45, 0)
            cv2.putText(image, f"Region {name}: frame {f}, {len(kept)} voxel supports", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.imwrite(str(out/(name+'_source_'+str(f)+'.png')), image)
            panels.append(cv2.resize(image, (320, 240)))
        if panels:
            cv2.imwrite(str(out/(name+'_source_montage.jpg')), np.concatenate(panels, axis=1))
    # Scene-wide colored projection: every valid depth point, no H5 gating.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 3, figsize=(17, 7))
    axes[0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB));axes[0].set_title('Source regions: no semantic model')
    scene_map = cv2.cvtColor(cv2.imread(str(data/'segmentation/segmentation_map.png')), cv2.COLOR_BGR2RGB)
    axes[1].imshow(scene_map, interpolation='nearest');axes[1].set_title('Whole-scene region projections')
    colors = plt.cm.tab10(np.arange(len(rois)))
    for (name, box), color in zip(rois.items(), colors):
        x0, y0, x1, y1 = box
        axes[0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor=color, linewidth=2))
        axes[0].text(x0, y0-3, name, color=color, fontsize=8, bbox=dict(facecolor='black', alpha=.6, pad=1))
        p = clouds[name]
        if len(p):
            axes[1].scatter(gs/2-p[::10, 1]/cs-cmin, gs/2-p[::10, 0]/cs-rmin, s=2, c=[color], label=name)
    for name, (a, b, c, d) in regions.items():
        axes[1].add_patch(Rectangle((c, a), d-c, b-a, fill=False, edgecolor='white', linewidth=1.5))
        axes[1].text((c+d)/2, (a+b)/2, name, fontsize=14, bbox=dict(facecolor='white', alpha=.7))
    axes[1].legend(fontsize=7, loc='lower left');axes[1].set_xlabel('H5 column (-Y)');axes[1].set_ylabel('H5 row (-X)')
    im = axes[2].imshow(np.where(np.isfinite(depth), depth, np.nan), vmin=.5, vmax=3., cmap='turbo')
    axes[2].set_title('Recorded aligned depth (m)');fig.colorbar(im, ax=axes[2], shrink=.5)
    fig.suptitle('Frame 1110: geometry-only scene audit; active maps unchanged')
    fig.tight_layout();fig.savefig(out/'scene_projection.png', dpi=160);plt.close(fig)
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    report['active_maps_unchanged'] = before == protected_state(data)
    report['limitations'] = ['Source visibility does not reproduce random original voxel sampling.',
        'User-referenced A/B bounds are diagnostic and approximate.',
        'Agreement with stored H5/native geometry cannot prove physical calibration or global map correctness.']
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if not report['active_maps_unchanged']:
        raise RuntimeError('Active maps changed during scene audit')
    print('Saved '+str(out/'report.json'), flush=True)


if __name__ == '__main__':
    main()
