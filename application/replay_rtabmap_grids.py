"""Reassemble saved local grids with the installed RTAB-Map OccupancyGrid library.

Reads SQLite in read-only mode. No RGB-D inference, VLMap building, or PGM-based
masking is performed. The reference PGM is opened only after native assembly.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.rtabmap_grid_io import (
    decode_matrix, grid_parameters, optimized_poses, write_payload,
)


def build_helper(source, build, ros_prefix):
    build.mkdir(parents=True, exist_ok=True)
    with (build / 'build.log').open('w') as log:
        for command in [
            ['cmake', '-S', str(source), '-B', str(build),
             '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_PREFIX_PATH=' + str(ros_prefix)],
            ['cmake', '--build', str(build), '--parallel', '2'],
        ]:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Native helper build failed; see {build / "build.log"}')
    return build / 'rtabmap_grid_replay'


def read_native(path):
    with path.open('rb') as stream:
        if stream.read(8) != b'RMAP001\0':
            raise ValueError('Invalid native output')
        rows, cols, x, y, resolution = struct.unpack('<iifff', stream.read(20))
        raw = stream.read()
    if rows <= 0 or cols <= 0 or len(raw) != rows * cols:
        raise ValueError('Invalid native map dimensions')
    occupancy = np.frombuffer(raw, np.int8).reshape(rows, cols)
    if not np.isin(occupancy, [-1, 0, 100]).all():
        raise ValueError('Unexpected native occupancy values')
    pgm = np.where(occupancy == 100, 0, np.where(occupancy == 0, 254, 205)).astype(np.uint8)
    return np.flipud(pgm), dict(x_min=x, y_min=y, resolution=resolution)


def align_to_reference(image, source, reference, shape):
    row, col = np.indices(shape)
    local_x = (col + .5) * reference['resolution']
    local_y = (shape[0] - 1 - row + .5) * reference['resolution']
    yaw = reference['origin'][2]
    x = reference['origin'][0] + np.cos(yaw) * local_x - np.sin(yaw) * local_y
    y = reference['origin'][1] + np.sin(yaw) * local_x + np.cos(yaw) * local_y
    u = np.floor((x - source['x_min']) / source['resolution']).astype(int)
    v = image.shape[0] - 1 - np.floor((y - source['y_min']) / source['resolution']).astype(int)
    inside = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
    result = np.full(shape, 205, np.uint8)
    result[inside] = image[v[inside], u[inside]]
    return result, inside


def compare(image, reference):
    def classes(a):
        return np.where(a < 128, 100, np.where(a > 240, 0, -1))
    a, b = classes(image), classes(reference)
    union = np.count_nonzero((a == 100) | (b == 100))
    return {
        'exact_state_agreement': float(np.mean(a == b)),
        'occupied_iou': float(np.count_nonzero((a == 100) & (b == 100)) / union) if union else 1.,
        'obstacles_on_reference_free': int(np.count_nonzero((a == 100) & (b == 0))),
        'free_on_reference_obstacles': int(np.count_nonzero((a == 0) & (b == 100))),
        'different_cells': int(np.count_nonzero(a != b)),
    }


def naive_union(connection, poses, meta, shape):
    """Diagnostic control: accumulate all obstacle endpoints, ignoring empty cells."""
    image = np.full(shape, 205, np.uint8)
    for ident, pose in poses.items():
        blob = connection.execute('SELECT obstacle_cells FROM Data WHERE id=?', (ident,)).fetchone()[0]
        cells, _ = decode_matrix(blob)
        if not cells.size:
            continue
        points = cells.reshape(-1, cells.shape[-1])
        xyz = np.zeros((len(points), 3))
        xyz[:, :2] = points[:, :2]
        if points.shape[1] not in (2, 5):
            xyz[:, 2] = points[:, 2]
        world = xyz @ pose[:, :3].T + pose[:, 3]
        x = np.floor((world[:, 0] - meta['x_min']) / meta['resolution']).astype(int)
        y = shape[0] - 1 - np.floor((world[:, 1] - meta['y_min']) / meta['resolution']).astype(int)
        valid = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
        image[y[valid], x[valid]] = 0
    return image


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=root / 'dataset_visual_slam/rtabmap_rgbd_wheel.db')
    parser.add_argument('--reference', type=Path, default=root / 'dataset_visual_slam/rtabmap_rgbd_wheel.yaml')
    parser.add_argument('--output-dir', type=Path, default=root / 'temp/rtabmap_grid_replay')
    parser.add_argument('--assembly', choices=['batch', 'incremental'], default='batch')
    parser.add_argument('--ros-prefix', type=Path,
                        default=Path('/opt/ros') / os.environ.get('ROS_DISTRO', 'humble'))
    args = parser.parse_args()
    args.database = args.database.resolve()
    if not args.database.is_file():
        parser.error('Database does not exist')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_dir.resolve() == args.database.parent:
        parser.error('Use a separate output directory to protect original map files')
    before = args.database.stat()
    connection = sqlite3.connect(args.database.as_uri() + '?mode=ro', uri=True)
    version = connection.execute('SELECT version FROM Admin LIMIT 1').fetchone()[0]
    poses, params = optimized_poses(connection), grid_parameters(connection)
    payload = args.output_dir / 'local_grids.bin'
    counts = write_payload(connection, poses, params, payload)
    (args.output_dir / 'grid_parameters.json').write_text(json.dumps(params, indent=2))
    print(f'Read-only DB {version}: {counts}', flush=True)
    print('Building helper linked to the installed RTAB-Map core library...', flush=True)
    helper = build_helper(root / 'vlmapsSrc/tools/rtabmap_grid_replay',
                          args.output_dir / 'build', args.ros_prefix)
    raw_path = args.output_dir / 'assembled.bin'
    subprocess.run([str(helper), str(payload), str(raw_path), args.assembly], check=True)
    rebuilt, meta = read_native(raw_path)
    native = json.loads(Path(str(raw_path) + '.json').read_text())
    for suffix in ['pgm', 'png']:
        if not cv2.imwrite(str(args.output_dir / ('rebuilt.' + suffix)), rebuilt):
            raise OSError('Could not save rebuilt map')
    map_yaml = dict(image='rebuilt.pgm', resolution=meta['resolution'],
                    origin=[meta['x_min'], meta['y_min'], 0.], negate=0,
                    occupied_thresh=.5, free_thresh=.196)
    (args.output_dir / 'rebuilt.yaml').write_text(yaml.safe_dump(map_yaml, sort_keys=False))
    naive = naive_union(connection, poses, meta, rebuilt.shape)
    cv2.imwrite(str(args.output_dir / 'obstacle_union_without_free_updates.png'), naive)
    report = dict(database=str(args.database), database_version=version,
                  native_implementation=native, local_grids=counts,
                  input_kind='saved local grids plus full-precision saved optimized poses',
                  reference_used_as_input=False, used_saved_global_map_as_input=False,
                  payload_sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    exported = args.database.parent / 'poses_rtab.txt'
    if exported.exists():
        ids = {int(line.split()[-1]) for line in exported.read_text().splitlines()
               if line.strip() and not line.startswith('#')}
        report['matches_exported_pose_node_ids'] = ids == set(poses)
        report['exported_pose_count'] = len(ids)

    # Evaluation starts here. Neither reference pixels nor saved global map
    # pixels entered the native helper's payload.
    reference_meta = yaml.safe_load(args.reference.read_text())
    reference = cv2.imread(str(args.reference.parent / reference_meta['image']), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise ValueError('Could not read reference map')
    aligned, inside = align_to_reference(rebuilt, meta, reference_meta, reference.shape)
    naive_aligned, _ = align_to_reference(naive, meta, reference_meta, reference.shape)
    report['reference_comparison'] = compare(aligned, reference)
    report['naive_union_comparison'] = compare(naive_aligned, reference)
    report['reference_cells_covered'] = int(inside.sum())
    report['reference_total_cells'] = int(reference.size)
    report['same_native_size_as_reference'] = rebuilt.shape == reference.shape
    report['same_native_origin_as_reference'] = bool(np.allclose(
        [meta['x_min'], meta['y_min']], reference_meta['origin'][:2], atol=1e-5, rtol=0))
    after = args.database.stat()
    report['database_unchanged'] = before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
    connection.close()
    if not report['database_unchanged']:
        raise RuntimeError('Database changed during replay; rerun against a stable snapshot')
    report['reproduced_reference_exactly'] = report['reference_comparison']['different_cells'] == 0
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(15, 5))
    delta = np.full((*reference.shape, 3), 255, np.uint8)
    delta[reference != aligned] = [255, 0, 0]
    for ax, image, title in zip(axs, [reference, aligned, naive_aligned, delta],
                               ['Reference PGM', 'Native RTAB-Map replay',
                                'Obstacle union (no free updates)', 'Different cells (red)']):
        ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print(f'Results: {args.output_dir}. Original database, PGM and VLMap were not modified.')


if __name__ == '__main__':
    main()
