"""Compare stored VLMap geometry with ROS occupancy maps without moving the robot.

The first-pose transform is a hypothesis, not an automatic calibration.
Run using a Python environment with numpy, h5py, PyYAML, Pillow and matplotlib.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('vlmapsSrc/config/map_config/vlmaps_tracer.yaml'))
    parser.add_argument('--data', type=Path, default=Path('dataset'))
    parser.add_argument('--maps', type=Path, nargs='+', default=[Path('dataset_lidar_slam/original/debug_obstacle_map.yaml'), Path('dataset_lidar_slam/original/rtabmap.yaml')])
    parser.add_argument('--output', type=Path, default=Path('map_alignment_debug.png'))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    cs, gs = float(config['cell_size']), int(config['grid_size'])
    with h5py.File(args.data / 'vlmap/vlmaps.h5df', 'r') as data:
        grid = data['grid_pos'][:]
    height = grid[:, 2] * cs
    grid = np.unique(grid[(height > 0.35) & (height < 1.5), :2], axis=0)
    if not len(grid):
        raise ValueError('No geometry points in the 0.35-1.5m height band.')
    # This intentionally matches TracerLangRobot._grid_to_world().
    xy = np.column_stack([(grid[:, 1]-gs/2)*cs, -(grid[:, 0]-gs/2)*cs])
    poses = np.loadtxt(args.data / 'poses.txt', ndmin=2)
    if config['pose_info']['rot_type'] != 'quat' or poses.shape[1] != 7:
        raise ValueError('First-pose hypothesis currently requires x,y,z,qx,qy,qz,qw poses.')
    if (config['pose_info']['base_forward_axis'] != [1, 0, 0]
            or config['pose_info']['base_left_axis'] != [0, 1, 0]
            or config['pose_info']['base_up_axis'] != [0, 0, 1]):
        raise ValueError('First-pose hypothesis currently requires identity base axes.')
    px, py, _, qx, qy, qz, qw = poses[0]
    quaternion = np.array([qx, qy, qz, qw])
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError('Invalid first-pose quaternion.')
    qx, qy, qz, qw = quaternion / norm
    yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    transformed = xy @ rotation.T + [px, py]
    # Planar hypothesis only; matching 2-D structure must validate it.
    fig, axes = plt.subplots(2, len(args.maps), squeeze=False, figsize=(7*len(args.maps), 12))
    for column, map_path in enumerate(args.maps):
        metadata = yaml.safe_load(map_path.read_text())
        map_image = Image.open(map_path.parent / metadata['image']).convert('L')
        width, height_px = map_image.size
        res = float(metadata['resolution'])
        ox, oy, map_yaw = metadata['origin']
        for row, points in enumerate((xy, transformed)):
            ax = axes[row, column]
            image_transform = Affine2D().rotate(map_yaw).translate(ox, oy)
            # Raw grayscale image: this is not Nav2's inflated costmap.
            ax.imshow(map_image, cmap='gray', vmin=0, vmax=255, origin='upper',
                      extent=[0, width*res, 0, height_px*res],
                      transform=image_transform + ax.transData)
            ax.scatter(points[:, 0], points[:, 1], s=2, color='red', alpha=0.45,
                       label='VLMap geometry, height 0.35-1.5m')
            corners = image_transform.transform([[0, 0], [width*res, 0],
                                                  [0, height_px*res], [width*res, height_px*res]])
            combined = np.vstack([corners, points])
            ax.set_xlim(combined[:, 0].min()-0.3, combined[:, 0].max()+0.3)
            ax.set_ylim(combined[:, 1].min()-0.3, combined[:, 1].max()+0.3)
            ax.set_aspect('equal')
            assumption = 'Current runtime assumption' if row == 0 else 'First-pose transform hypothesis'
            ax.set_title(f'{map_path}\n{assumption}')
            ax.set_xlabel('map X (m)')
            ax.set_ylabel('map Y (m)')
            ax.grid(alpha=0.2)
            ax.legend(loc='best', fontsize=8)
        print(f'Map: {map_path}, resolution={res}, origin={metadata["origin"]}, size={width}x{height_px}')
    fig.suptitle('Alignment inspection: red geometry should follow physical map structure\n'
                 'Stored files only; does not verify live localization or semantic laptop boundary.')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f'First pose: x={px:.6f}m, y={py:.6f}m, yaw={np.degrees(yaw):.3f}deg')
    print(f'Wrote {args.output}; no map or navigation parameters were changed.')


if __name__ == '__main__':
    main()
