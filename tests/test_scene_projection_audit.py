"""Independent coordinate and depth-visibility checks for scene diagnosis."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.diagnose_scene_projection import project_world, depth_supported_pixels, diverse_sources


class SceneProjectionAuditTests(unittest.TestCase):
    def test_optical_forward_and_right_axes_in_ros_base(self):
        tf = np.eye(4)
        tf[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        tf[:3, 3] = [1, 2, 3]
        k = np.array([[100, 0, 10], [0, 100, 20], [0, 0, 1]])
        uv, z = project_world(np.array([[3, 2, 3], [3, 1, 3], [3, 2, 2]]), tf, k)
        np.testing.assert_allclose(z, [2, 2, 2])
        np.testing.assert_allclose(uv, [[9.5, 19.5], [59.5, 19.5], [9.5, 69.5]])

    def test_visibility_requires_positive_depth_and_surface_agreement(self):
        depth = np.ones((4, 4))*2
        points = np.array([[1, 1, 2], [1, 1, 1], [-1, -1, -2], [20, 1, 2]])
        ids, pixels = depth_supported_pixels(points, np.eye(4), np.eye(3), depth, tolerance=.1)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(pixels, [[0, 0]])

    def test_invalid_sensor_depth_does_not_support_voxel(self):
        points = np.array([[1, 1, 2]])
        for value in [np.nan, 0, 4]:
            ids, _ = depth_supported_pixels(points, np.eye(4), np.eye(3), np.full((4, 4), value))
            self.assertEqual(len(ids), 0)

    def test_source_selection_spans_time_instead_of_repeating_nearby_frames(self):
        rows = [dict(frame=f, supported_voxels=n) for f, n in [(100, 50), (101, 49), (160, 40), (240, 30)]]
        chosen = diverse_sources(rows, count=3, separation=30)
        self.assertEqual([r['frame'] for r in chosen], [100, 160, 240])


if __name__ == '__main__':
    unittest.main()
