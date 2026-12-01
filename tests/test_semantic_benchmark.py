"""Geometry and evaluation checks for the offline semantic comparison."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.benchmark_semantic_methods import (
    sliding_windows, pixel_aligned_scores, box_iou, evaluate_labels, evaluate_detections,
)
from application.check_semantic_projection import pose_matrices, world_points
from omegaconf import OmegaConf


class SemanticBenchmarkTests(unittest.TestCase):
    def test_fixed_grid_covers_edges_and_small_images(self):
        for w, h, tw, th in [(640, 480, 160, 120), (17, 13, 100, 100), (19, 11, 7, 5)]:
            coverage = np.zeros((h, w), int)
            for x0, y0, x1, y1 in sliding_windows(w, h, tw, th):
                coverage[y0:y1, x0:x1] += 1
            self.assertTrue(coverage.all())
        with self.assertRaises(ValueError):
            sliding_windows(10, 10, 5, 5, 0)

    def test_pixel_mapping_matches_builder_camera_projection(self):
        scores = np.arange(3*4*2).reshape(3, 4, 2)
        result = pixel_aligned_scores(scores, 7, 9)
        for y in range(7):
            for x in range(9):
                fx, fy = int((x+.5)*4/9-.5), int((y+.5)*3/7-.5)
                np.testing.assert_array_equal(result[y, x], scores[fy, fx])

    def test_iou_handles_no_overlap_and_exact_matches(self):
        self.assertEqual(box_iou([0, 0, 2, 2], [0, 0, 2, 2]), 1.)
        self.assertEqual(box_iou([0, 0, 2, 2], [3, 3, 5, 5]), 0.)
        self.assertAlmostEqual(box_iou([0, 0, 2, 2], [1, 1, 3, 3]), 1/7)

    def test_metrics_distinguish_roi_coverage_from_negative_errors(self):
        names = ['bucket', 'paper cup', 'bowl', 'fire extinguisher', 'other']
        labels = np.array([[0, 0, 4, 4], [0, 4, 4, 1]])
        record = dict(objects=[dict(name='bucket', box=[0, 0, 2, 2])], negative_regions=[[2, 0, 4, 2]])
        result = evaluate_labels(labels, names, record)
        self.assertEqual(result['positives'][0]['target_pixel_fraction'], .75)
        self.assertEqual(result['negatives'][0]['target_pixel_fractions']['paper cup'], .25)

    def test_detector_box_union_does_not_double_count_negatives(self):
        record = dict(objects=[dict(name='bucket', box=[0, 0, 2, 2])], negative_regions=[[2, 0, 4, 2]])
        detections = [dict(name='bucket', box=[0, 0, 3, 2], score=.8)]*2
        result = evaluate_detections(detections, record)
        self.assertAlmostEqual(result['positives'][0]['best_iou'], 2/3)
        self.assertEqual(result['negatives'][0]['target_box_coverage']['bucket'], .5)

    def test_relative_pose_keeps_camera_translation_and_removes_initial_base_pose(self):
        cfg = OmegaConf.create(dict(pose_info=dict(base_forward_axis=[1, 0, 0],
            base_left_axis=[0, 1, 0], base_up_axis=[0, 0, 1],
            base2cam_rot=np.eye(3).ravel().tolist(), base2cam_translation=[.2, 0, .8], camera_height=.8)))
        poses = np.array([[10, 20, 0, 0, 0, 0, 1], [11, 20, 0, 0, 0, 0, 1]])
        first, second = pose_matrices(poses, cfg)
        np.testing.assert_allclose(first[:3, 3], [.2, 0, .8])
        np.testing.assert_allclose(second[:3, 3], [1.2, 0, .8])

    def test_depth_validity_and_pixel_center_backprojection(self):
        depth = np.array([[1., 0.], [np.nan, 4.]])
        points, valid = world_points([[0, 0], [1, 0], [0, 1], [1, 1]], depth,
            np.eye(3), np.eye(4), .5, 3.)
        np.testing.assert_array_equal(valid, [True, False, False, False])
        np.testing.assert_allclose(points[0], [.5, .5, 1.])


if __name__ == '__main__':
    unittest.main()
