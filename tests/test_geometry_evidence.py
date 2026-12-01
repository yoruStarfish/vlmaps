"""Regression checks for conservative 3D visibility and deletion-only output."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.geometry_evidence import (
    candidate_mask, frame_evidence, removable_voxels, update_evidence,
)


class GeometryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.index = np.full((80, 80, 20), -1, dtype=np.int32)
        self.index[30, 40, 5] = 0  # x=1 m, y=0, z=.5 m.
        self.k = np.array([[1., 0, .5], [0, 1, .5], [0, 0, 1]])
        self.tf = np.array([[0., 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, .5], [0, 0, 0, 1]])
        self.options = dict(hit_probability=.7, miss_probability=.4,
                            min_free_frames=8, clear_probability=.3)

    def cast(self, depth, tf=None):
        return frame_evidence(np.array([[depth]], float), self.k,
                              self.tf if tf is None else tf, self.index, .1,
                              pixel_stride=1)

    def test_valid_ray_to_farther_surface_provides_free_evidence(self):
        hits, misses = self.cast(2.)
        self.assertEqual(hits.tolist(), [])
        self.assertEqual(misses.tolist(), [0])

    def test_invalid_depth_is_not_free_space(self):
        for depth in [0., float('nan'), float('inf'), 65.535]:
            hits, misses = self.cast(depth)
            self.assertEqual(len(hits) + len(misses), 0)

    def test_near_surface_occludes_voxel_behind_it(self):
        self.assertEqual(self.cast(.8)[1].tolist(), [])

    def test_surface_and_margin_are_not_carved_free(self):
        hits, misses = self.cast(1.)
        self.assertEqual(hits.tolist(), [0])
        self.assertEqual(misses.tolist(), [])

    def test_endpoint_uncertainty_protects_adjacent_existing_voxels(self):
        self.index[29, 40, 5] = 1
        hits, _ = self.cast(1.)
        self.assertEqual(hits.tolist(), [0, 1])

    def test_ray_above_object_does_not_erase_lower_voxel(self):
        tf = self.tf.copy()
        tf[2, 3] = 1.5
        self.assertEqual(self.cast(2., tf)[1].tolist(), [])

    def test_distant_valid_depth_can_clear_without_a_fake_endpoint(self):
        hits, misses = self.cast(4.)
        self.assertEqual(hits.tolist(), [])
        self.assertEqual(misses.tolist(), [0])

    def test_many_pixels_are_one_vote_and_hits_override_misses(self):
        state = self.state()
        update_evidence(state, np.array([0, 0, 0]), np.array([0, 0]), 0, self.options)
        self.assertEqual(state['hits'][0], 1)
        self.assertEqual(state['misses'][0], 0)

    def state(self):
        return dict(hits=np.zeros(1, np.uint32), misses=np.zeros(1, np.uint32),
                    last_hits=np.full(1, -1, np.int32), last_misses=np.full(1, -1, np.int32),
                    log_odds=np.full(1, np.log(.7 / .3), np.float32))

    def test_requires_multiple_free_frames_and_recovers_on_new_hit(self):
        state = self.state()
        for frame in range(7):
            update_evidence(state, np.array([], int), np.array([0]), frame, self.options)
        self.assertFalse(removable_voxels(state, self.options)[0])
        update_evidence(state, np.array([], int), np.array([0]), 7, self.options)
        self.assertTrue(removable_voxels(state, self.options)[0])
        update_evidence(state, np.array([0]), np.array([], int), 8, self.options)
        self.assertFalse(removable_voxels(state, self.options)[0])

    def test_all_heights_in_cell_must_have_free_evidence(self):
        original = np.zeros((5, 5), bool)
        original[2, 2] = True
        positions = np.array([[2, 2, 5], [2, 2, 6]])
        keep = candidate_mask(original, positions, np.array([True, False]), 5,
                              (0, 0), .1, .35, 1.5, 0)
        np.testing.assert_array_equal(keep, original)
        clear = candidate_mask(original, positions, np.array([True, True]), 5,
                               (0, 0), .1, .35, 1.5, 0)
        self.assertFalse(clear.any())
        self.assertFalse((clear & ~original).any())

    def test_clearing_does_not_split_wall_into_new_small_islands(self):
        original = np.zeros((9, 9), bool)
        original[4, 1:8] = True
        result = candidate_mask(original, np.array([[4, 4, 5]]), np.array([True]),
                                9, (0, 0), .1, .35, 1.5, 4)
        np.testing.assert_array_equal(result, original)

    def test_fragment_guard_restores_a_bridge_instead_of_undoing_all_evidence(self):
        original = np.zeros((16, 16), bool)
        original[4, 1:14] = True
        positions = np.array([[4, 5, 5], [4, 10, 5]])
        result = candidate_mask(original, positions, np.array([True, True]),
                                16, (0, 0), .1, .35, 1.5, 4)
        self.assertFalse(result[4, 5])
        self.assertTrue(result[4, 10])
        self.assertFalse((result & ~original).any())

    def test_coherent_deletion_requirement_prevents_single_cell_pinholes(self):
        original = np.ones((9, 9), bool)
        result = candidate_mask(original, np.array([[4, 4, 5]]), np.array([True]),
                                9, (0, 0), .1, .35, 1.5, 0,
                                clear_patch_min_cells=4, clear_patch_opening=1,
                                gaussian_sigma=1)
        np.testing.assert_array_equal(result, original)

    def test_smoothing_can_only_restore_original_cells(self):
        original = np.zeros((12, 12), bool)
        original[2:10, 2:10] = True
        positions = np.array([[r, c, 5] for r in range(3, 8) for c in range(3, 8)])
        result = candidate_mask(original, positions, np.ones(len(positions), bool),
                                12, (0, 0), .1, .35, 1.5, 0,
                                clear_patch_min_cells=4, clear_patch_opening=1,
                                gaussian_sigma=1)
        self.assertFalse((result & ~original).any())
        removed = original & ~result
        allowed = np.zeros_like(original)
        allowed[3:8, 3:8] = True
        self.assertFalse((removed & ~allowed).any())
        self.assertTrue(removed.any())


if __name__ == '__main__':
    unittest.main()
