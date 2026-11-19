"""Synthetic geometry and semantic spillover regressions, no ROS nodes."""
import unittest

import numpy as np
from shapely.geometry import box

from vlmaps.robot.relation_search import (
    RelationCandidate, build_relation_candidates, connected_groups,
    rank_relation_pairs,
)


def candidate(index, polygon, quality=1.0, surfaces=(), accepted=True):
    return RelationCandidate(index, polygon, 12, 12, (0.2, 0.2, 0.1),
                             (0.8, 0.9), 0.2, quality, accepted, '',
                             frozenset(surfaces))


class RelationSearchTests(unittest.TestCase):
    def build(self, cup, laptop=(), table=(), extra_scores=None):
        groups = (cup, laptop, table)
        positions = np.asarray([p for group in groups for p in group], dtype=float)
        scores = np.zeros((len(positions), 4))
        offset = 0
        for label, group in enumerate(groups):
            scores[offset:offset+len(group), label] = 0.5
            offset += len(group)
        if extra_scores is not None:
            scores = extra_scores
        return build_relation_candidates(
            positions, scores, ['paper cup', 'laptop', 'table', 'other'],
            np.full(len(positions), 3), ('paper cup', 'laptop'), 0.05)

    def test_unexpanded_components_do_not_merge_across_gap(self):
        self.assertEqual(len(connected_groups(np.array([
            [0, 0, 0], [1, 1, 1], [4, 1, 1]]))), 2)

    def test_single_weak_voxel_remains_diagnostic_not_goal(self):
        result = self.build([(0, 0, 16)])['paper cup'][0]
        self.assertFalse(result.accepted)
        self.assertIn('不足', result.reason)

    def test_tied_semantics_do_not_become_confident_from_many_voxels(self):
        cup = [(r, c, 16) for r in range(4) for c in range(4)]
        result = self.build(cup, extra_scores=np.zeros((16, 4)))['paper cup'][0]
        self.assertFalse(result.accepted)
        self.assertIn('支持不足', result.reason)

    def test_high_score_large_cup_spillover_cannot_win(self):
        cup = [(r, c, 16) for r in range(15) for c in range(15)]
        result = self.build(cup)['paper cup'][0]
        self.assertGreater(result.margin, 0.2)
        self.assertFalse(result.accepted)
        self.assertIn('尺寸', result.reason)

    def test_unfiltered_mode_retains_whole_large_and_singleton_components(self):
        positions = np.array([(r, c, 16) for r in range(15) for c in range(15)]
                             + [(100, 100, 16)])
        scores = np.tile([0.5, 0.0], (len(positions), 1))
        result = build_relation_candidates(
            positions, scores, ['paper cup', 'laptop'], np.ones(len(positions)),
            ('paper cup', 'laptop'), 0.05, filter_candidates=False,
            infer_surfaces=False)['paper cup']
        self.assertEqual([c.voxel_count for c in result], [225, 1])
        self.assertTrue(all(c.accepted for c in result))

    def test_large_projected_laptop_is_allowed(self):
        laptop = [(r, c, 16) for r in range(24) for c in range(24)]
        result = self.build([], laptop)['laptop'][0]
        self.assertTrue(result.accepted)

    def test_raw_core_envelope_not_display_dilation(self):
        result = self.build([(10, 10, 16), (10, 11, 16),
                             (11, 10, 16)])['paper cup'][0]
        self.assertTrue(result.accepted)
        self.assertEqual(result.polygon.bounds, (9.5, 9.5, 11.5, 11.5))

    def test_missing_category_does_not_fall_back_to_unverified_contour(self):
        with self.assertRaisesRegex(RuntimeError, '類別'):
            build_relation_candidates(np.zeros((1, 3)), np.zeros((1, 2)),
                                      ['laptop', 'other'], np.ones(1),
                                      ('paper cup', 'laptop'), 0.05)

    def test_nonfinite_raw_data_is_rejected(self):
        with self.assertRaises(ValueError):
            build_relation_candidates(np.zeros((1, 3)), np.array([[np.nan, 1]]),
                                      ['paper cup', 'laptop'], np.ones(1),
                                      ('paper cup', 'laptop'), 0.05)

    def test_overlap_no_longer_automatically_beats_adjacent_pair(self):
        targets = [candidate(0, box(0, 0, 2, 2)),
                   candidate(1, box(4, 0, 6, 2))]
        references = [candidate(0, box(0, 0, 2, 2)),
                      candidate(1, box(7, 0, 9, 2))]
        ranked, _ = rank_relation_pairs(targets, references, 0.05, 0.8)
        self.assertEqual((ranked[0]['target'], ranked[0]['reference']), (1, 1))

    def test_best_pair_considers_all_references_not_first(self):
        targets = [candidate(0, box(0, 0, 2, 2))]
        references = [candidate(0, box(100, 0, 102, 2)),
                      candidate(1, box(4, 0, 6, 2))]
        ranked, _ = rank_relation_pairs(targets, references, 0.05, 0.8)
        self.assertEqual(ranked[0]['reference'], 1)
        self.assertEqual(len(ranked), 1)

    def test_support_can_outweigh_slightly_smaller_distance(self):
        targets = [candidate(0, box(0, 0, 2, 2), quality=0.1),
                   candidate(1, box(8, 0, 10, 2))]
        references = [candidate(0, box(4, 0, 6, 2))]
        ranked, _ = rank_relation_pairs(targets, references, 0.05, 0.8)
        self.assertEqual(ranked[0]['target'], 1)

    def test_shared_surface_is_evidence_not_mandatory(self):
        targets = [candidate(0, box(0, 0, 2, 2), surfaces=(4,))]
        references = [candidate(0, box(4, 0, 6, 2), surfaces=(4,))]
        ranked, _ = rank_relation_pairs(targets, references, 0.05, 0.8)
        self.assertTrue(ranked[0]['shared_surface'])
        targets[0].surface_ids = frozenset()
        unknown, _ = rank_relation_pairs(targets, references, 0.05, 0.8)
        self.assertAlmostEqual(unknown[0]['score_m']-ranked[0]['score_m'], 0.05)

    def test_two_equal_height_disconnected_tables_are_not_same_surface(self):
        cup = [(0, 0, 17), (0, 1, 17), (1, 0, 17)]
        laptop = [(0, 12, 17), (0, 13, 17), (1, 12, 17)]
        table = [(r, c, 16) for r in range(3) for c in (0, 1, 12, 13)]
        result = self.build(cup, laptop, table)
        a, b = result['paper cup'][0], result['laptop'][0]
        self.assertTrue(a.surface_ids)
        self.assertTrue(b.surface_ids)
        self.assertFalse(a.surface_ids & b.surface_ids)

    def test_rejected_hypothesis_is_not_ranked(self):
        ranked, _ = rank_relation_pairs(
            [candidate(0, box(0, 0, 2, 2), accepted=False)],
            [candidate(0, box(4, 0, 6, 2))], 0.05, 0.8)
        self.assertEqual(ranked, [])


if __name__ == '__main__':
    unittest.main()
