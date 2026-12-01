"""Evidence decisions must not use reference boxes to manufacture labels."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.build_semantic_voxel_evidence import decide_exclusions


class EvidenceDecisionTests(unittest.TestCase):
    def setUp(self):
        self.candidates = dict(main=dict(name='bowl', voxel_positions=[[1, 2, 3]]),
                               single=dict(name='bowl', voxel_positions=[[4, 5, 6]]),
                               confused=dict(name='paper cup', voxel_positions=[[7, 8, 9]]))
        self.replay = dict(replay_fidelity=dict(all_weights_match_at_rtol_1e_4_atol_1e_5=True),
            groups=dict(main=[[1, 2, 3]], single=[[4, 5, 6]], confused=[[7, 8, 9]], reference=[[10, 11, 12]]),
            voxels=[dict(position=p, original_id=i, frames=n) for i, (p, n) in enumerate([
                ([1, 2, 3], 5), ([4, 5, 6], 1), ([7, 8, 9], 4), ([10, 11, 12], 1)])])
        self.verification = dict(groups={
            'main': dict(reference_roi_used_to_define_region=False, passes_predeclared_verification=True, consensus_class='bowl'),
            'single': dict(reference_roi_used_to_define_region=False, passes_predeclared_verification=False, consensus_class='bowl'),
            'confused': dict(reference_roi_used_to_define_region=False, passes_predeclared_verification=True, consensus_class='water pitcher'),
            'reference': dict(reference_roi_used_to_define_region=True, passes_predeclared_verification=True, consensus_class='bowl')})

    def test_keeps_supported_class_and_rejects_single_frame_and_verified_confusion(self):
        rejected, decisions = decide_exclusions(self.candidates, self.replay, self.verification)
        self.assertEqual(set(rejected), {1, 2})
        self.assertEqual(len(decisions), 3)
        self.assertNotIn('replacement_class', rejected[2])

    def test_reference_roi_cannot_trigger_a_correction(self):
        rejected, _ = decide_exclusions(self.candidates, self.replay, self.verification)
        self.assertNotIn(3, rejected)

    def test_unconfirmed_alternative_does_not_override_model(self):
        self.verification['groups']['confused']['passes_predeclared_verification'] = False
        rejected, _ = decide_exclusions(self.candidates, self.replay, self.verification)
        self.assertNotIn(2, rejected)

    def test_mismatched_replay_is_rejected(self):
        self.replay['replay_fidelity']['all_weights_match_at_rtol_1e_4_atol_1e_5'] = False
        with self.assertRaisesRegex(ValueError, 'did not match'):
            decide_exclusions(self.candidates, self.replay, self.verification)

    def test_ungrounded_component_cannot_supply_a_decision(self):
        self.candidates.pop('confused')
        with self.assertRaisesRegex(ValueError, 'automatically selected'):
            decide_exclusions(self.candidates, self.replay, self.verification)


if __name__ == '__main__':
    unittest.main()
