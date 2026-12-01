"""Build explicit voxel exclusions from validated replay and image verification.

This produces an optional renderer input, never edits map features or poses,
and never invents or relocates a class. Unassessed voxels remain unchanged.
Reference-ROI groups are excluded from automatic correction decisions.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

def decide_exclusions(candidate_groups, replay, verification, minimum_frames=2):
    if minimum_frames < 1:
        raise ValueError('Minimum independent frames must be positive')
    if not replay['replay_fidelity']['all_weights_match_at_rtol_1e_4_atol_1e_5']:
        raise ValueError('Geometry replay did not match the source map')
    candidates = {frozenset(map(tuple, r['voxel_positions'])): r['name'] for r in candidate_groups.values()}
    observations = {tuple(r['position']): r for r in replay['voxels']}
    exclusions, decisions = {}, []
    for group, positions in replay['groups'].items():
        verified = verification['groups'].get(group, {})
        if verified.get('reference_roi_used_to_define_region', True):
            continue
        original_class = candidates.get(frozenset(map(tuple, positions)))
        if original_class is None:
            raise ValueError('Correction group is not an automatically selected semantic component')
        contradicted = (verified.get('passes_predeclared_verification', False)
                        and verified.get('consensus_class') != original_class)
        rejected = []
        for position in positions:
            record = observations[tuple(position)]
            reasons = []
            if record['frames'] < minimum_frames:
                reasons.append('fewer than '+str(minimum_frames)+' independent source frames')
            if contradicted:
                reasons.append('multi-view image classification contradicts '+original_class+
                               ': '+str(verified['consensus_class']))
            if reasons:
                exclusions[record['original_id']] = dict(position=position, original_class=original_class,
                                                         reasons=reasons)
                rejected.append(record['original_id'])
        decisions.append(dict(group=group, original_class=original_class, assessed_voxels=len(positions),
            excluded_voxels=len(rejected), image_consensus=verified.get('consensus_class'),
            image_verification_passed=verified.get('passes_predeclared_verification', False)))
    return exclusions, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-map', type=Path, required=True)
    parser.add_argument('--candidate-trace', type=Path, required=True)
    parser.add_argument('--fusion-trace', type=Path, required=True)
    parser.add_argument('--feature-report', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--minimum-frames', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_map.resolve()
    output = args.output.resolve()
    if source == output:
        raise ValueError('Evidence output must not replace the source H5')
    candidate = json.loads(args.candidate_trace.read_text())
    replay = json.loads(args.fusion_trace.read_text())
    features = json.loads(args.feature_report.read_text())
    verification = json.loads(args.verification.read_text())
    if not features['legacy_replay']['exact_feature_array_match']:
        raise ValueError('Feature replay did not exactly reproduce the source map')
    exclusions, decisions = decide_exclusions(candidate['groups'], replay, verification, args.minimum_frames)
    with h5py.File(source, 'r') as h5:
        positions = h5['grid_pos'][:]
        original_weights = h5['weight'][:]
    for record in replay['voxels']:
        idx = record['original_id']
        if (not np.array_equal(positions[idx], record['position'])
                or float(original_weights[idx]) != record['stored_weight']):
            raise ValueError('Replay indices/weights belong to another map')
    keep = np.ones(len(positions), bool)
    keep[list(exclusions)] = False
    stat = source.stat()
    metadata = dict(source_map=str(source), source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
        categories=features['names'], policy=dict(minimum_independent_frames=args.minimum_frames,
            contradictory_class_requires='predeclared multi-view image verification',
            geometry_replay_matches=True, feature_replay_matches_exactly=True,
            reference_roi_corrections_allowed=False, unassessed_voxels='unchanged',
            exclusions_only=True, feature_or_position_modifications=False),
        replayed_voxels=len(replay['voxels']),
        assessed_voxels=sum(r['assessed_voxels'] for r in decisions),
        excluded_voxels=len(exclusions), group_decisions=decisions,
        excluded_voxel_reasons={str(i): r for i, r in exclusions.items()},
        input_reports=dict(candidate=str(args.candidate_trace.resolve()), replay=str(args.fusion_trace.resolve()),
            features=str(args.feature_report.resolve()), verification=str(args.verification.resolve())),
        note='Partial diagnostic evidence, not full-map validation. No replacement class is supplied.')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, grid_pos=positions, keep_voxels=keep, metadata_json=np.array(json.dumps(metadata)))
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(dict(output=str(output), excluded_voxels=len(exclusions), decisions=decisions)), flush=True)


if __name__ == '__main__':
    main()
