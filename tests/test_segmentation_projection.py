"""H5 objects must survive occupancy-independent, multi-height projection."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.map.generate_segmentation_map import (
    project_semantics, render_labels, palette_for, categories,
    archive_geometry_renderer_outputs, UNOBSERVED, AMBIGUOUS,
    load_voxel_evidence,
    parse_args, SESSION_DIR, WORKSPACE,
)


class SemanticProjectionTests(unittest.TestCase):
    def test_default_segmentation_uses_build_session_results(self):
        _, args = parse_args([])
        self.assertEqual(args.data, (SESSION_DIR/'results').resolve())
        self.assertEqual(args.output, args.data/'segmentation')

    def test_session_override_and_legacy_map_paths(self):
        _, args = parse_args(['--session', 'dataset_visual_slam/new_run'])
        self.assertEqual(args.data, WORKSPACE/'dataset_visual_slam/new_run/results')
        _, args = parse_args(['--data', 'dataset_optimized'])
        self.assertEqual(args.data, WORKSPACE/'dataset_optimized')
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            parse_args(['--session', 'new_run', '--data', 'dataset_optimized'])

    def test_evidence_exclusion_reveals_existing_table_without_moving_voxels(self):
        pos = np.array([[10, 20, 12], [10, 20, 15]])
        scores = np.array([[.95, .2, .1], [.1, .9, .2]])
        labels, masks, observed, stats = project_semantics(scores, pos, (10, 10, 20, 20),
            ['table', 'paper cup', 'other'], voxel_eligible=np.array([True, False]))
        self.assertEqual(labels[0, 0], 0)
        self.assertTrue(masks[0, 0, 0])
        self.assertFalse(masks[1].any())
        self.assertTrue(observed[0, 0])
        self.assertEqual(stats[1]['projected_cells'], 0)

    def test_excluded_observation_does_not_manufacture_other_or_free_space(self):
        pos = np.array([[0, 0, 1]])
        labels, masks, observed, _ = project_semantics(np.array([[.9, .1]]), pos,
            (0, 0, 0, 0), ['bowl', 'other'], voxel_eligible=np.array([False]))
        self.assertEqual(labels[0, 0], AMBIGUOUS)
        self.assertFalse(masks.any())
        self.assertTrue(observed[0, 0])
        for invalid in [np.array([1]), np.array([True, False])]:
            with self.assertRaisesRegex(ValueError, 'boolean'):
                project_semantics(np.array([[.9, .1]]), pos, (0, 0, 0, 0),
                    ['bowl', 'other'], voxel_eligible=invalid)

    def test_evidence_is_bound_to_map_positions_source_and_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'map.h5df'
            source.write_bytes(b'original map')
            stat = source.stat()
            names = ['bowl', 'other']
            pos = np.array([[1, 2, 3], [4, 5, 6]])
            metadata = dict(categories=names, source_map=str(source.resolve()),
                source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                policy={'minimum_independent_frames': 2})
            path = Path(folder)/'evidence.npz'
            np.savez_compressed(path, grid_pos=pos, keep_voxels=np.array([True, False]),
                metadata_json=np.array(json.dumps(metadata)))
            keep, loaded = load_voxel_evidence(path, pos, names, source)
            np.testing.assert_array_equal(keep, [True, False])
            self.assertEqual(loaded, metadata)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_voxel_evidence(path, pos[::-1], names, source)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_voxel_evidence(path, pos, names[::-1], source)
            source.write_bytes(b'changed map content')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_voxel_evidence(path, pos, names, source)

    def test_small_object_is_not_hidden_by_confident_supporting_table(self):
        pos=np.array([[10,20,12],[10,20,15]])
        scores=np.array([[.95,.2,.1],[.5,.6,.1]])
        labels,masks,observed,stats=project_semantics(scores,pos,(10,10,20,20),['table','paper cup','other'])
        self.assertEqual(labels[0,0],1)
        self.assertTrue(masks[0,0,0]);self.assertTrue(masks[1,0,0])
        self.assertEqual(stats[1]['projected_cells'],1)
        self.assertTrue(observed[0,0])

    def test_each_class_mask_keeps_objects_hidden_by_other_object_at_same_xy(self):
        pos=np.array([[10,20,4],[10,20,10]])
        scores=np.array([[.9,.2,.1],[.1,.8,.1]])
        labels,masks,_,stats=project_semantics(scores,pos,(10,10,20,20),['plant','bottle','other'])
        self.assertEqual(labels[0,0],1)
        np.testing.assert_array_equal(masks[:,0,0],[True,True,False])
        self.assertEqual(stats[0]['hidden_in_overview_cells'],1)

    def test_no_obstacle_height_cutoff_and_complete_h5_crop_required(self):
        pos=np.array([[10,20,0],[10,21,39]])
        scores=np.array([[.1,.9,0],[.1,.9,0]])
        labels,_,_,_=project_semantics(scores,pos,(10,10,20,21),['floor','plant','other'])
        np.testing.assert_array_equal(labels,[[1,1]])
        with self.assertRaisesRegex(ValueError,'discard H5 voxels'):
            project_semantics(scores,pos,(10,10,20,20),['floor','plant','other'])

    def test_permuting_categories_and_voxels_does_not_change_physical_label(self):
        pos=np.array([[5,8,5],[5,8,10]])
        scores=np.array([[.9,.2,.1],[.6,.8,.1]])
        names=['table','bottle','other'];order=[2,1,0]
        first=project_semantics(scores,pos,(5,5,8,8),names)[0]
        second=project_semantics(scores[::-1][:,order],pos[::-1],(5,5,8,8),[names[i] for i in order])[0]
        self.assertEqual(first[0,0],order[second[0,0]])

    def test_no_model_winner_is_not_filled_or_relabelled_as_missing_class(self):
        pos=np.array([[0,0,5],[0,1,6]])
        scores=np.array([[.5,.5,.1],[.1,.2,.9]])
        labels,masks,observed,stats=project_semantics(scores,pos,(0,0,0,2),['bucket','fire extinguisher','other'])
        np.testing.assert_array_equal(labels,[[AMBIGUOUS,2,UNOBSERVED]])
        self.assertFalse(masks[:2].any())
        self.assertEqual(stats[0]['winning_voxels'],0)
        np.testing.assert_array_equal(observed,[[True,True,False]])

    def test_user_vocabulary_has_colors_and_background_is_not_free_space(self):
        names=categories+['other'];palette=palette_for(names)
        for name in ['plant','pail','fire extinguisher','bowl']:
            self.assertIn(name,palette)
        self.assertEqual(len({tuple(color) for color in palette.values()}),len(names))
        labels=np.array([[UNOBSERVED,AMBIGUOUS,names.index('other'),names.index('pail')]])
        image=render_labels(labels,names,palette)
        np.testing.assert_array_equal(image[0,:3],[[255]*3]*3)
        np.testing.assert_array_equal(image[0,3],palette['pail'])

    def test_invalid_or_misaligned_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            project_semantics(np.array([[1.,0.]]),np.array([[0,0,5],[0,0,6]]),(0,0,0,0),['table','other'])
        with self.assertRaises(ValueError):
            project_semantics(np.array([[np.nan,0.]]),np.array([[0,0,5]]),(0,0,0,0),['table','other'])

    def test_previous_geometry_renderer_states_are_archived(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            (output/'segmentation_map.json').write_text(json.dumps({'geometry_source':'raw_depth_geometry'}))
            old=output/'segmentation_states.npy';np.save(old,np.array([[-1,100]],np.int8))
            original=old.read_bytes()
            archive_geometry_renderer_outputs(output)
            self.assertFalse(old.exists())
            self.assertEqual((output/'previous_geometry_gated/segmentation_states.npy').read_bytes(),original)

    def test_cli_uses_h5_without_generating_or_loading_navigation_geometry(self):
        from vlmaps.map import generate_segmentation_map as renderer
        class SemanticOnlyMap:
            def __init__(self,cfg,data):
                self.gs=20;self.cs=.05;self.grid_pos=np.array([[2,3,16]])
                self.grid_feat=np.ones((1,2));self.map_save_path=Path(data)/'vlmap/vlmaps.h5df'
            def load_map(self,data):pass
            def _init_clip(self):pass
            def init_categories(self,names):return np.array([[.9,.1]])
            def generate_obstacle_map(self,*args,**kwargs):raise AssertionError('Navigation geometry called')
            def uses_geometry_obstacles(self):raise AssertionError('External geometry dependency')
        with tempfile.TemporaryDirectory() as folder:
            config=Path(folder)/'config.yaml';config.write_text('data_dir: '+folder+'\n')
            (Path(folder)/'vlmap').mkdir()
            (Path(folder)/'vlmap/vlmaps.h5df').touch()
            args=['generate_segmentation_map.py','--config',str(config),'--data',folder,
                  '--categories','sandwich']
            with patch('vlmaps.map.vlmap.VLMap',SemanticOnlyMap), \
                 patch('vlmaps.utils.pose_snapshot.validate_map_snapshot'), \
                 patch.object(renderer,'save_outputs') as save, patch.object(sys,'argv',args):
                renderer.main()
            metadata=save.call_args.args[-1]
            self.assertEqual(metadata['source'],'vlmaps_h5')
            self.assertEqual(metadata['class_statistics'][0]['winning_voxels'],1)


if __name__=='__main__': unittest.main()
