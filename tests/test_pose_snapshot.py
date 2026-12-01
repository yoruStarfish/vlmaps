"""Prevent mixing the same image IDs with different optimized poses/maps."""
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
import zlib

import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.pose_snapshot import (prepare_optimized_dataset,validate_pose_snapshot,
    stamp_map_snapshot,validate_map_snapshot,snapshot_image_root)

def compressed(a,kind):
    return zlib.compress(a.tobytes())+struct.pack('<iii',*a.shape[:2],kind)

class PoseSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'source';self.output=self.root/'export'
        for kind,suffix in [('rgb','png'),('depth','npy')]:
            (self.source/kind).mkdir(parents=True)
            for ident in (2,11): (self.source/kind/f'{ident}.{suffix}').write_bytes(b'example')
        np.savetxt(self.source/'poses.txt',[[0,0,0,0,0,0,1],[1,0,0,0,0,0,1]])
        self.db=self.root/'map.db'
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE Admin(opt_ids BLOB,opt_poses BLOB)')
            poses=np.repeat(np.eye(4,dtype='<f4')[None,:3],2,axis=0);poses[1,0,3]=3.5
            db.execute('INSERT INTO Admin VALUES (?,?)',
                (compressed(np.array([[2,11]],dtype='<i4'),4),compressed(poses.reshape(1,-1),5)))

    def test_exports_final_graph_and_preserves_source(self):
        before=(self.source/'poses.txt').read_bytes()
        info=prepare_optimized_dataset(self.source,self.db,self.output)
        self.assertEqual(info['node_ids'],[2,11])
        self.assertEqual(np.loadtxt(self.output/'poses.txt')[1,0],3.5)
        self.assertEqual((self.source/'poses.txt').read_bytes(),before)
        self.assertEqual(validate_pose_snapshot(self.output,require=True),info)

    def test_pose_edit_is_rejected(self):
        prepare_optimized_dataset(self.source,self.db,self.output)
        with (self.output/'poses.txt').open('a') as stream: stream.write('\n')
        with self.assertRaisesRegex(ValueError,'poses.txt changed'):
            validate_pose_snapshot(self.output,require=True)

    def test_exports_database_poses_without_input_pose_file(self):
        (self.source/'poses.txt').unlink()
        info=prepare_optimized_dataset(self.source,self.db,self.output)
        self.assertEqual(np.loadtxt(self.output/'poses.txt')[1,0],3.5)
        self.assertNotIn('source_pose_difference',info)
        self.assertFalse((self.source/'poses.txt').exists())
        self.assertEqual(validate_pose_snapshot(self.output,require=True),info)

    def test_session_results_use_single_source_image_folder(self):
        self.output=self.source/'results'
        (self.source/'poses.txt').unlink()
        info=prepare_optimized_dataset(self.source,self.db,self.output,link_images=False)
        self.assertFalse((self.output/'rgb').exists())
        self.assertFalse((self.output/'depth').exists())
        self.assertEqual(snapshot_image_root(self.output),self.source)
        self.assertEqual(validate_pose_snapshot(self.output,require=True),info)
        self.assertEqual(prepare_optimized_dataset(self.source,self.db,self.output,link_images=False),info)
        (self.source/'rgb/2.png').write_bytes(b'changed RGB')
        with self.assertRaisesRegex(ValueError,'files changed'):
            validate_pose_snapshot(self.output,require=True)

    def test_graph_change_with_same_ids_is_rejected(self):
        prepare_optimized_dataset(self.source,self.db,self.output)
        with sqlite3.connect(self.db) as db:
            poses=np.repeat(np.eye(4,dtype='<f4')[None,:3],2,axis=0);poses[1,1,3]=7
            db.execute('UPDATE Admin SET opt_poses=?',(compressed(poses.reshape(1,-1),5),))
        with self.assertRaisesRegex(ValueError,'graph changed'):
            validate_pose_snapshot(self.output,require=True)

    def test_changed_image_is_rejected(self):
        prepare_optimized_dataset(self.source,self.db,self.output)
        (self.source/'depth/2.npy').write_bytes(b'different image')
        with self.assertRaisesRegex(ValueError,'files changed'):
            validate_pose_snapshot(self.output,require=True)

    def test_h5_cannot_be_reused_from_other_poses(self):
        prepare_optimized_dataset(self.source,self.db,self.output)
        h5=self.output/'map.h5'
        with h5py.File(h5,'w') as f: f['example']=[1]
        with self.assertRaisesRegex(ValueError,'semantic H5'):
            validate_map_snapshot(self.output,h5,require=True)
        stamp_map_snapshot(self.output,h5)
        validate_map_snapshot(self.output,h5,require=True)
        with h5py.File(h5,'a') as f: f.attrs['graph_sha256']='another graph'
        with self.assertRaisesRegex(ValueError,'semantic H5'):
            validate_map_snapshot(self.output,h5,require=True)

    def test_legacy_mode_is_optional_but_strict_mode_requires_snapshot(self):
        self.assertIsNone(validate_pose_snapshot(self.source))
        with self.assertRaisesRegex(ValueError,'Missing poses_source'):
            validate_pose_snapshot(self.source,require=True)
        with self.assertRaisesRegex(ValueError,'original data'):
            prepare_optimized_dataset(self.source,self.db,self.source)

    def test_calibration_change_invalidates_h5(self):
        prepare_optimized_dataset(self.source,self.db,self.output)
        h5=self.output/'map.h5'
        with h5py.File(h5,'w') as f: f['example']=[1]
        cfg={'cell_size':.05,'cam_calib_mat':[1,0,0,0,1,0,0,0,1]}
        stamp_map_snapshot(self.output,h5,cfg=cfg)
        validate_map_snapshot(self.output,h5,require=True,cfg=cfg)
        cfg['cell_size']=.1
        with self.assertRaisesRegex(ValueError,'geometry settings changed'):
            validate_map_snapshot(self.output,h5,require=True,cfg=cfg)

if __name__=='__main__': unittest.main()
