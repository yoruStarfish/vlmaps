"""Saved local-grid decoding and native hit/miss integration checks."""

from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.rtabmap_grid_io import (
    decode_matrix, grid_parameters, optimized_poses, write_payload,
)


def compress(array, kind):
    return zlib.compress(array.tobytes()) + struct.pack('<iii', *array.shape[:2], kind)


class GridIoTests(unittest.TestCase):
    def test_multichannel_cells_roundtrip(self):
        points = np.array([[[1., .2], [2., .4]]], dtype='<f4')
        decoded, kind = decode_matrix(compress(points, 13))
        np.testing.assert_array_equal(decoded, points)
        self.assertEqual(kind, 13)

    def test_empty_cells(self):
        self.assertEqual(decode_matrix(None)[0].size, 0)

    def test_truncated_matrix_rejected(self):
        with self.assertRaises(ValueError):
            decode_matrix(b'bad')
        with self.assertRaises(ValueError):
            decode_matrix(zlib.compress(b'abcd') + struct.pack('<iii', 1, 2, 13))

    def test_optimized_poses_keep_full_precision(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE Admin(opt_ids BLOB,opt_poses BLOB)')
        ids = np.array([[1]], dtype='<i4')
        pose = np.eye(4, dtype='<f4')[:3]
        pose[0, 3] = np.float32(.123456789)
        db.execute('INSERT INTO Admin VALUES (?,?)',
                   (compress(ids, 4), compress(pose.reshape(1, 12), 5)))
        result = optimized_poses(db)
        np.testing.assert_array_equal(result[1], pose)

    def test_only_grid_parameters_enter_payload(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE Info(parameters TEXT)')
        db.execute('INSERT INTO Info VALUES (?)',
                   ('Grid/CellSize:0.05;GridGlobal/ProbMiss:0.4;Mem/STMSize:10',))
        self.assertEqual(grid_parameters(db), {'Grid/CellSize': '0.05', 'GridGlobal/ProbMiss': '0.4'})

    def test_native_fusion_can_overturn_an_earlier_hit(self):
        helper = (Path(__file__).resolve().parents[2]
                  / 'temp/rtabmap_grid_replay/build/rtabmap_grid_replay')
        if not helper.exists():
            self.skipTest('Run replay_rtabmap_grids.py once to build the native helper')
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE Data(id INTEGER,ground_cells BLOB,obstacle_cells BLOB,'
                   'empty_cells BLOB,cell_size REAL,view_point_x REAL,view_point_y REAL,view_point_z REAL)')
        points = compress(np.array([[[1., .2],[1., .2]]], dtype='<f4'), 13)
        db.execute('INSERT INTO Data VALUES (1,NULL,?,NULL,.05,0,0,0)', (points,))
        for ident in range(2, 6):
            db.execute('INSERT INTO Data VALUES (?,NULL,NULL,?,.05,0,0,0)', (ident, points))
        params = {'Grid/CellSize': '.05', 'GridGlobal/OccupancyThr': '.5',
                  'GridGlobal/ProbHit': '.7', 'GridGlobal/ProbMiss': '.4'}
        pose = np.eye(4, dtype=np.float32)[:3]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            observed = []
            for count in (1, 5):
                source, output = path / 'input.bin', path / 'output.bin'
                write_payload(db, {i: pose for i in range(1, count + 1)}, params, source)
                subprocess.run([str(helper), str(source), str(output), 'batch'],
                               check=True, capture_output=True)
                raw = output.read_bytes()
                rows, cols, x, y, size = struct.unpack('<iifff', raw[8:28])
                image = np.frombuffer(raw[28:], dtype=np.int8).reshape(rows, cols)
                col, row = int((1. - x) / size), int((.2 - y) / size)
                observed.append(int(image[row, col]))
                from vlmaps.utils.depth_occupancy import read_confidence
                confidence=read_confidence(str(output)+'.confidence.bin',(rows,cols),
                    dict(x_min=x,y_min=y,resolution=size))
                flipped_row=rows-1-row
                self.assertEqual(int(confidence['hit_frames'][flipped_row,col]),1)
                self.assertEqual(int(confidence['free_frames'][flipped_row,col]),count-1)
                if count==5:
                    self.assertLess(int(confidence['probability'][flipped_row,col]),50)
                if count == 5:
                    # Removing empty-space evidence must preserve a true hit.
                    # Fix the canvas so raster-origin changes cannot masquerade
                    # as a hit/miss effect; the full-input control stays exact.
                    ablated, control = path / 'ablated.bin', path / 'control.bin'
                    subprocess.run([str(helper), str(source), str(ablated),
                                    'batch-no-free', str(output)], check=True, capture_output=True)
                    subprocess.run([str(helper), str(source), str(control),
                                    'batch', str(output)], check=True, capture_output=True)
                    self.assertEqual(control.read_bytes(), raw)
                    ablated_raw = ablated.read_bytes()
                    self.assertEqual(ablated_raw[:28], raw[:28])
                    ablated_image = np.frombuffer(ablated_raw[28:], np.int8).reshape(rows, cols)
                    self.assertEqual(int(ablated_image[row, col]), 100)
            self.assertEqual(observed, [100, 0])


if __name__ == '__main__':
    unittest.main()
