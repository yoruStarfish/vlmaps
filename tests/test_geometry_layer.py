"""Thin-obstacle preservation, semantic-grid alignment and trinary ROS export."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.geometry_layer import project_geometry,occupancy_image,write_geometry_outputs


class GeometryLayerTests(unittest.TestCase):
    def test_axes_and_semantic_voxel_index_are_preserved(self):
        native=np.zeros((6,6),np.int8);native[1,4]=100
        states,crop=project_geometry(native,dict(x_min=-.75,y_min=-.75,resolution=.25),12,.25)
        # Native cell center (+.375,+.375), same legacy semantic index (5,5).
        self.assertEqual(states[5,5],100)
        self.assertEqual(int((states==100).sum()),1)
        rmin,rmax,cmin,cmax=crop
        self.assertEqual(states[rmin:rmax+1,cmin:cmax+1][5-rmin,5-cmin],100)
        self.assertEqual(states[0,0],-1)

    def test_zero_bin_retains_a_thin_obstacle_on_either_side_of_zero(self):
        meta=dict(x_min=-.5,y_min=-.5,resolution=.25)
        for col in (1,2):
            native=np.zeros((4,4),np.int8);native[1,col]=100
            states,_=project_geometry(native,meta,8,.25)
            self.assertEqual(states[4,4],100)

    def test_partial_unknown_coverage_is_not_traversable(self):
        native=np.zeros((4,4),np.int8);native[1,1]=-1
        meta=dict(x_min=-.5,y_min=-.5,resolution=.25)
        states,_=project_geometry(native,meta,8,.25)
        self.assertEqual(states[4,4],-1)
        self.assertFalse((states==0)[4,4])
        native[1,2]=100
        states,_=project_geometry(native,meta,8,.25)
        self.assertEqual(states[4,4],100)

    def test_shifted_lattice_matches_independent_area_overlap(self):
        native=np.zeros((5,5),np.int8);native[0,2]=-1;native[2,3]=100;native[4,0]=100
        meta=dict(x_min=-.57,y_min=-.57,resolution=.25)
        states,_=project_geometry(native,meta,8,.25)
        expected=np.full((8,8),-1,np.int8)
        def bounds(q):
            if q>0:return q*.25,(q+1)*.25
            if q<0:return (q-1)*.25,q*.25
            return -.25,.25
        for r in range(8):
            xl,xh=bounds(4-r)
            for c in range(8):
                yl,yh=bounds(4-c);free_area=0.;hit=False
                for sr in range(5):
                    sy=meta['y_min']+(4-sr)*.25
                    for sc in range(5):
                        sx=meta['x_min']+sc*.25
                        area=max(0,min(xh,sx+.25)-max(xl,sx))*max(0,min(yh,sy+.25)-max(yl,sy))
                        if native[sr,sc]==100 and area>1e-10:hit=True
                        if native[sr,sc]==0:free_area+=area
                if hit:expected[r,c]=100
                elif abs(free_area-(xh-xl)*(yh-yl))<1e-10:expected[r,c]=0
        np.testing.assert_array_equal(states,expected)

    def test_observed_geometry_outside_grid_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'exceeds grid_size'):
            project_geometry(np.array([[100]],np.int8),dict(x_min=3.,y_min=0.,resolution=.25),8,.25)

    def test_float32_cell_size_does_not_create_phantom_overlap(self):
        native=np.zeros((4,4),np.int8);native[0,3]=100
        states,_=project_geometry(native,dict(x_min=0.,y_min=0.,resolution=float(np.float32(.05))),40,.05)
        # Native center is (+.175,+.175), legacy index 17 in each axis.
        self.assertEqual(states[17,17],100)
        self.assertEqual(int((states==100).sum()),1)

    def test_native_ros_export_is_exact_and_unknown_remains_distinct(self):
        native=np.array([[-1,100,0],[0,0,100]],np.int8)
        meta=dict(x_min=-.5,y_min=-.25,resolution=.25)
        full,bounds=project_geometry(native,meta,8,.25)
        a,b,c,d=bounds;aligned=full[a:b+1,c:d+1]
        with tempfile.TemporaryDirectory() as name:
            out=Path(name)
            descriptor=write_geometry_outputs(out,native,meta,aligned,
                dict(rmin=a,rmax=b,cmin=c,cmax=d,grid_size=8,cell_size=.25),[1,2,0,0,0,0,1])
            ros=yaml.safe_load((out/'obstacle_map.yaml').read_text())
            self.assertEqual(ros['origin'],[-.5,-.25,0.])
            np.testing.assert_array_equal(cv2.imread(str(out/ros['image']),0),occupancy_image(native))
            np.testing.assert_array_equal(np.load(out/'obstacle_map_states.npy',allow_pickle=False),aligned)
            np.testing.assert_array_equal(cv2.imread(str(out/'obstacle_map.png'),0),occupancy_image(aligned))
            self.assertEqual(set(np.unique(occupancy_image(native))),{0,205,254})
            self.assertFalse(descriptor['unknown_is_traversable'])
            self.assertEqual(json.loads((out/'obstacle_crop.json').read_text())['row_axis'],'negative_x')

    def test_map_geometry_source_ignores_h5_projection_and_semantic_veto(self):
        from omegaconf import OmegaConf
        from vlmaps.map.map import Map
        native=np.array([[-1,100,0],[0,0,100]],np.int8)
        meta=dict(x_min=-.5,y_min=-.25,resolution=.25)
        with tempfile.TemporaryDirectory() as name:
            options=Path(name)/'options.yaml';options.write_text('grid_parameters: {}\n')
            model=Map.__new__(Map)
            model.map_config=OmegaConf.create(dict(depth_occupancy=dict(enabled=True,mode='geometry',
                options_file=str(options)),pose_validation=dict(require_snapshot=False)))
            model.data_dir=Path(name);model.gs=8;model.cs=.25
            model.occupied_ids=None  # No H5 geometry may define the obstacle map.
            model.obstacle_states_cropped=None
            with patch('vlmaps.utils.depth_occupancy.build_depth_occupancy',return_value=Path(name)/'cache.npz'), \
                 patch('vlmaps.utils.geometry_layer.load_geometry',return_value=(native,meta)), \
                 patch('vlmaps.utils.pose_snapshot.validate_map_snapshot'):
                free=model.generate_obstacle_map(h_min=100,h_max=200)
                np.testing.assert_array_equal(free,model.obstacle_states==0)
                self.assertTrue((model.obstacle_states==-1).any())
                self.assertFalse(free[model.obstacle_states==-1].any())
                # An arbitrary semantic result cannot erase occupied geometry
                # or open unknown cells when the source is geometry.
                for semantic in (np.zeros_like(model.obstacles_cropped),np.ones_like(model.obstacles_cropped)):
                    np.testing.assert_array_equal(model.apply_depth_occupancy(semantic),model.obstacle_states_cropped==0)

    def test_invalid_source_mode_is_not_silently_accepted(self):
        from omegaconf import OmegaConf
        from vlmaps.map.map import Map
        model=Map.__new__(Map)
        model.map_config=OmegaConf.create({'depth_occupancy':{'enabled':True,'mode':'typo'}})
        with self.assertRaises(ValueError):model.uses_geometry_obstacles()


if __name__=='__main__':unittest.main()
