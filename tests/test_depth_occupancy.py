"""General geometry veto: unknown safety, metric alignment, no added noise."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.depth_occupancy import veto_obstacles

class DepthOccupancyTests(unittest.TestCase):
    def setUp(self):
        self.cfg={'grid_size':20,'cell_size':1.,'gaussian_sigma':0}
        self.meta={'x_min':-10.,'y_min':-10.,'resolution':1.}
        self.options={'obstacle_margin_m':0.,'min_clear_patch_cells':0,
                      'opening_radius_cells':0,'min_fragment_cells':0}

    def test_unknown_and_occupied_do_not_clear(self):
        original=np.ones((1,3),bool)
        occupancy=np.full((21,21),-1,np.int8)
        # Crop qy = 0,-1,-2 -> y = 0,-1.5,-2.5 -> map rows 10,12,13.
        occupancy[10,10]=100;occupancy[12,10]=-1;occupancy[13,10]=0
        result,_=veto_obstacles(original,occupancy,self.meta,self.cfg,(10,10),self.options)
        np.testing.assert_array_equal(result,[[True,True,False]])

    def test_no_points_are_added_even_with_free_space_elsewhere(self):
        original=np.zeros((5,5),bool);original[2,2]=True
        occupancy=np.zeros((21,21),np.int8)
        result,_=veto_obstacles(original,occupancy,self.meta,self.cfg,(8,8),self.options)
        self.assertFalse(np.any(result&~original))

    def test_margin_protects_obstacles_and_unknown_boundaries(self):
        original=np.ones((1,1),bool);occupancy=np.zeros((21,21),np.int8)
        self.options['obstacle_margin_m']=1.1
        for state in (-1,100):
            occupancy[:]=0;occupancy[10,11]=state
            result,_=veto_obstacles(original,occupancy,self.meta,self.cfg,(10,10),self.options)
            self.assertTrue(result[0,0])

    def test_outside_observations_is_preserved(self):
        result,_=veto_obstacles(np.ones((1,1),bool),np.zeros((2,2),np.int8),
            self.meta,self.cfg,(0,0),self.options)
        self.assertTrue(result[0,0])

    def test_supported_small_obstacle_is_not_deleted_as_noise(self):
        self.options['min_fragment_cells']=60
        occupancy=np.zeros((21,21),np.int8);occupancy[10,10]=100
        result,_=veto_obstacles(np.ones((1,1),bool),occupancy,self.meta,self.cfg,(10,10),self.options)
        self.assertTrue(result[0,0])

    def test_supported_small_shape_is_not_grown_to_the_area_threshold(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.zeros((12,35),bool)
        original[2:10,2:10]=True;original[2:10,25:33]=True;original[6,10:25]=True
        can_clear=original.copy();can_clear[5,5]=False
        protected=np.zeros_like(original);protected[5,5]=True
        result=stabilize_deletions(original,can_clear,fragment_min_cells=20,
            fragment_policy='remove',protected=protected)
        self.assertTrue(result[5,5]);self.assertFalse(np.any(result&~original))
        self.assertEqual(int(result.sum()),1)
        self.assertFalse(result[:,12:].any())

    def test_nearby_protected_margin_is_not_occupied_support(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.zeros((12,12),bool);original[2:10,2:10]=True
        clear=original.copy();clear[5,5]=False;clear[5,7]=False
        observed=np.zeros_like(original);observed[5,5]=True
        protected=observed.copy();protected[5,7]=True
        result=stabilize_deletions(original,clear,fragment_min_cells=25,
            fragment_policy='remove',protected=protected,observed=observed)
        self.assertEqual(int(result.sum()),1)
        self.assertTrue(result[5,5]);self.assertFalse(result[5,7])

    def test_observed_thin_wall_preserves_its_shape_at_different_area_thresholds(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.ones((15,15),bool)
        wall=np.zeros_like(original);wall[3:12,7]=True
        for threshold in (10,25,60):
            for rotate in (False,True):
                shape=wall.T if rotate else wall
                result=stabilize_deletions(original,~shape,fragment_min_cells=threshold,
                    fragment_policy='remove',observed=shape)
                np.testing.assert_array_equal(result,shape)

    def test_separate_observed_objects_do_not_get_connected(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.ones((15,15),bool)
        observed=np.zeros_like(original);observed[5,5]=True;observed[5,9]=True
        result=stabilize_deletions(original,~observed,fragment_min_cells=60,
            fragment_policy='remove',observed=observed)
        np.testing.assert_array_equal(result,observed)

    def test_occupied_support_uses_the_same_grid_and_overrides_a_margin(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.ones((8,8),bool);clear=np.ones_like(original);clear[3,3]=False
        observed=np.zeros_like(original);observed[3,3]=True
        result=stabilize_deletions(original,clear,fragment_min_cells=60,
            fragment_policy='remove',protected=np.zeros_like(original),observed=observed)
        self.assertTrue(result[3,3]);self.assertEqual(int(result.sum()),1)
        with self.assertRaises(ValueError):
            stabilize_deletions(original,clear,fragment_policy='remove',observed=np.ones((1,8)))

    def test_occupied_support_wins_over_conflicting_clear_evidence(self):
        from vlmaps.utils.geometry_evidence import stabilize_deletions
        original=np.ones((8,8),bool)
        observed=np.zeros_like(original);observed[3,3]=True
        result=stabilize_deletions(original,np.ones_like(original),fragment_min_cells=60,
            fragment_policy='remove',observed=observed)
        np.testing.assert_array_equal(result,observed)

    def boundary_scene(self):
        cfg={'grid_size':40,'cell_size':.05,'gaussian_sigma':0}
        meta={'x_min':-1.,'y_min':-1.,'resolution':.05}
        occupancy=np.zeros((41,41),np.int8);occupancy[20,:]=100
        confidence=dict(probability=np.full(occupancy.shape,12,np.int8),
            hit_frames=np.zeros(occupancy.shape,np.uint32),free_frames=np.full(occupancy.shape,8,np.uint32))
        options=dict(obstacle_margin_m=.10,min_clear_patch_cells=25,opening_radius_cells=1,
            min_fragment_cells=0,boundary_refinement=dict(enabled=True,min_free_frames=8,
                max_occupancy_probability=.2,registration_tolerance_cells=1))
        return cfg,meta,occupancy,confidence,options

    def test_repeated_confident_free_space_can_trim_a_stale_edge(self):
        cfg,meta,occupancy,confidence,options=self.boundary_scene()
        result,_=veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,18),options,confidence)
        self.assertFalse(result[0,0])

    def test_weak_or_infrequent_free_evidence_keeps_the_old_margin(self):
        cfg,meta,occupancy,confidence,options=self.boundary_scene()
        for frames,probability in [(7,12),(8,20),(8,40)]:
            confidence['free_frames'][:]=frames;confidence['probability'][:]=probability
            result,_=veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,18),options,confidence)
            self.assertTrue(result[0,0])

    def test_strong_free_evidence_never_removes_registration_buffer(self):
        cfg,meta,occupancy,confidence,options=self.boundary_scene()
        confidence['free_frames'][:]=1000;confidence['probability'][:]=0
        result,_=veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,19),options,confidence)
        self.assertTrue(result[0,0])

    def test_refinement_preserves_unknown_boundaries(self):
        cfg,meta,occupancy,confidence,options=self.boundary_scene()
        occupancy[18,21]=-1
        result,_=veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,18),options,confidence)
        self.assertTrue(result[0,0])

    def test_refinement_requires_confidence_on_the_same_lattice(self):
        cfg,meta,occupancy,confidence,options=self.boundary_scene()
        with self.assertRaises(ValueError):
            veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,18),options)
        confidence['free_frames']=np.zeros((1,1),np.uint32)
        with self.assertRaises(ValueError):
            veto_obstacles(np.ones((1,1),bool),occupancy,meta,cfg,(20,18),options,confidence)

    def test_boundary_carving_does_not_punch_an_isolated_hole(self):
        from vlmaps.utils.depth_occupancy import _boundary_connected_free
        original=np.zeros((15,15),bool);original[2:13,2:13]=True
        eligible=np.zeros_like(original);eligible[7,7]=True
        self.assertFalse(_boundary_connected_free(original,eligible).any())
        eligible[2:8,7]=True
        result=_boundary_connected_free(original,eligible)
        self.assertTrue(result[7,7]);self.assertFalse((result&~eligible).any())

    def test_observed_fragment_keeps_previous_shape_without_a_fake_bridge(self):
        from vlmaps.utils.depth_occupancy import _retain_observed_shapes
        original=np.zeros((15,25),bool);original[3:12,2:23]=True
        carved=original.copy();carved[3:12,2:9]=False;carved[7,3]=True
        observed=np.zeros_like(original);observed[7,3]=True
        result=_retain_observed_shapes(original,carved,observed,20)
        np.testing.assert_array_equal(result,original)
        unobserved=_retain_observed_shapes(original,carved,np.zeros_like(original),20)
        np.testing.assert_array_equal(unobserved,carved)

if __name__=='__main__': unittest.main()
