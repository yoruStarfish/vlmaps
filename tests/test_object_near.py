"""Offline relation selection and fixed-instance navigation regression tests."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from shapely.geometry import Point, Polygon

from vlmaps.map.map import Map
from vlmaps.robot.tracer_lang_robot import TracerLangRobot
from vlmaps.robot.relation_search import RelationCandidate


def square(row, col, size=6):
    return np.array([[row, col], [row + size, col],
                     [row + size, col + size], [row, col + size]])


class ObjectNearTests(unittest.TestCase):
    def setUp(self):
        self.robot = TracerLangRobot.__new__(TracerLangRobot)
        self.robot.map = Mock(cs=0.05, gs=400)
        self.objects = {
            'paper cup': [square(20, 20), square(100, 120)],
            'laptop': [square(100, 130)],
        }

        def get_pos(name):
            contours = self.objects.get(name, [])
            centers = [contour.mean(axis=0) for contour in contours]
            bboxes = [[c[:, 0].min(), c[:, 0].max(),
                       c[:, 1].min(), c[:, 1].max()] for c in contours]
            return contours, centers, bboxes

        self.robot.map.get_pos.side_effect = get_pos
        self.robot.map.filter_small_objects.side_effect = (
            Map.filter_small_objects.__get__(self.robot.map, Map))
        self.robot.map.select_nearest_obj.side_effect = (
            Map.select_nearest_obj.__get__(self.robot.map, Map))
        self.robot.map.get_nearest_pos.side_effect = AssertionError('Category reselected')
        self.robot.curr_pos_on_map = [20, 30]
        self.robot.curr_ang_deg_on_map = 0.0
        self.robot._set_nav_curr_pose = Mock()
        self.robot._move_to_object_instance = Mock(return_value='success')
        # Selection/navigation regressions use already validated hypotheses;
        # raw map extraction is exercised separately in test_relation_search.
        def relation_candidates(name, reference_name):
            result = {}
            for label in (name, reference_name):
                result[label] = [RelationCandidate(
                    i, polygon, 12, 12, (0.3, 0.3, 0.05), (0.8, 0.8),
                    0.2, 1.0, True, '')
                    for i, (polygon, _, _) in enumerate(
                        self.robot._get_object_instances(label))]
            self.robot._relation_candidates = result
            return result
        self.robot._get_relation_candidates = Mock(side_effect=relation_candidates)
        # This suite tests semantic instance selection; scan approach is covered
        # separately and must not subscribe to a real ROS sensor here.
        self.robot.get_forward_approach_distance = Mock(return_value=0.0)

    def select(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.robot.move_to_object_near('paper cup', 'laptop', **kwargs)

    def selected_polygon(self):
        return self.robot._move_to_object_instance.call_args.args[1]

    def test_selects_cup_near_laptop_instead_of_robot(self):
        self.assertEqual(self.select(), 'success')
        self.assertTrue(self.selected_polygon().equals(Polygon(square(100, 120))))

    def test_regular_move_selects_and_locks_nearest_instance(self):
        self.robot.move_to_object('paper cup')
        self.assertTrue(self.selected_polygon().equals(Polygon(square(20, 20))))

    def test_inspect_reports_selected_coordinates_without_navigation(self):
        self.robot.navigator = Mock()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            info = self.robot.inspect_object('paper cup')
        self.assertEqual(info['instance_index'], 0)
        self.assertEqual(info['instance_count'], 2)
        np.testing.assert_allclose(info['center_grid'], [23, 23])
        np.testing.assert_allclose(info['center_world'], [-8.85, 8.85])
        np.testing.assert_allclose(info['nearest_edge_world'], [-8.7, 9.0])
        self.assertAlmostEqual(info['center_to_edge_m'], 0.2)
        self.assertEqual(info['contour_world'][0], info['contour_world'][-1])
        self.assertIn('[VLMap 查詢]', output.getvalue())
        self.robot._move_to_object_instance.assert_not_called()
        self.robot.navigator.goToPose.assert_not_called()
        self.robot.navigator.getPath.assert_not_called()
        publisher = self.robot.navigator.create_publisher.return_value
        markers = publisher.publish.call_args.args[0].markers
        self.assertEqual(len(markers), 5)
        self.assertTrue(all(marker.header.frame_id == 'map' for marker in markers))
        np.testing.assert_allclose(
            [markers[2].pose.position.x, markers[2].pose.position.y],
            info['nearest_edge_world'])
        self.assertEqual(len(markers[0].points), len(info['contour_world']))

    def test_debug_markers_reuse_publisher_and_do_not_move(self):
        self.robot.navigator = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.robot.inspect_object('paper cup')
            self.robot.inspect_object('laptop')
        self.robot.navigator.create_publisher.assert_called_once()
        self.assertEqual(self.robot.navigator.create_publisher.return_value.publish.call_count, 2)
        self.robot._move_to_object_instance.assert_not_called()

    def test_no_nearby_target_does_not_navigate(self):
        with self.assertRaisesRegex(RuntimeError, '找不到'):
            self.select(near_distance_m=0.1)
        self.robot._move_to_object_instance.assert_not_called()

    def test_missing_target_or_reference(self):
        for name in ('paper cup', 'laptop'):
            with self.subTest(name=name):
                saved = self.objects.pop(name)
                with self.assertRaisesRegex(RuntimeError, '找不到'):
                    self.select()
                self.objects[name] = saved
        self.robot._move_to_object_instance.assert_not_called()

    def test_ambiguous_targets_do_not_navigate(self):
        self.objects['paper cup'].append(square(100, 140))
        with self.assertRaisesRegex(RuntimeError, '不明確'):
            self.select()
        self.robot._move_to_object_instance.assert_not_called()

    def test_multiple_references_for_same_target_are_not_ambiguous(self):
        self.objects['laptop'].append(square(100, 110))
        self.assertEqual(self.select(), 'success')

    def test_all_reference_instances_are_considered(self):
        self.objects['laptop'].insert(0, square(200, 200))
        self.select()
        self.assertTrue(self.selected_polygon().equals(Polygon(square(100, 120))))

    def test_inspect_near_does_not_request_pose_or_move(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report = self.robot.inspect_object_near('paper cup', 'laptop')
        self.assertEqual(report['status'], 'selected')
        self.robot._set_nav_curr_pose.assert_not_called()
        self.robot._move_to_object_instance.assert_not_called()

    def test_ambiguous_pair_does_not_request_pose(self):
        self.objects['paper cup'].append(square(100, 140))
        with self.assertRaisesRegex(RuntimeError, '不明確'):
            self.select()
        self.robot._set_nav_curr_pose.assert_not_called()

    def test_raw_map_pipeline_automatically_selects_reference(self):
        del self.robot._get_relation_candidates
        positions = np.array([
            [100, 120, 16], [100, 121, 16], [101, 120, 16],
            [200, 200, 16], [200, 201, 16], [201, 200, 16],
            [100, 130, 16], [100, 131, 16], [101, 130, 16]])
        scores = np.zeros((9, 3))
        scores[:3, 0] = 0.5
        scores[3:, 1] = 0.5
        self.robot.map.categories = ['paper cup', 'laptop', 'other']
        self.robot.map.grid_pos = positions
        self.robot.map.scores_mat = scores
        self.robot.map.weight = np.full(9, 3)
        self.objects['laptop'] = [square(200, 200), square(100, 130)]
        self.assertEqual(self.select(), 'success')
        self.assertEqual(self.robot.last_relation_search['ranked'][0]['reference'], 1)
        self.robot.map.get_pos.assert_called_once_with('laptop')
        self.assertTrue(self.selected_polygon().covers(Point(100, 120)))

    def test_fully_contained_cup_is_excluded_before_nearest_selection(self):
        self.objects['paper cup'].append(square(101, 131, size=4))
        self.assertEqual(self.select(), 'success')
        self.assertTrue(self.selected_polygon().equals(Polygon(square(100, 120))))

    def test_large_cup_is_not_rejected_by_size(self):
        self.objects['paper cup'] = [square(100, 110, size=12)]
        self.assertEqual(self.select(), 'success')
        self.assertGreater(self.selected_polygon().area*self.robot.map.cs**2, 0.3)

    def test_default_distance_has_no_point_eight_meter_limit(self):
        self.objects['paper cup'] = [square(100, 100)]
        self.assertEqual(self.select(), 'success')
        self.assertGreater(self.robot.last_relation_search['ranked'][0]['distance_m'], 0.8)

    def test_close_but_unequal_distances_choose_nearest(self):
        self.objects['paper cup'] = [square(100, 120), square(100, 141)]
        self.assertEqual(self.select(), 'success')
        self.assertTrue(self.selected_polygon().equals(Polygon(square(100, 120))))

    def test_all_overlapping_targets_do_not_navigate(self):
        self.objects['paper cup'] = [square(100, 130)]
        with self.assertRaisesRegex(RuntimeError, '找不到'):
            self.select()
        self.robot._set_nav_curr_pose.assert_not_called()
        self.robot._move_to_object_instance.assert_not_called()

    def test_boundary_contact_without_area_overlap_is_allowed(self):
        self.objects['paper cup'] = [square(100, 124)]
        self.assertEqual(self.select(), 'success')
        self.assertEqual(self.robot.last_relation_search['ranked'][0]['distance_m'], 0)

    def test_uses_boundary_distance_instead_of_center_distance(self):
        self.objects['laptop'] = [square(100, 130, size=80)]
        self.assertEqual(self.select(near_distance_m=0.3), 'success')

    def test_invalid_near_parameters_do_not_navigate(self):
        for kwargs in ({'near_distance_m': 0}, {'near_distance_m': float('nan')},
                       {'ambiguity_tolerance_m': -1},
                       {'ambiguity_tolerance_m': float('inf')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.select(**kwargs)
        self.robot._move_to_object_instance.assert_not_called()

    def test_same_category_is_rejected(self):
        with self.assertRaises(ValueError):
            self.robot.move_to_object_near('paper cup', 'paper cup')
        self.robot._move_to_object_instance.assert_not_called()

    def test_invalid_polygon_is_filtered(self):
        self.objects['paper cup'] = [
            np.array([[0, 0], [6, 6], [0, 6], [6, 0]])]
        with self.assertRaisesRegex(RuntimeError, '找不到'):
            self.select()

    def prepare_navigation(self, wrong_arrival=False):
        del self.robot._move_to_object_instance
        robot = self.robot
        robot.navigator = Mock()
        robot._read_global_costmap = Mock(return_value=(None, SimpleNamespace(resolution=0.05)))
        robot._costmap_goal_is_clear = Mock(return_value=True)
        robot.current_world_pose = SimpleNamespace()

        def make_goal(pos, face_pos=None):
            x, y = robot._grid_to_world(pos)
            return SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y)))

        robot._make_goal = Mock(side_effect=make_goal)
        robot.navigator.getPath.side_effect = (
            lambda start, goal, **kwargs: SimpleNamespace(poses=[goal]))

        def navigate(goal):
            robot.current_world_pose = make_goal([20, 35]) if wrong_arrival else goal
            return 'success'

        robot._navigate_and_wait = Mock(side_effect=navigate)

    def test_navigation_and_arrival_keep_selected_polygon(self):
        self.prepare_navigation()
        self.assertEqual(self.select(), 'success')
        goal = self.robot._navigate_and_wait.call_args.args[0]
        p = goal.pose.position
        grid = [200 - p.y / 0.05, 200 + p.x / 0.05]
        distance = Polygon(square(100, 120)).distance(Point(*grid)) * 0.05
        self.assertAlmostEqual(distance, 0.45, delta=0.10)
        self.robot.map.get_nearest_pos.assert_not_called()

    def test_arrival_at_other_cup_is_rejected(self):
        self.prepare_navigation(wrong_arrival=True)
        with self.assertRaisesRegex(RuntimeError, '抵達後定位距離'):
            self.select()

    def test_blocked_candidates_do_not_send_goal(self):
        self.prepare_navigation()
        self.robot._costmap_goal_is_clear.return_value = False
        with self.assertRaisesRegex(RuntimeError, '安全停靠點'):
            self.select()
        self.robot._navigate_and_wait.assert_not_called()

    def test_unreachable_candidates_do_not_send_goal(self):
        self.prepare_navigation()
        self.robot.navigator.getPath.return_value = None
        self.robot.navigator.getPath.side_effect = None
        with self.assertRaisesRegex(RuntimeError, '無可接受路徑'):
            self.select()
        self.robot._navigate_and_wait.assert_not_called()

    def test_search_reaches_other_side_of_selected_object(self):
        self.prepare_navigation()
        # Only the far edge is accessible, beyond the old search circle.
        self.robot._costmap_goal_is_clear.side_effect = (
            lambda pos, *args: pos[0] >= 115)
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.robot._move_to_object_instance(
                'paper cup', Polygon(square(100, 120)))
        self.assertEqual(result, 'success')
        goal = self.robot._navigate_and_wait.call_args.args[0]
        self.assertGreaterEqual(200-goal.pose.position.y/0.05, 115)

    def prepare_wall_navigation(self):
        self.prepare_navigation()
        del self.robot._costmap_goal_is_clear
        self.robot.robot_footprint_m = [
            [0.25, 0.25], [0.25, -0.25], [-0.25, -0.25], [-0.25, 0.25]]
        self.robot.curr_pos_on_map = [200, 200]
        self.costs = np.zeros((400, 400), dtype=np.uint8)
        self.costs[:, 218:] = 254  # Wall starts at world x=0.90m.
        meta = SimpleNamespace(resolution=0.05, origin=SimpleNamespace(
            position=SimpleNamespace(x=-10.0, y=-10.0)))
        self.robot._read_global_costmap.return_value = self.costs, meta
        self.wall_object = Polygon([[180, 218], [220, 218],
                                    [220, 224], [180, 224]])

    def dock_at_wall(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.robot._move_to_object_instance(
                'laptop', self.wall_object, safe_distance_m=0.3, **kwargs)

    def test_configured_footprint_fits_where_default_disk_does_not(self):
        self.prepare_wall_navigation()
        self.assertEqual(self.dock_at_wall(), 'success')

    def test_explicit_radius_keeps_disk_collision_check(self):
        self.prepare_wall_navigation()
        with self.assertRaisesRegex(RuntimeError, '安全停靠點'):
            self.dock_at_wall(robot_radius_m=0.4)
        self.robot._navigate_and_wait.assert_not_called()

    def test_footprint_rejects_unknown_and_high_center_cost(self):
        for cost in (255, 201):
            with self.subTest(cost=cost):
                self.setUp()
                self.prepare_wall_navigation()
                self.costs[:] = cost
                with self.assertRaisesRegex(RuntimeError, '安全停靠點'):
                    self.dock_at_wall()
                self.robot._navigate_and_wait.assert_not_called()

    def test_footprint_is_rechecked_before_navigation(self):
        self.prepare_wall_navigation()
        costs, meta = self.robot._read_global_costmap.return_value
        blocked = np.full_like(costs, 254)
        reads = [0]

        def read_costmap():
            reads[0] += 1
            return (costs if reads[0] == 1 else blocked), meta

        self.robot._read_global_costmap.side_effect = read_costmap
        with self.assertRaisesRegex(RuntimeError, '無可接受路徑'):
            self.dock_at_wall()
        self.robot._navigate_and_wait.assert_not_called()

    def test_outward_search_keeps_original_reachable_goal(self):
        self.prepare_wall_navigation()
        self.assertEqual(self.dock_at_wall(), 'success')
        original_goal = self.robot._navigate_and_wait.call_args.args[0]
        original_checks = self.robot.navigator.getPath.call_count
        self.setUp()
        self.prepare_wall_navigation()
        self.assertEqual(self.dock_at_wall(max_search_distance_m=1.2), 'success')
        self.assertEqual(self.robot._navigate_and_wait.call_args.args[0], original_goal)
        self.assertEqual(self.robot.navigator.getPath.call_count, original_checks)

    def test_outward_search_finds_point_outside_table(self):
        self.prepare_wall_navigation()
        # The semantic object is 0.50m inside the table's obstacle boundary.
        self.costs[:, 208:] = 254
        self.assertEqual(self.dock_at_wall(max_search_distance_m=1.2), 'success')
        self.robot._navigate_and_wait.assert_called_once()
        p = self.robot._navigate_and_wait.call_args.args[0].pose.position
        self.assertLess(p.x, 0.4 - 0.25 - 0.05)
        distance = self.wall_object.distance(Point(200-p.y/0.05, 200+p.x/0.05))*0.05
        self.assertGreater(distance, 0.4)

    def test_outward_search_retries_when_original_paths_unavailable(self):
        self.prepare_wall_navigation()
        original_get_path = self.robot.navigator.getPath.side_effect

        def get_path(start, goal, **kwargs):
            p = goal.pose.position
            distance = self.wall_object.distance(Point(200-p.y/0.05, 200+p.x/0.05))*0.05
            return original_get_path(start, goal, **kwargs) if distance > 0.5 else None

        self.robot.navigator.getPath.side_effect = get_path
        self.assertEqual(self.dock_at_wall(max_search_distance_m=1.2), 'success')
        self.robot._navigate_and_wait.assert_called_once()

    def test_outward_search_stops_at_limit_without_navigation(self):
        self.prepare_wall_navigation()
        self.costs[:] = 201
        with self.assertRaisesRegex(RuntimeError, '1.20±0.10m'):
            self.dock_at_wall(max_search_distance_m=1.2)
        self.robot.navigator.getPath.assert_not_called()
        self.robot._navigate_and_wait.assert_not_called()

    def test_outward_search_does_not_retry_navigation_failure(self):
        self.prepare_wall_navigation()
        self.robot._navigate_and_wait.side_effect = RuntimeError('navigation failed')
        with self.assertRaisesRegex(RuntimeError, 'navigation failed'):
            self.dock_at_wall(max_search_distance_m=1.2)
        self.robot._navigate_and_wait.assert_called_once()


if __name__ == '__main__':
    unittest.main()
