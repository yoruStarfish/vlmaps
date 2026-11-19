"""Side navigation selects collision-checked poses and a position-only BT."""
import contextlib
import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import PoseStamped
import tf_transformations
from vlmaps.robot.tracer_lang_robot import TracerLangRobot


class SidePositionTests(unittest.TestCase):
    def setUp(self):
        self.robot = TracerLangRobot(config=None, navigator=Mock())
        r = self.robot
        r.map = Mock(gs=1000, cs=0.05)
        r.curr_pos_on_map = [500, 500]
        r.curr_ang_deg_on_map = 90.0
        r.current_world_pose = PoseStamped()
        r.map.get_pos.return_value = ([], [[380, 520]], [[374, 386, 514, 526]])
        r.map.filter_small_objects.return_value = [0]
        r.map.select_nearest_obj.return_value = 0
        r.robot_footprint_m = [[.25,.25],[.25,-.25],[-.25,-.25],[-.25,.25]]
        r._set_nav_curr_pose = Mock()
        r._side_navigation_behavior_tree = Mock(return_value='/test/navigate_to_side.xml')
        self.costs = np.zeros((240, 240), dtype=np.uint8)
        self.meta = SimpleNamespace(
            resolution=.05, origin=SimpleNamespace(position=SimpleNamespace(x=-4., y=-2.)))
        r._read_global_costmap = Mock(return_value=(self.costs, self.meta))
        r._footprint_goal_is_clear = Mock(return_value=True)
        r._navigate_and_wait = Mock(return_value='success')
        r.drive_forward = Mock(side_effect=AssertionError('Unexpected direct drive'))

        def make_goal(pos):
            goal = PoseStamped()
            goal.pose.position.x, goal.pose.position.y = r._grid_to_world(pos)
            goal.pose.orientation.w = 1.0
            return goal

        r._make_goal = Mock(side_effect=make_goal)
        r.navigator.getPath.side_effect = lambda start, goal, **kw: SimpleNamespace(
            header=SimpleNamespace(frame_id='map'), poses=[goal])

    def run_side(self, side, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.robot._move_to_object_side('bottle', side, **kwargs)

    def test_left_and_right_use_position_tree_and_do_not_force_zero_yaw(self):
        for side in ['left', 'right']:
            with self.subTest(side=side):
                self.setUp()
                self.assertEqual(self.run_side(side), 'success')
                args = self.robot._navigate_and_wait.call_args
                self.assertEqual(args.kwargs['behavior_tree'], '/test/navigate_to_side.xml')
                goal = args.args[0]
                q = goal.pose.orientation
                yaw = tf_transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
                self.assertAlmostEqual(yaw, math.pi/2)
                if side == 'right':
                    self.assertGreater(goal.pose.position.x, 1.0)
                else:
                    self.assertLess(goal.pose.position.x, 1.0)
                self.robot.drive_forward.assert_not_called()

    def test_other_planning_heading_can_be_used_if_current_one_is_blocked(self):
        self.robot._footprint_goal_is_clear.side_effect = (
            lambda pos, yaw, *args: abs(yaw) < 1e-6)
        self.assertEqual(self.run_side('right'), 'success')
        q = self.robot._navigate_and_wait.call_args.args[0].pose.orientation
        self.assertAlmostEqual(tf_transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2], 0)
        self.assertEqual(self.robot._navigate_and_wait.call_args.kwargs['behavior_tree'],
                         '/test/navigate_to_side.xml')

    def test_all_collision_candidates_are_rejected_without_navigation(self):
        self.robot._footprint_goal_is_clear.return_value = False
        with self.assertRaisesRegex(RuntimeError, '沒有可容納完整車身'):
            self.run_side('right')
        self.robot.navigator.getPath.assert_not_called()
        self.robot._navigate_and_wait.assert_not_called()

    def test_path_search_is_bounded_and_failure_does_not_move(self):
        self.robot.navigator.getPath.side_effect = None
        self.robot.navigator.getPath.return_value = None
        with self.assertRaisesRegex(RuntimeError, '無可接受路徑'):
            self.run_side('right', max_path_checks=3)
        self.assertEqual(self.robot.navigator.getPath.call_count, 3)
        self.robot._navigate_and_wait.assert_not_called()

    def test_costmap_change_before_action_skips_goal(self):
        # Mark refreshed costmaps explicitly to reject all post-planning checks.
        count = [0]
        def clear(pos, yaw, costs, meta, *args):
            return not getattr(meta, 'refreshed', False)
        original = (self.costs, self.meta)
        refreshed = SimpleNamespace(**self.meta.__dict__, refreshed=True)
        def read():
            count[0] += 1
            return original if count[0] == 1 else (self.costs, refreshed)
        self.robot._read_global_costmap.side_effect = read
        self.robot._footprint_goal_is_clear.side_effect = clear
        with self.assertRaisesRegex(RuntimeError, '無可接受路徑'):
            self.run_side('left', max_path_checks=3)
        self.robot._navigate_and_wait.assert_not_called()

    def test_non_square_footprint_is_checked_at_actual_planning_heading(self):
        self.robot.robot_footprint_m = [[.4,.15],[.4,-.15],[-.4,-.15],[-.4,.15]]
        self.assertEqual(self.run_side('right'), 'success')
        calls = self.robot._footprint_goal_is_clear.call_args_list
        self.assertTrue(any(abs(call.args[1]-math.pi/2)<1e-6 for call in calls))
        q = self.robot._navigate_and_wait.call_args.args[0].pose.orientation
        goal_yaw = tf_transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
        self.assertAlmostEqual(calls[-1].args[1],goal_yaw)



if __name__ == '__main__':
    unittest.main()
