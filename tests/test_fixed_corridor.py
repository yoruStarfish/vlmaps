"""Offline checks for map distance, entry orientation and timed forward motion."""
import contextlib
import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rclpy.time import Time

from vlmaps.robot import tracer_lang_robot as module


class FixedCorridorTests(unittest.TestCase):
    def setUp(self):
        self.robot = module.TracerLangRobot.__new__(module.TracerLangRobot)
        self.robot.map = SimpleNamespace(gs=200, cs=0.1)
        self.robot.fixed_corridor_entry_map = (1.0, 2.0, -2.0, 2.0)
        self.robot.fixed_corridor_speed_mps = 0.1
        self.robot.fixed_corridor_motion_timeout_s = 120.0
        self.robot.navigator = Mock()
        self.robot.navigator.get_clock().now().to_msg.return_value = Time().to_msg()
        self.robot._set_nav_curr_pose = Mock()
        # Midpoint grid (40, 140) converts to map (4, 6) meters.
        self.robot.get_pos = Mock(side_effect=lambda name: {
            'laptop': [40, 130], 'cardboard box': [40, 150]}[name])
        self.robot._navigate_and_wait = Mock(return_value=module.TaskResult.SUCCEEDED)
        self.robot.drive_forward = Mock(return_value=module.TaskResult.SUCCEEDED)
        self.robot._rotate_to_yaw = Mock(side_effect=AssertionError('Extra rotation'))
        self.robot._drive_straight_to_between_target = Mock(
            side_effect=AssertionError('Old odometry drive'))

    def run_corridor(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.robot._move_between_via_fixed_entry('laptop', 'cardboard box')

    def test_entry_quaternion_and_three_four_five_distance(self):
        calls = Mock()
        calls.attach_mock(self.robot._navigate_and_wait, 'navigate')
        calls.attach_mock(self.robot.drive_forward, 'drive')
        self.assertEqual(self.run_corridor(), module.TaskResult.SUCCEEDED)
        self.robot.drive_forward.assert_called_once_with(5.0)
        self.assertEqual([call[0] for call in calls.mock_calls], ['navigate', 'drive'])
        goal = self.robot._navigate_and_wait.call_args.args[0]
        self.assertEqual(goal.header.frame_id, 'map')
        self.assertEqual((goal.pose.position.x, goal.pose.position.y), (1.0, 2.0))
        self.assertAlmostEqual(goal.pose.orientation.z, -math.sqrt(0.5))
        self.assertAlmostEqual(goal.pose.orientation.w, math.sqrt(0.5))
        self.robot._rotate_to_yaw.assert_not_called()
        self.robot._drive_straight_to_between_target.assert_not_called()

    def test_orientation_does_not_change_distance(self):
        for qz, qw in ((0, 1), (1, 0), (-0.3, 0.9)):
            with self.subTest(qz=qz, qw=qw):
                self.robot.fixed_corridor_entry_map = (1, 2, qz, qw)
                self.run_corridor()
                self.robot.drive_forward.assert_called_with(5.0)

    def test_grid_resolution_is_applied(self):
        self.robot.map.cs = 0.05  # B is now (2, 3), distance from A is sqrt(2).
        self.run_corridor()
        self.assertAlmostEqual(self.robot.drive_forward.call_args.args[0], math.sqrt(2))

    def test_navigation_failure_prevents_forward_motion(self):
        self.robot._navigate_and_wait.side_effect = RuntimeError('Nav2 failed')
        with self.assertRaisesRegex(RuntimeError, 'Nav2 failed'):
            self.run_corridor()
        self.robot.drive_forward.assert_not_called()

    def test_invalid_entry_prevents_navigation(self):
        for entry in ((1, 2), (1, 2, 0, 0), (1, 2, float('nan'), 1)):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.robot.fixed_corridor_entry_map = entry
                self.run_corridor()
        self.robot._navigate_and_wait.assert_not_called()

    def test_invalid_map_resolution_prevents_navigation(self):
        self.robot.map.cs = 0
        with self.assertRaises(ValueError):
            self.run_corridor()
        self.robot._navigate_and_wait.assert_not_called()

    def prepare_drive(self):
        del self.robot.drive_forward
        self.robot._odom_pose = Mock(side_effect=AssertionError('Odom read'))
        self.robot._refresh_rotation_pose = Mock(side_effect=AssertionError('TF read'))
        self.robot.navigator.isTaskComplete.return_value = True

    def test_drive_uses_distance_over_speed_then_stops(self):
        self.prepare_drive()
        clock = [0.0]
        published = []
        publisher = self.robot.navigator.create_publisher.return_value
        publisher.publish.side_effect = lambda msg: published.append((clock[0], msg))
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(module.time, 'sleep',
                             side_effect=lambda dt: clock.__setitem__(0, clock[0] + dt)):
            result = self.robot.drive_forward(0.02)
        self.assertEqual(result, module.TaskResult.SUCCEEDED)
        moving = [(stamp, msg) for stamp, msg in published if msg.linear.x > 0]
        stopped = [(stamp, msg) for stamp, msg in published if msg.linear.x == 0]
        self.assertTrue(moving)
        self.assertAlmostEqual(stopped[0][0], 0.02 / 0.1)
        self.assertEqual(len(stopped), 5)
        self.assertTrue(all(msg.linear.x == 0.1 and msg.angular.z == 0 for _, msg in moving))
        self.robot._set_nav_curr_pose.assert_not_called()
        self.robot._odom_pose.assert_not_called()
        self.robot.navigator.destroy_publisher.assert_called_once_with(publisher)

    def test_drive_interrupt_stops_and_releases_publisher(self):
        self.prepare_drive()
        sleep_calls = [0]
        def sleep(dt):
            sleep_calls[0] += 1
            if sleep_calls[0] == 1:
                raise KeyboardInterrupt
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.time, 'monotonic', return_value=0), \
                patch.object(module.time, 'sleep', side_effect=sleep):
            with self.assertRaises(KeyboardInterrupt):
                self.robot.drive_forward(0.1)
        publisher = self.robot.navigator.create_publisher.return_value
        self.assertEqual(publisher.publish.call_args.args[0].linear.x, 0)
        self.robot.navigator.destroy_publisher.assert_called_once_with(publisher)

    def test_invalid_distance_or_timeout_does_not_publish(self):
        self.prepare_drive()
        for distance in (-1, float('nan'), float('inf'), 13):
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                self.robot.drive_forward(distance)
        self.robot.navigator.create_publisher.assert_not_called()

    def test_active_navigation_prevents_drive(self):
        self.prepare_drive()
        self.robot.navigator.isTaskComplete.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'Nav2'):
            self.robot.drive_forward(0.1)
        self.robot.navigator.create_publisher.assert_not_called()


if __name__ == '__main__':
    unittest.main()
