"""Read-only scan distance, geometry, freshness and subscription lifecycle tests."""
import contextlib
import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from vlmaps.robot import tracer_lang_robot as module


def scan(ranges=(1.0, 1.0, 1.0), angle_min=-math.pi/4,
         angle_increment=math.pi/4, stamp=99.9):
    message = LaserScan()
    message.header.frame_id = 'base_link'
    message.header.stamp = Time(seconds=stamp).to_msg()
    message.angle_min = angle_min
    message.angle_increment = angle_increment
    message.angle_max = angle_min + angle_increment*(len(ranges)-1)
    message.range_min = 0.1
    message.range_max = 10.0
    message.ranges = list(ranges)
    return message


class ForwardApproachTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=100_000_000_000)
        self.robot = module.TracerLangRobot(config=None, localization_node=self.node)
        self.robot.robot_footprint_m = [
            [0.25, 0.25], [0.25, -0.25], [-0.25, -0.25], [-0.25, 0.25]]
        self.robot.drive_forward = Mock(side_effect=AssertionError('Must not move'))
        self.robot._navigate_and_wait = Mock(side_effect=AssertionError('Must not navigate'))
        self.callback = None

        def subscribe(kind, topic, callback, qos):
            self.callback = callback
            return 'test_subscription'

        self.node.create_subscription.side_effect = subscribe

    def read(self, messages, threshold=0.15, **kwargs):
        pending = iter(messages)
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once',
                             side_effect=lambda *args, **kw: self.callback(next(pending))):
            return self.robot.get_forward_approach_distance(threshold, **kwargs)

    def gap(self, message):
        return self.robot._front_gap_from_scan(message, 0.25, 0.25)

    def test_returns_front_gap_minus_threshold_without_motion(self):
        self.assertAlmostEqual(self.read([scan()]), 0.60)
        self.robot.drive_forward.assert_not_called()
        self.robot._navigate_and_wait.assert_not_called()
        self.node.create_publisher.assert_not_called()
        self.node.destroy_subscription.assert_called_once_with('test_subscription')

    def test_gap_at_or_below_threshold_returns_zero(self):
        for central_range in (0.5, 0.4):
            with self.subTest(central_range=central_range):
                self.assertEqual(self.read([scan([math.inf, central_range, math.inf])],
                                           threshold=0.25), 0.0)

    def test_custom_measured_front_offset_and_width(self):
        self.assertAlmostEqual(self.read([scan()], front_offset_m=0.3,
                                         half_width_m=0.2), 0.55)

    def test_disk_geometry_fallback(self):
        self.robot.robot_footprint_m = None
        self.robot.between_robot_radius_m = 0.3
        self.assertAlmostEqual(self.read([scan()]), 0.55)

    def test_side_obstacle_inside_body_width_is_used(self):
        angle = math.pi/8
        message = scan([math.inf, 0.6/math.cos(angle), 1.0, math.inf, math.inf],
                       angle_increment=angle)
        self.assertAlmostEqual(self.gap(message), 0.35, places=6)

    def test_side_obstacle_outside_body_width_is_ignored(self):
        self.assertAlmostEqual(self.gap(scan([0.5, 1.0, 0.5])), 0.75)

    def test_projection_uses_forward_x_not_slant_range(self):
        angle = math.pi/18
        message = scan([math.inf, math.inf, 1.0], angle_min=-angle,
                       angle_increment=angle)
        self.assertAlmostEqual(self.gap(message), math.cos(angle)-0.25, places=6)

    def test_obstacle_inside_front_offset_returns_zero(self):
        self.assertEqual(self.gap(scan([math.inf, 0.2, math.inf])), 0.0)

    def test_inf_nan_and_out_of_range_do_not_mean_clear_space(self):
        for values in ([math.inf]*3, [math.nan]*3, [0.0]*3, [11.0]*3):
            with self.subTest(values=values), self.assertRaisesRegex(RuntimeError, '沒有有效障礙物回波'):
                self.gap(scan(values))

    def test_wrong_frame_is_rejected_and_subscription_cleaned_up(self):
        message = scan()
        message.header.frame_id = 'velodyne'
        with self.assertRaisesRegex(ValueError, 'base_link'):
            self.read([message])
        self.node.destroy_subscription.assert_called_once_with('test_subscription')

    def test_scan_must_cover_forward_direction(self):
        with self.assertRaisesRegex(ValueError, '正前方'):
            self.gap(scan(angle_min=0.1))

    def test_stale_and_future_scans_are_skipped_until_fresh(self):
        self.assertAlmostEqual(self.read([scan(stamp=90), scan(stamp=101), scan()]), 0.60)

    def test_stale_scan_times_out_and_cleans_up(self):
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once',
                             side_effect=lambda *args, **kwargs: self.callback(scan(stamp=90))), \
                patch.object(module.time, 'monotonic', side_effect=[0, 0.1, 4.0]):
            with self.assertRaisesRegex(RuntimeError, '過期'):
                self.robot.get_forward_approach_distance(0.15)
        self.node.destroy_subscription.assert_called_once_with('test_subscription')

    def test_no_scan_times_out_and_cleans_up(self):
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once'), \
                patch.object(module.time, 'monotonic', side_effect=[0, 0.1, 4.0]):
            with self.assertRaisesRegex(RuntimeError, '尚未收到 scan'):
                self.robot.get_forward_approach_distance(0.15)
        self.node.destroy_subscription.assert_called_once_with('test_subscription')

    def test_invalid_threshold_and_geometry_do_not_subscribe(self):
        for kwargs in (dict(threshold_m=-1), dict(threshold_m=math.nan),
                       dict(threshold_m=0.1, half_width_m=0),
                       dict(threshold_m=0.1, front_offset_m=-0.1),
                       dict(threshold_m=0.1, timeout_s=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.robot.get_forward_approach_distance(**kwargs)
        self.node.create_subscription.assert_not_called()


if __name__ == '__main__':
    unittest.main()
