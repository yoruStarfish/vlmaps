"""Navigation pose must come from a recent TF, not the localization timer cache."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.clock import ClockType
from rclpy.time import Time

from vlmaps.robot import tracer_lang_robot as module


def transform(stamp_s, x=0.0, y=0.0):
    msg = TransformStamped()
    msg.header.frame_id = 'map'
    msg.child_frame_id = 'base_link'
    msg.header.stamp = Time(seconds=stamp_s).to_msg()
    msg.transform.translation.x = x
    msg.transform.translation.y = y
    msg.transform.rotation.w = 1.0
    return msg


class NavigationPoseTests(unittest.TestCase):
    def setUp(self):
        self.robot = module.TracerLangRobot(config=None, localization_node=Mock())
        self.robot.map = SimpleNamespace(gs=1000, cs=0.05)
        self.node = self.robot.localization_node
        self.node.get_clock().now.return_value = Time(seconds=100, clock_type=ClockType.ROS_TIME)
        self.node.pose_publisher.get_pose.return_value = PoseStamped()  # Old (0, 0).

    def test_navigation_drains_stale_tf_and_ignores_cached_zero_pose(self):
        self.node.tf_buffer.lookup_transform.side_effect = [
            transform(20), transform(99.8, -0.65, 5.75)]
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once') as spin:
            self.robot._set_nav_curr_pose()
        self.assertEqual(spin.call_count, 2)
        self.assertAlmostEqual(self.robot.current_world_pose.pose.position.x, -0.65)
        self.assertAlmostEqual(self.robot.current_world_pose.pose.position.y, 5.75)
        self.assertEqual(self.robot.curr_pos_on_map, [385, 487])
        self.node.pose_publisher.get_pose.assert_not_called()

    def test_only_stale_tf_times_out_instead_of_accepting_zero(self):
        self.node.tf_buffer.lookup_transform.return_value = transform(20)
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once'), \
                patch.object(module.time, 'monotonic', side_effect=[0, 0.1, 0.2, 3.1]):
            with self.assertRaisesRegex(RuntimeError, 'TF age=80.00s'):
                self.robot._set_nav_curr_pose()
        self.assertIsNone(self.robot.current_world_pose)

    def test_wrong_frame_is_not_accepted(self):
        wrong = transform(99.9)
        wrong.header.frame_id = 'odom'
        self.node.tf_buffer.lookup_transform.return_value = wrong
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once'), \
                patch.object(module.time, 'monotonic', side_effect=[0, 0.1, 3.1]):
            with self.assertRaisesRegex(RuntimeError, '座標系不是 map'):
                self.robot._set_nav_curr_pose()
        self.assertIsNone(self.robot.current_world_pose)

    def test_fresh_zero_pose_is_valid(self):
        # Zero coordinates are legitimate when the robot is actually at origin.
        self.node.tf_buffer.lookup_transform.return_value = transform(99.9)
        with patch.object(module.rclpy, 'ok', return_value=True), \
                patch.object(module.rclpy, 'spin_once'):
            self.robot._set_nav_curr_pose()
        self.assertEqual(self.robot.curr_pos_on_map, [500, 500])


if __name__ == '__main__':
    unittest.main()
