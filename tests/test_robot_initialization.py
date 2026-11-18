"""Check getters and scene loading without ROS navigation or model loading."""
import unittest
from unittest.mock import Mock, patch

from vlmaps.robot import tracer_lang_robot as module


class InitializationTests(unittest.TestCase):
    def test_getters_work_immediately_after_construction(self):
        robot = module.TracerLangRobot(config=None)
        self.assertEqual(robot.get_vlmaps_data_dirs(), [])
        self.assertEqual(robot.get_recorded_actions(), [])
        self.assertEqual(robot.recorded_robot_pos, [])
        self.assertIsNone(robot.goal_tfs)
        self.assertIsNone(robot.all_goal_tfs)
        self.assertIsNone(robot.goal_id)

    def test_loaded_scene_directory_is_recorded_once(self):
        robot = module.TracerLangRobot(config=None)
        with patch.object(module, 'VLMapTracer', return_value=Mock()):
            robot.load_scene_map('/tmp/scene-a', None)
            robot.load_scene_map('/tmp/scene-a', None)
            robot.load_scene_map('/tmp/scene-b', None)
        self.assertEqual(robot.get_vlmaps_data_dirs(), ['/tmp/scene-a', '/tmp/scene-b'])

    def test_failed_scene_load_does_not_record_directory(self):
        robot = module.TracerLangRobot(config=None)
        scene = Mock()
        scene.load_map.side_effect = RuntimeError('Map failed to load')
        with patch.object(module, 'VLMapTracer', return_value=scene):
            with self.assertRaises(RuntimeError):
                robot.load_scene_map('/tmp/missing-scene', None)
        self.assertEqual(robot.get_vlmaps_data_dirs(), [])


if __name__ == '__main__':
    unittest.main()
