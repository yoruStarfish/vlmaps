import math
import os
import pickle
import numpy as np
import h5py
from omegaconf import DictConfig, OmegaConf
from geometry_msgs.msg import PoseStamped, Twist

import rclpy
from vlmaps.map.map import Map

from typing import List, Tuple, Dict, Any

from datetime import datetime
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PoseStamped, PoseArray
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.duration import Duration
from tf2_geometry_msgs import do_transform_pose
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.logging import get_logger
from rclpy.time import Time
import time
from cv_bridge import CvBridge
import tf_transformations
import os
import cv2
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from vlmaps.map.vlmap_tracer import VLMapTracer
from vlmaps.map.object_layer import ObjectLayer


class TracerLangRobot:
    """
    This class provides all primitives API that the robot can call during navigation
    """

    def __init__(self, config: DictConfig, navigator=None, localization_node=None, wait_fn=None,
                 robot_radius_m=0.25, robot_clearance_m=0.05, robot_footprint_m=None):
        self.config = config
        self.curr_pos_on_map = None
        self.curr_ang_deg_on_map = None
        
        # 接收從主程式傳入的 ROS 2 實例與等待函式
        self.navigator = navigator
        self.localization_node = localization_node
        self.wait_fn = wait_fn
        self.current_world_pose = None
        self.vlmaps_data_save_dirs = []
        self.empty_recorded_actions()
        # Match these to the real robot and BOTH Nav2 costmaps.
        self.between_robot_radius_m = robot_radius_m
        self.between_clearance_m = robot_clearance_m
        self.robot_footprint_m = robot_footprint_m

        # Fixed-corridor experiment for move_in_between('laptop',
        # 'cardboard box'). Set A to measured map-frame (x, y, qz, qw).
        # Position is in meters; qx=qy=0. Replace the default +X heading
        # (qz=0, qw=1) with the measured entry heading before use.
        # None keeps the existing Nav2-only move_in_between behavior enabled.
        self.fixed_corridor_entry_map = (-0.242, 5.171, 0.0, 1.0)
        self.fixed_corridor_speed_mps = 0.1
        self.fixed_corridor_motion_timeout_s = 120.0
        self.fixed_corridor_goal_tolerance_m = 0.15

    def get_vlmaps_data_dirs(self):
        return self.vlmaps_data_save_dirs

    def load_scene_map(self, data_dir: str, map_config: DictConfig, map_scale: float = 1.0):
        # self.map = Map(map_config, data_dir)
        self.map = VLMapTracer(map_config, data_dir)
        self.map.load_map(data_dir)
        self.map.generate_obstacle_map()
        self.map._init_clip() # 記得初始化 CLIP 模型
        categories = [
            "chair",
            "table",
            "wall",
            "cardboard box",
            "sandwich",
            "laptop",
            "paper cup",
            "kettle",
            "bottle",
            "floor",
            "microwave",
            "fire extinguisher",
            "bucket",
            "rice cooker",
            "bowl",
            "plant",
            "telephone",
            "other"
        ]
        # Coordinates are only usable when the layer matches this map's poses.
        self.map.object_layer = None
        try:
            self.map.object_layer = ObjectLayer.load(data_dir, self.map.gs, self.map.cs)
        except (ValueError, KeyError, OSError) as exc:
            print(f"[物件層] 未啟用：{exc}", flush=True)
        if self.map.object_layer is not None:
            # LSeg stays the fallback, so it must know the layer's class names too.
            extra = [c for c in self.map.object_layer.classes if c not in categories]
            categories[-1:-1] = extra
            found = {n: len(v) for n, v in self.map.object_layer.instances.items()}
            print(f"[物件層] 已啟用：{found}", flush=True)
        self.map.init_categories(categories)
        # 地圖比實際大時，以起點為中心縮小：所有格點↔公尺換算都經過 cs。
        # 須在物件層載入之後（它用原本的 cs 檢查格網），且 Nav2 要載入同倍率的 nav_map_scaled.yaml。
        if not (math.isfinite(map_scale) and map_scale > 0):
            raise ValueError(f"map_scale 必須是正數：{map_scale}")
        if map_scale != 1.0:
            self.map.cs /= map_scale
            print(f"[地圖縮放] 縮小 {map_scale}：cell_size={self.map.cs:.5f} m", flush=True)
        if data_dir not in self.vlmaps_data_save_dirs:
            self.vlmaps_data_save_dirs.append(data_dir)

    def empty_recorded_actions(self):
        self.recorded_actions_list = []
        self.recorded_robot_pos = []
        self.goal_tfs = None
        self.all_goal_tfs = None
        self.goal_id = None

    def get_recorded_actions(self):
        return self.recorded_actions_list

    def load_code(self, code_dir: str, task_i: int):
        code_path = os.path.join(code_dir, f"{task_i:06}.txt")
        with open(code_path, "r") as f:
            code = f.readlines()
        code = "".join(code)
        return code


    def _set_nav_curr_pose(self):
        """Refresh navigation pose from TF rather than the timer's cached pose.

        A single spin_once can process a TF subscription without firing the
        localization timer, leaving pose_publisher at its pre-navigation pose.
        Require a recent composed map -> base_link transform instead.
        """
        self._refresh_map_pose(max_tf_age_s=0.5, wait_timeout_s=3.0)

    def execute_actions(self, actions_list: List[Any]):
        return NotImplementedError

    def _execute_action(self, action: str):
        return NotImplementedError

    def get_sound_pos(self, name: str):
        return NotImplementedError
        # tfs = self.sound_map.get_pos(name)

    def _grid_to_world(self, pos):
        row, col = pos
        return ((col - self.map.gs / 2.0) * self.map.cs,
                -(row - self.map.gs / 2.0) * self.map.cs)

    def _make_goal(self, pos, face_pos=None):
        import math
        x, y = self._grid_to_world(pos)
        yaw = 0.0
        if face_pos is not None:
            fx, fy = self._grid_to_world(face_pos)
            yaw = math.atan2(fy - y, fx - x)
        q = tf_transformations.quaternion_from_euler(0, 0, yaw)
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.navigator.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = float(x), float(y)
        (goal.pose.orientation.x, goal.pose.orientation.y,
         goal.pose.orientation.z, goal.pose.orientation.w) = q
        return goal

    def _make_world_goal(self, x, y, yaw):
        """Create a map-frame Nav2 goal from metric coordinates."""
        import math
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError("導航目標必須是有限的 map 座標與角度。")
        q = tf_transformations.quaternion_from_euler(0, 0, yaw)
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.navigator.get_clock().now().to_msg()
        goal.pose.position.x = float(x)
        goal.pose.position.y = float(y)
        (goal.pose.orientation.x, goal.pose.orientation.y,
         goal.pose.orientation.z, goal.pose.orientation.w) = q
        return goal

    def _navigate_and_wait(self, goal, timeout_s=120.0, behavior_tree=""):
        """Raise on failure so a sequential instruction stops at this step.

        wait_fn must return TaskResult.SUCCEEDED, or leave a completed Nav2
        task for getResult(). Early cancellation is treated as failure.
        """
        import rclpy
        accepted = (self.navigator.goToPose(goal, behavior_tree=behavior_tree)
                    if behavior_tree else self.navigator.goToPose(goal))
        if accepted is False:
            raise RuntimeError("Nav2 拒絕導航目標；中止指令。")
        if self.wait_fn is not None:
            result = self.wait_fn(self.navigator)
            if result is None and self.navigator.isTaskComplete():
                result = self.navigator.getResult()
        else:
            deadline = time.monotonic() + timeout_s
            while rclpy.ok() and not self.navigator.isTaskComplete():
                if time.monotonic() >= deadline:
                    self.navigator.cancelTask()
                    raise RuntimeError("導航逾時；中止後續動作。")
                time.sleep(0.05)
            result = self.navigator.getResult() if rclpy.ok() else None
        if result != TaskResult.SUCCEEDED:
            self.navigator.cancelTask()
            raise RuntimeError(f"導航未成功（{result}）；中止後續動作。")
        return result

    def move_to(self, pos: Tuple[float, float], face_pos=None):
        if (pos is None or len(pos) != 2
                or any(value is None for value in pos)
                or not np.all(np.isfinite(np.asarray(pos, dtype=float)))):
            raise RuntimeError("找不到目標座標；中止指令。")
        goal = self._make_goal(pos, face_pos)
        print(f"導航至 ({goal.pose.position.x:.2f}, "
              f"{goal.pose.position.y:.2f}) m", flush=True)
        return self._navigate_and_wait(goal)

    def _refresh_rotation_pose(self, max_tf_age_s=2.0, wait_timeout_s=3.0):
        """Refresh the shared map pose for rotation callers."""
        return self._refresh_map_pose(max_tf_age_s, wait_timeout_s)

    def _refresh_map_pose(self, max_tf_age_s=2.0, wait_timeout_s=3.0):
        """Wait briefly for a fresh composed TF, then update the cached pose.

        The TF buffer may still contain samples from before navigation,
        especially with an external wait_fn that does not spin localization.
        Drain callbacks for a bounded interval and validate TF timestamps
        instead of trusting the localization timer's cached PoseStamped.
        """
        import math
        import rclpy
        from tf2_ros import TransformException
        if self.localization_node is None:
            raise RuntimeError("未綁定 localization_node，無法更新定位。")
        if (not all(math.isfinite(v) for v in
                    (max_tf_age_s, wait_timeout_s))
                or max_tf_age_s <= 0 or wait_timeout_s <= 0):
            raise ValueError("TF 新鮮度與等待時間必須是正有限值。")

        deadline = time.monotonic()+wait_timeout_s
        last_problem = "尚未收到 map -> base_link TF"
        trans = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self.localization_node, timeout_sec=0.05)
            try:
                candidate = self.localization_node.tf_buffer.lookup_transform(
                    'map', 'base_link', Time())
            except TransformException as exc:
                last_problem = str(exc)
                continue
            if candidate.header.frame_id != 'map' or candidate.child_frame_id != 'base_link':
                last_problem = "TF 座標系不是 map -> base_link"
                continue
            age = (self.localization_node.get_clock().now() -
                   Time.from_msg(candidate.header.stamp)).nanoseconds / 1e9
            if math.isfinite(age) and -0.1 <= age <= max_tf_age_s:
                trans = candidate
                break
            last_problem = f"TF age={age:.2f}s"
        if trans is None:
            raise RuntimeError(
                f"等待新鮮 map -> base_link TF 逾時（{last_problem}）")
        t, q = trans.transform.translation, trans.transform.rotation
        values = [t.x, t.y, q.x, q.y, q.z, q.w]
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError("定位含無效座標。")
        if sum(v*v for v in values[2:]) < 1e-12:
            raise RuntimeError("定位四元數無效。")
        _, _, yaw = tf_transformations.euler_from_quaternion(values[2:])
        pose = PoseStamped()
        pose.header = trans.header
        pose.pose.position.x, pose.pose.position.y = t.x, t.y
        pose.pose.orientation = q
        self.current_world_pose = pose
        self.curr_pos_on_map = [int(round(self.map.gs/2-t.y/self.map.cs)),
                                int(round(self.map.gs/2+t.x/self.map.cs))]
        self.curr_ang_deg_on_map = math.degrees(yaw)
        return yaw

    def _rotate_to_yaw(self, target_yaw, timeout_s=60.0, max_wz=0.8,
                       yaw_tolerance_deg=3.0):
        """Closed-loop cmd_vel rotation, upstream of collision_monitor.

        Uses the same topic as path.py:rotate_to_yaw. Nav2 navigation must
        already be complete; no navigation or Spin action is sent here.
        """
        import math
        import rclpy
        from geometry_msgs.msg import Twist
        if (not all(math.isfinite(v) for v in
                    (target_yaw, timeout_s, max_wz, yaw_tolerance_deg))
                or min(timeout_s, max_wz, yaw_tolerance_deg) <= 0):
            raise ValueError("旋轉參數無效。")
        if self.navigator is None or not self.navigator.isTaskComplete():
            raise RuntimeError("請先結束目前導航，再執行 cmd_vel 旋轉。")
        publisher = self.navigator.create_publisher(Twist, '/cmd_vel_filtered', 10)
        tolerance = math.radians(yaw_tolerance_deg)
        deadline = time.monotonic() + timeout_s
        settled = 0
        next_log = 0.0
        try:
            # Allow discovery and the upstream smoother/filter to finish
            # publishing their final stop before taking control of this topic.
            ready_at = time.monotonic() + 1.0
            while rclpy.ok() and time.monotonic() < ready_at:
                publisher.publish(Twist())
                rclpy.spin_once(self.navigator, timeout_sec=0.01)
                time.sleep(0.04)
            while rclpy.ok():
                cycle_start = time.monotonic()
                if cycle_start >= deadline:
                    raise RuntimeError("cmd_vel 旋轉逾時；中止後續動作。")
                # Any TF failure exits through finally and immediately stops.
                yaw = self._refresh_rotation_pose()
                error = math.atan2(math.sin(target_yaw-yaw), math.cos(target_yaw-yaw))
                command = Twist()
                if abs(error) <= tolerance:
                    settled += 1
                else:
                    settled = 0
                    command.angular.z = max(-max_wz, min(max_wz, error))
                publisher.publish(command)
                if settled >= 3:
                    return TaskResult.SUCCEEDED
                if cycle_start >= next_log:
                    print(f"cmd_vel 旋轉: 目前={math.degrees(yaw):.1f}°，"
                          f"誤差={math.degrees(error):.1f}°，"
                          f"wz={command.angular.z:.3f}", flush=True)
                    next_log = cycle_start + 0.5
                time.sleep(max(0.0, 0.05-(time.monotonic()-cycle_start)))
            raise RuntimeError("ROS 已停止；旋轉中止。")
        finally:
            # Stop on success, timeout, TF exception and keyboard interruption.
            try:
                if rclpy.ok():
                    for _ in range(3):
                        publisher.publish(Twist())
                        time.sleep(0.02)
            finally:
                self.navigator.destroy_publisher(publisher)

    def _odom_pose(self, max_age_s=0.5, wait_timeout_s=0.5):
        """Drain TF callbacks briefly and return a fresh odom-frame pose."""
        import math
        import rclpy
        from tf2_ros import TransformException
        if self.localization_node is None:
            raise RuntimeError("未綁定 localization_node，無法讀取 odom。")
        if (not all(math.isfinite(value) for value in
                    (max_age_s, wait_timeout_s))
                or max_age_s <= 0 or wait_timeout_s <= 0):
            raise ValueError("odom TF 新鮮度與等待時間必須是正有限值。")

        # execute_code() blocks the application's normal spin loop. A single
        # spin_once may service the 1 Hz diagnostic timer while newer TF
        # callbacks remain queued, which caused failures exactly at 0.30 s
        # and then 0.50 s. Drain callbacks for a bounded time instead of
        # accepting progressively older transforms.
        deadline = time.monotonic()+wait_timeout_s
        last_problem = "尚未收到 odom -> base_link TF"
        trans = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self.localization_node, timeout_sec=0.02)
            try:
                candidate = self.localization_node.tf_buffer.lookup_transform(
                    'odom', 'base_link', Time())
            except TransformException as exc:
                last_problem = str(exc)
                continue
            age = (self.localization_node.get_clock().now() -
                   Time.from_msg(candidate.header.stamp)).nanoseconds / 1e9
            if math.isfinite(age) and -0.1 <= age <= max_age_s:
                trans = candidate
                break
            last_problem = f"TF age={age:.3f}s"
        if trans is None:
            raise RuntimeError(
                f"等待新鮮 odom -> base_link TF 逾時（{last_problem}）")
        t, q = trans.transform.translation, trans.transform.rotation
        values = (t.x, t.y, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError("odom TF 含無效數值。")
        _, _, yaw = tf_transformations.euler_from_quaternion(values[2:])
        return t.x, t.y, yaw

    def _rotate_by_odom_delta(self, yaw_delta, publisher, timeout_s=5.0,
                              angular_speed=0.6,
                              yaw_tolerance_deg=3.0):
        """Apply one bounded heading correction using fresh odom feedback.

        The desired delta is calculated once from a fresh map pose by the
        caller.  Odom is then used for the short closed-loop rotation so a
        temporary map->odom update gap cannot interrupt the correction.
        Commands are sent to /cmd_vel_filtered by the caller's publisher, so
        angular_speed must already account for the drivetrain's dead zone.
        """
        import math
        import rclpy
        from geometry_msgs.msg import Twist

        values = (yaw_delta, timeout_s, angular_speed, yaw_tolerance_deg)
        if (not all(math.isfinite(value) for value in values)
                or timeout_s <= 0 or angular_speed <= 0
                or yaw_tolerance_deg <= 0):
            raise ValueError("走道旋轉參數必須是正有限值。")
        if publisher is None:
            raise ValueError("走道旋轉缺少速度 publisher。")

        # This platform's odom TF was observed around 0.30 s old at A.  Keep
        # the check bounded, but do not reject normal samples on that boundary.
        _, _, start_yaw = self._odom_pose(max_age_s=0.5)
        target_yaw = math.atan2(
            math.sin(start_yaw+yaw_delta),
            math.cos(start_yaw+yaw_delta))
        tolerance = math.radians(yaw_tolerance_deg)
        deadline = time.monotonic()+timeout_s
        settled = 0
        next_log = 0.0
        try:
            while rclpy.ok():
                cycle_start = time.monotonic()
                if cycle_start >= deadline:
                    raise RuntimeError("走道對準旋轉逾時；已停止。")
                _, _, current_yaw = self._odom_pose(max_age_s=0.5)
                error = math.atan2(
                    math.sin(target_yaw-current_yaw),
                    math.cos(target_yaw-current_yaw))
                command = Twist()
                if abs(error) <= tolerance:
                    settled += 1
                else:
                    settled = 0
                    command.angular.z = math.copysign(angular_speed, error)
                publisher.publish(command)
                if cycle_start >= next_log:
                    print(f"走道對準: 誤差={math.degrees(error):.1f}°，"
                          f"wz={command.angular.z:.2f}rad/s", flush=True)
                    next_log = cycle_start+0.5
                if settled >= 3:
                    print("走道對準: odom 連續三次落在 ±"
                          f"{yaw_tolerance_deg:.1f}°。", flush=True)
                    return TaskResult.SUCCEEDED
                time.sleep(max(0.0, 0.05-(time.monotonic()-cycle_start)))
            raise RuntimeError("ROS 已停止；走道對準中止。")
        finally:
            # Stop on success, stale odom, timeout and interruption.
            if rclpy.ok():
                for _ in range(3):
                    publisher.publish(Twist())
                    time.sleep(0.02)


    def _drive_straight_to_between_target(self, target_x, target_y):
        """Drive straight toward B after Nav2 reaches A.

        Assumptions:
        - Nav2 navigation has finished.
        - The robot has already been aligned toward B.
        - No heading adjustment is performed here.
        - Map pose is used once to determine travel distance.
        - Odom is used to monitor forward movement.
        """
        import time
        import math
        import rclpy
        from geometry_msgs.msg import Twist

        # 1. Confirm Nav2 is no longer navigating
        if self.navigator is None or not self.navigator.isTaskComplete():
            raise RuntimeError("Nav2 尚未完成，禁止開始走道直行。")

        speed = self.fixed_corridor_speed_mps
        tolerance = self.fixed_corridor_goal_tolerance_m

        if not all(math.isfinite(v) for v in (
            target_x, target_y, speed, tolerance
        )):
            raise ValueError("走道直行參數無效。")

        if speed <= 0 or tolerance <= 0:
            raise ValueError("速度與到點容差必須大於零。")

        publisher = self.navigator.create_publisher(
            Twist, '/cmd_vel_filtered', 10
        )

        try:
            # 2. Stop briefly before starting
            print("固定走道模式：準備直行至 B。", flush=True)

            ready_at = time.monotonic() + 1.0

            while rclpy.ok() and time.monotonic() < ready_at:
                publisher.publish(Twist())
                rclpy.spin_once(
                    self.localization_node,
                    timeout_sec=0.01
                )
                time.sleep(0.04)

            # 3. Get current map position once
            self._refresh_rotation_pose(max_tf_age_s=0.3)

            position = self.current_world_pose.pose.position

            dx = target_x - position.x
            dy = target_y - position.y

            remaining = math.hypot(dx, dy)

            target_travel = max(0.0, remaining - tolerance)

            print(
                f"走道直行：距離 B = {remaining:.2f} m，"
                f"預計前進 = {target_travel:.2f} m",
                flush=True
            )

            if target_travel == 0:
                return TaskResult.SUCCEEDED

            # 4. Record odometry before movement
            start_x, start_y, start_yaw = self._odom_pose()

            start_time = time.monotonic()

            timeout = max(
                5.0,
                2.0 * target_travel / speed + 3.0
            )

            best_progress = 0.0
            last_progress = start_time
            next_log = 0.0

            # 5. Move forward using cmd_vel
            while rclpy.ok():
                now = time.monotonic()

                if now - start_time >= timeout:
                    raise RuntimeError("走道直行逾時，已停止。")

                x, y, odom_yaw = self._odom_pose()

                dx_odom = x - start_x
                dy_odom = y - start_y

                # Forward displacement along initial heading
                travel = (
                    dx_odom * math.cos(start_yaw)
                    + dy_odom * math.sin(start_yaw)
                )

                # Monitor heading deviation
                heading_change = math.atan2(
                    math.sin(odom_yaw - start_yaw),
                    math.cos(odom_yaw - start_yaw)
                )

                if abs(heading_change) > math.radians(15.0):
                    raise RuntimeError(
                        "走道直行偏轉超過 15°，已停止。"
                    )

                # Target distance reached
                if travel >= target_travel:
                    print("走道直行完成。", flush=True)
                    return TaskResult.SUCCEEDED

                # Detect stalled movement
                if travel >= best_progress + 0.01:
                    best_progress = travel
                    last_progress = now

                elif now - last_progress >= 3.0:
                    raise RuntimeError(
                        "走道直行 3 秒沒有進展，已停止。"
                    )

                # Publish forward velocity
                command = Twist()
                command.linear.x = speed
                publisher.publish(command)

                if now >= next_log:
                    print(
                        f"走道直行：{travel:.2f}/{target_travel:.2f} m，"
                        f"vx={speed:.2f} m/s",
                        flush=True
                    )
                    next_log = now + 0.5

                time.sleep(0.05)

            raise RuntimeError("ROS 已停止，直行中止。")

        finally:
            # Always stop the robot
            try:
                if rclpy.ok():
                    for _ in range(5):
                        publisher.publish(Twist())
                        time.sleep(0.02)
            finally:
                self.navigator.destroy_publisher(publisher)


    @staticmethod
    def _front_gap_from_scan(scan, front_offset_m, half_width_m):
        """Return the nearest observed obstacle's forward gap from the front.

        /scan must already be in base_link (+X forward, +Y left). Project
        ranges onto X and inspect the strip covering the configured body width.
        Unknown/no-return rays do not establish free space.
        """
        if scan.header.frame_id != "base_link":
            raise ValueError("scan 必須在 base_link 座標系；請使用已轉換的 /scan。")
        values = (scan.angle_min, scan.angle_increment, scan.range_min,
                  scan.range_max, front_offset_m, half_width_m)
        if (not all(math.isfinite(value) for value in values)
                or scan.angle_increment <= 0 or scan.range_min < 0
                or scan.range_max <= scan.range_min
                or front_offset_m < 0 or half_width_m <= 0):
            raise ValueError("scan 角度、量測範圍或車身尺寸無效。")
        ranges = np.asarray(scan.ranges, dtype=float)
        if ranges.ndim != 1 or not len(ranges):
            raise ValueError("scan 沒有量測資料。")
        angles = scan.angle_min + np.arange(len(ranges))*scan.angle_increment
        if not angles[0] <= 0 <= angles[-1]:
            raise ValueError("scan 視野沒有涵蓋車頭正前方。")
        valid = (np.isfinite(ranges) & (ranges > 0)
                 & (ranges >= scan.range_min) & (ranges <= scan.range_max))
        # Filter before multiplication so inf * 0 cannot produce NaN warnings.
        xs = ranges[valid]*np.cos(angles[valid])
        ys = ranges[valid]*np.sin(angles[valid])
        in_front = (xs > 1e-9) & (np.abs(ys) <= half_width_m + 1e-9)
        if not np.any(in_front):
            raise RuntimeError(
                "車身前方通道沒有有效障礙物回波；不可把 inf/缺測當成可前進距離。")
        return max(0.0, float(np.min(xs[in_front])) - front_offset_m)

    def get_forward_approach_distance(self, threshold_m: float, # 希望車頭與障礙物最後保留 15 公分
                                      front_offset_m=None, # base_link 原點到車頭最前緣為 25 公分
                                      half_width_m=None, # 檢查車身中心線左右各 25 公分的範圍
                                      scan_topic="/scan", timeout_s=3.0,
                                      max_scan_age_s=0.5):
        """Read one fresh scan and return max(front_gap - threshold_m, 0).

        All distances are meters. front_gap is longitudinal distance from the
        front of the robot to the nearest observed point in its forward strip.
        threshold_m is the desired remaining FRONT gap, not a base-center gap.
        Geometry defaults to robot_footprint_m extents, or the configured disk
        radius if no footprint exists. Override these with measured dimensions
        when needed. This is a measurement only: no motion is commanded and
        drive_forward() is not called. No valid measurement raises an error.

        Range/height filtering upstream can hide obstacles. A returned distance
        describes observed points; it does not certify a collision-free path.
        """
        from sensor_msgs.msg import LaserScan
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        if (not all(math.isfinite(value) for value in
                    (threshold_m, timeout_s, max_scan_age_s))
                or threshold_m < 0 or timeout_s <= 0 or max_scan_age_s <= 0
                or not isinstance(scan_topic, str) or not scan_topic.strip()):
            raise ValueError("保留間距、等待時間、scan 新鮮度或 topic 無效。")
        if front_offset_m is None or half_width_m is None:
            footprint = getattr(self, "robot_footprint_m", None)
            if footprint is not None:
                footprint = np.asarray(footprint, dtype=float)
                if (footprint.ndim != 2 or footprint.shape[1] != 2
                        or len(footprint) < 3 or not np.all(np.isfinite(footprint))):
                    raise ValueError("robot_footprint_m 格式無效。")
                default_front = float(np.max(footprint[:, 0]))
                default_half_width = float(np.max(np.abs(footprint[:, 1])))
            else:
                default_front = default_half_width = self.between_robot_radius_m
            front_offset_m = default_front if front_offset_m is None else front_offset_m
            half_width_m = default_half_width if half_width_m is None else half_width_m
        if (not all(math.isfinite(value) for value in (front_offset_m, half_width_m))
                or front_offset_m < 0 or half_width_m <= 0):
            raise ValueError("車頭偏移須非負，車身半寬須為正有限值。")
        node = getattr(self, "localization_node", None)
        if node is None:
            node = getattr(self, "navigator", None)
        if node is None:
            raise RuntimeError("未綁定 ROS node，無法訂閱 scan。")
        latest = [None]

        def receive_scan(message):
            latest[0] = message

        subscription = node.create_subscription(
            LaserScan, scan_topic, receive_scan,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        deadline = time.monotonic() + timeout_s
        last_problem = "尚未收到 scan"
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                scan = latest[0]
                if scan is None:
                    continue
                stamp = scan.header.stamp.sec + scan.header.stamp.nanosec / 1e9
                age = node.get_clock().now().nanoseconds / 1e9 - stamp
                if stamp <= 0 or not math.isfinite(age) or not -0.1 <= age <= max_scan_age_s:
                    last_problem = f"scan 時間戳無效或過期，age={age:.3f}s"
                    continue
                gap = self._front_gap_from_scan(scan, front_offset_m, half_width_m)
                distance = max(0.0, gap - threshold_m)
                print(
                    f"[前方距離] 車頭至回波 x={gap:.3f}m，保留間距 y={threshold_m:.3f}m，"
                    f"回傳 max(x-y, 0)={distance:.3f}m，"
                    f"車頭偏移={front_offset_m:.3f}m，半寬={half_width_m:.3f}m，"
                    f"scan age={age:.3f}s", flush=True)
                return distance
            raise RuntimeError(f"等待有效 scan 逾時或 ROS 已停止（{last_problem}）")
        finally:
            node.destroy_subscription(subscription)

    # 暫停使用：以下保留里程計回授 /cmd_vel_nav 版本，整段註解供之後比對。
    def drive_forward(self, distance_m):
        """Drive through Nav2's velocity chain, stopping on measured odom travel."""
        if not math.isfinite(distance_m) or distance_m < 0:
            raise ValueError('前進距離必須為非負有限值')
        speed = self.fixed_corridor_speed_mps
        timeout = self.fixed_corridor_motion_timeout_s
        if (not all(math.isfinite(value) for value in (speed, timeout))
                or speed <= 0 or timeout <= 0):
            raise ValueError('直行速度與逾時必須為正有限值')
        duration = distance_m / speed
        if not math.isfinite(duration) or duration > timeout:
            raise ValueError('所需直行時間超過 fixed_corridor_motion_timeout_s')
        if self.navigator is None or not self.navigator.isTaskComplete():
            raise RuntimeError('Nav2 尚未完成，禁止開始里程計直行。')
        if distance_m == 0:
            return TaskResult.SUCCEEDED
    
        node = self.navigator
        latest = [None]
        odom_problem = ['尚未收到 odom']
    
        def receive_odom(message):
            latest[0] = (time.monotonic(), message)
    
        def odom_pose():
            if latest[0] is None:
                odom_problem[0] = '尚未收到 odom'
                return None
            received, message = latest[0]
            stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
            age = node.get_clock().now().nanoseconds / 1e9 - stamp
            if message.header.frame_id != 'odom':
                odom_problem[0] = f'odom frame={message.header.frame_id!r}'
                return None
            if stamp <= 0 or not -0.1 <= age <= 0.5:
                odom_problem[0] = f'odom 時間戳 age={age:.3f}s'
                return None
            if time.monotonic() - received > 0.5:
                odom_problem[0] = '超過 0.5 秒沒有 odom 回呼'
                return None
            p, q = message.pose.pose.position, message.pose.pose.orientation
            vx, wz = message.twist.twist.linear.x, message.twist.twist.angular.z
            values = (p.x, p.y, q.x, q.y, q.z, q.w, vx, wz)
            if not all(math.isfinite(v) for v in values):
                odom_problem[0] = 'odom 含非有限數值'
                return None
            quaternion = np.asarray([q.x, q.y, q.z, q.w])
            norm = np.linalg.norm(quaternion)
            if norm < 1e-6:
                odom_problem[0] = 'odom 朝向四元數無效'
                return None
            yaw = tf_transformations.euler_from_quaternion(quaternion / norm)[2]
            odom_problem[0] = 'odom 有效'
            return p.x, p.y, yaw, vx, wz
    
        # A busy navigator's single spin_once can leave 50Hz odom queued behind
        # action feedback. Use a dedicated executor and retain only the latest
        # sample instead of consuming an old ten-message queue at 20Hz.
        odom_node = Node('forward_odom_feedback', context=node.context,
                         use_global_arguments=False, enable_rosout=False)
        odom_executor = SingleThreadedExecutor(context=node.context)
        publisher = None
        try:
            odom_executor.add_node(odom_node)
            odom_node.create_subscription(
                Odometry, '/odom', receive_odom,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            # Only this source drives cmd_vel_nav after the completed Nav2 task.
            # Downstream smoother/filter keep receiving commands, so their
            # timeout zeros cannot race a direct cmd_vel_filtered publisher.
            publisher = node.create_publisher(Twist, '/cmd_vel_nav', 10)
            ready_deadline = time.monotonic() + 3.0
            start_pose = None
            while rclpy.ok() and time.monotonic() < ready_deadline:
                if not node.isTaskComplete():
                    raise RuntimeError('Nav2 已重新啟動導航，中止直行交接。')
                publisher.publish(Twist())
                odom_executor.spin_once(timeout_sec=0.01)
                pose = odom_pose()
                if (publisher.get_subscription_count() > 0 and pose is not None
                        and abs(pose[3]) <= 0.01 and abs(pose[4]) <= 0.05):
                    start_pose = pose
                    break
                time.sleep(0.04)
            if start_pose is None:
                raise RuntimeError('直行交接失敗：速度鏈未連接、odom 無效或底盤尚未停止。'
                                   f'（{odom_problem[0]}）')
    
            start_x, start_y, start_yaw = start_pose[:3]
            start = last_progress = time.monotonic()
            best_progress = 0.0
            odom_wait_start = None
            motion_timeout = min(timeout, max(5.0, 2.0 * duration + 3.0))
            node.get_logger().info(
                f'里程計直行：目標 {distance_m:.3f} m，速度上限 {speed:.3f} m/s，'
                '經 /cmd_vel_nav，抵達容差 0.010 m')
            while rclpy.ok():
                if not node.isTaskComplete():
                    raise RuntimeError('Nav2 已重新啟動導航，中止里程計直行。')
                odom_executor.spin_once(timeout_sec=0.01)
                pose = odom_pose()
                if pose is None:
                    publisher.publish(Twist())
                    now = time.monotonic()
                    if odom_wait_start is None:
                        odom_wait_start = now
                        node.get_logger().warning(
                            f'直行暫停，等待有效 odom：{odom_problem[0]}')
                    if now - odom_wait_start >= 2.0:
                        raise RuntimeError('直行等待有效 odom 超過 2 秒，已停止。'
                                           f'（{odom_problem[0]}）')
                    time.sleep(0.04)
                    continue
                if odom_wait_start is not None:
                    node.get_logger().info('odom 已恢復，繼續里程計直行。')
                    odom_wait_start = None
                    last_progress = time.monotonic()
                x, y, yaw = pose[:3]
                travel = ((x - start_x) * math.cos(start_yaw)
                          + (y - start_y) * math.sin(start_yaw))
                heading_error = math.atan2(math.sin(yaw - start_yaw),
                                           math.cos(yaw - start_yaw))
                if abs(heading_error) > math.radians(15.0):
                    raise RuntimeError('直行偏轉超過 15°，已停止。')
                remaining = distance_m - travel
                if remaining <= 0.01:
                    node.get_logger().info(f'里程計直行結束：前進 {travel:.3f} m')
                    return TaskResult.SUCCEEDED
                now = time.monotonic()
                if now - start >= motion_timeout:
                    raise RuntimeError('里程計直行超時，已停止。')
                if travel >= best_progress + 0.01:
                    best_progress, last_progress = travel, now
                elif now - last_progress >= 3.0:
                    raise RuntimeError('里程計直行 3 秒沒有進展，已停止。')
                twist = Twist()
                twist.linear.x = min(speed, max(0.03, remaining))
                publisher.publish(twist)
                time.sleep(0.04)
            raise RuntimeError('ROS 已關閉，直行中止')
        finally:
            try:
                if publisher is not None and rclpy.ok():
                    for _ in range(5):
                        publisher.publish(Twist())
                        time.sleep(0.02)
            finally:
                try:
                    if publisher is not None:
                        node.destroy_publisher(publisher)
                finally:
                    try:
                        odom_executor.shutdown()
                    finally:
                        odom_node.destroy_node()

    # 目前使用：恢復先前 /cmd_vel_filtered 的定時直行版本。
    # def drive_forward(self, distance_m):
    #     """Drive for distance/speed seconds without TF or odometry feedback."""
    #     if not math.isfinite(distance_m) or distance_m < 0:
    #         raise ValueError('前進距離必須為非負有限值')
    #     speed = self.fixed_corridor_speed_mps
    #     timeout = self.fixed_corridor_motion_timeout_s
    #     if (not all(math.isfinite(value) for value in (speed, timeout))
    #             or speed <= 0 or timeout <= 0):
    #         raise ValueError('直行速度與逾時必須為正有限值')
    #     duration = distance_m / speed
    #     if not math.isfinite(duration) or duration > timeout:
    #         raise ValueError('所需直行時間超過 fixed_corridor_motion_timeout_s')
    #     if self.navigator is None or not self.navigator.isTaskComplete():
    #         raise RuntimeError('Nav2 尚未完成，禁止開始定時直行。')
    #     self.navigator.get_logger().info(
    #         f'定時直行：距離 {distance_m:.3f} m / 速度 {speed:.3f} m/s'
    #         f' = {duration:.2f} 秒（不使用 TF，距離為估計值）')
    #     publisher = self.navigator.create_publisher(Twist, '/cmd_vel_filtered', 10)
    #     twist = Twist()
    #     twist.linear.x = speed
    #     start = time.monotonic()
    #     try:
    #         while rclpy.ok():
    #             elapsed = time.monotonic() - start
    #             if elapsed >= duration:
    #                 self.navigator.get_logger().info('定時直行結束')
    #                 return TaskResult.SUCCEEDED
    #             if elapsed >= timeout:
    #                 raise RuntimeError('定時直行超時')
    #             publisher.publish(twist)
    #             time.sleep(min(0.05, duration - elapsed, timeout - elapsed))
    #         raise RuntimeError('ROS 已關閉，直行中止')
    #     finally:
    #         try:
    #             if rclpy.ok():
    #                 for _ in range(5):
    #                     publisher.publish(Twist())
    #                     time.sleep(0.02)
    #         finally:
    #             self.navigator.destroy_publisher(publisher)

    def _move_between_via_fixed_entry(self, name_a, name_b):
        """Reach A with its configured quaternion, then drive the A-B distance.

        A is map-frame (x, y, qz, qw); B is the semantic midpoint converted
        from VLMap row/col to map meters. Only position enters the distance.
        No extra rotation, lateral check, or arrival-distance subtraction is
        performed. Timed forward motion follows the heading reached at A.
        """
        entry = np.asarray(self.fixed_corridor_entry_map, dtype=float).reshape(-1)
        if len(entry) != 4 or not np.all(np.isfinite(entry)):
            raise ValueError('fixed_corridor_entry_map 必須是 map 座標 (x, y, qz, qw)。')
        entry_x, entry_y, qz, qw = (float(value) for value in entry)
        quaternion_norm = math.hypot(qz, qw)
        if not math.isfinite(quaternion_norm) or quaternion_norm < 1e-6:
            raise ValueError('入口朝向 qz、qw 必須構成有效四元數。')
        qz, qw = qz / quaternion_norm, qw / quaternion_norm
        if not math.isfinite(self.map.cs) or self.map.cs <= 0:
            raise ValueError('地圖解析度必須為正有限值（m/cell）。')

        self._set_nav_curr_pose()
        object_a = np.asarray(self.get_pos(name_a), dtype=float).reshape(2)
        object_b = np.asarray(self.get_pos(name_b), dtype=float).reshape(2)
        if not np.all(np.isfinite([object_a, object_b])):
            raise RuntimeError('between 物件座標無效；中止指令。')
        midpoint = (object_a + object_b) / 2.0
        target_x, target_y = self._grid_to_world(midpoint)
        # Both endpoints are now map-frame meters. Quaternion components
        # never enter this 2-D Euclidean distance calculation.
        forward_m = math.hypot(target_x - entry_x, target_y - entry_y)
        if not math.isfinite(forward_m):
            raise RuntimeError('A 與 between 點 B 的距離無效；中止指令。')

        entry_goal = self._make_world_goal(entry_x, entry_y, 0.0)
        entry_goal.pose.orientation.x = 0.0
        entry_goal.pose.orientation.y = 0.0
        entry_goal.pose.orientation.z = qz
        entry_goal.pose.orientation.w = qw
        print(
            f'固定走道模式: A map=({entry_x:.3f}, {entry_y:.3f})m，'
            f'qz={qz:.6f}, qw={qw:.6f}；'
            f'B grid=({midpoint[0]:.3f}, {midpoint[1]:.3f})，'
            f'cell_size={self.map.cs:.6f}m/cell，'
            f'B map=({target_x:.3f}, {target_y:.3f})m，'
            f'forward_m={forward_m:.3f}m', flush=True)

        self._navigate_and_wait(entry_goal)
        return self.drive_forward(forward_m)


    def turn(self, angle_deg: float):
        """Turn by the shortest equivalent relative angle using cmd_vel."""
        import math
        if not math.isfinite(angle_deg):
            raise ValueError("旋轉角度必須是有限數值。")
        yaw = self._refresh_rotation_pose()
        return self._rotate_to_yaw(yaw + math.radians(angle_deg))

    def get_agent_pose_on_map(self) -> Tuple[float, float, float]:
        """
        Return row, col, angle_degree on the full map
        """
        return (
            self.curr_pos_on_map[0],
            self.curr_pos_on_map[1],
            self.curr_ang_deg_on_map,
        )

    def get_pos(self, name: str):
        """
        Return nearest object position on the map
        """
        contours, centers, bbox_list = self.map.get_pos(name)
        if not centers:
            raise RuntimeError(f"找不到物件 {name}；中止指令。")
        ids = self.map.filter_small_objects(bbox_list)
        if ids:
            centers = [centers[x] for x in ids]
            bbox_list = [bbox_list[x] for x in ids]

        nearest_id = self.map.select_nearest_obj(centers, bbox_list, self.curr_pos_on_map)
        center = centers[nearest_id]
        return center

    def get_contour(self, name: str) -> List[List[float]]:
        """
        Return nearest object contour points on the map
        """
        contours, centers, bbox_list = self.map.get_pos(name)
        if not centers:
            print(f"no objects {name} detected")
            assert False
        ids = self.map.filter_small_objects(bbox_list)
        if ids:
            centers = [centers[x] for x in ids]
            bbox_list = [bbox_list[x] for x in ids]
            contours = [contours[x] for x in ids]

        nearest_id = self.map.select_nearest_obj(centers, bbox_list, self.curr_pos_on_map)
        contour = contours[nearest_id]
        return contour

    def with_object_on_left(self, name: str):
        self.face(name)
        self.turn(-90)

    def with_object_on_right(self, name: str):
        self.face(name)
        self.turn(90)

    def _side_navigation_behavior_tree(self):
        """Resolve the installed tree selecting the side-only Nav2 profile."""
        from ament_index_python.packages import get_package_share_directory

        path = os.path.join(get_package_share_directory('path_planner_server'),
                            'config', 'navigate_to_side.xml')
        if not os.path.isfile(path):
            raise RuntimeError(
                "找不到左右停靠行為樹；請重新編譯 path_planner_server、source 工作區，"
                "並重新啟動 navigation.launch.py。")
        return path

    def _move_to_object_side(self, name: str, side: str,
                             clearance_m=None, search_distance_m=0.60,
                             longitudinal_search_m=0.30,
                             max_path_checks=12):
        """Navigate to a collision-checked point on one side of an object.

        Left and right are defined from the robot's position while looking at
        the selected object. Arrival checks XY only, using a dedicated Nav2
        controller without final-angle preference. Heading samples are planning
        hints with oriented footprint checks, not required arrival headings.
        """
        import math

        side = side.strip().casefold()
        if side not in ("left", "right"):
            raise ValueError("side 必須是 left 或 right。")
        clearance = (self.between_clearance_m if clearance_m is None
                     else clearance_m)
        values = (clearance, search_distance_m, longitudinal_search_m)
        if (not all(math.isfinite(value) for value in values)
                or clearance < 0 or search_distance_m < 0
                or longitudinal_search_m < 0
                or not isinstance(max_path_checks, int)
                or max_path_checks <= 0):
            raise ValueError("左右停靠搜尋參數無效。")

        side_behavior_tree = self._side_navigation_behavior_tree()
        self._set_nav_curr_pose()
        curr = np.asarray(self.curr_pos_on_map, dtype=float).reshape(2)
        contours, centers, bbox_list = self.map.get_pos(name)
        if not centers:
            raise RuntimeError(f"找不到物件 {name}；中止指令。")

        ids = self.map.filter_small_objects(bbox_list)
        if ids:
            centers = [centers[index] for index in ids]
            bbox_list = [bbox_list[index] for index in ids]

        # curr_ang_deg_on_map is a ROS yaw: +X is zero and CCW is positive.
        # Compute the object bearing in that same frame instead of using the
        # legacy VLMaps angle convention.
        current_yaw = math.radians(self.curr_ang_deg_on_map)
        front = []
        for index, center in enumerate(centers):
            row, col = np.asarray(center, dtype=float).reshape(2)
            bearing = math.atan2(curr[0]-row, col-curr[1])
            error = math.atan2(math.sin(bearing-current_yaw),
                               math.cos(bearing-current_yaw))
            if abs(error) <= math.radians(45.0):
                front.append(index)
        if not front:
            raise RuntimeError(
                f"偵測到 {len(centers)} 個 {name}，但目前車頭前方 ±45° "
                "沒有可選物件；中止指令。")

        front_centers = [centers[index] for index in front]
        front_bboxes = [bbox_list[index] for index in front]
        nearest = self.map.select_nearest_obj(
            front_centers, front_bboxes, self.curr_pos_on_map)
        center = np.asarray(front_centers[nearest], dtype=float).reshape(2)
        bbox = np.asarray(front_bboxes[nearest], dtype=float).reshape(4)
        if (not np.all(np.isfinite(center)) or not np.all(np.isfinite(bbox))
                or bbox[1] <= bbox[0] or bbox[3] <= bbox[2]):
            raise RuntimeError(f"{name} 的中心或 bounding box 無效。")

        view = center-curr
        view_norm = float(np.linalg.norm(view))
        if view_norm < 1e-6:
            raise RuntimeError(f"機器人與 {name} 中心重疊，無法定義左右。")
        view /= view_norm
        # Grid coordinates are [row down, column right].
        right = np.array([view[1], -view[0]])
        side_vector = right if side == "right" else -right

        # Intersect a ray from the semantic center with its axis-aligned bbox.
        # This is more meaningful than the old half-diagonal for non-square
        # objects and gives the first boundary point on the requested side.
        edge_distances = []
        for coordinate, direction, low, high in (
                (center[0], side_vector[0], bbox[0], bbox[1]),
                (center[1], side_vector[1], bbox[2], bbox[3])):
            if direction > 1e-9:
                edge_distances.append((high-coordinate)/direction)
            elif direction < -1e-9:
                edge_distances.append((low-coordinate)/direction)
        edge_distances = [distance for distance in edge_distances
                          if math.isfinite(distance) and distance >= 0]
        if not edge_distances:
            raise RuntimeError(f"無法計算 {name} 的 {side} 側邊界。")
        object_extent_px = min(edge_distances)

        footprint = self.robot_footprint_m
        if footprint is not None:
            footprint = np.asarray(footprint, dtype=float)
            if (footprint.ndim != 2 or footprint.shape[1] != 2
                    or len(footprint) < 3
                    or not np.all(np.isfinite(footprint))):
                raise ValueError("robot_footprint_m 格式無效。")

        costs, meta = self._read_global_costmap()
        radial_steps = max(1, int(math.ceil(search_distance_m/meta.resolution)))
        longitudinal_steps = max(1, int(math.ceil(
            longitudinal_search_m/meta.resolution)))
        radial_offsets = np.linspace(0.0, search_distance_m, radial_steps+1)
        longitudinal_offsets = np.linspace(
            -longitudinal_search_m, longitudinal_search_m,
            2*longitudinal_steps+1)
        # Smac still needs a valid pose for planning. Try internal orientation
        # hints instead of forcing every side goal to face map +X. Nav2's side
        # goal checker accepts the final position regardless of final heading.
        heading_hints = [math.atan2(math.sin(current_yaw+offset),
                                   math.cos(current_yaw+offset))
                         for offset in np.linspace(0, 2*math.pi, 8, endpoint=False)]
        side_world = np.array([side_vector[1], -side_vector[0]])
        candidates = []
        seen = set()
        rejected_collision = 0
        rejected_map = 0
        for goal_yaw in heading_hints:
            if footprint is not None:
                c, sn = math.cos(goal_yaw), math.sin(goal_yaw)
                rotated = footprint @ np.array([[c, sn], [-sn, c]])
                robot_extent_m = max(0.0, -float(np.min(rotated @ side_world)))
            else:
                robot_extent_m = self.between_robot_radius_m
            base_distance_px = (object_extent_px
                                + (robot_extent_m+clearance)/self.map.cs)
            heading_change = abs(math.atan2(math.sin(goal_yaw-current_yaw),
                                            math.cos(goal_yaw-current_yaw)))
            for radial_m in radial_offsets:
                for longitudinal_m in longitudinal_offsets:
                    point = (center
                             + side_vector*(base_distance_px+radial_m/self.map.cs)
                             + view*(longitudinal_m/self.map.cs))
                    pos = tuple(int(value) for value in np.rint(point))
                    key = (pos, round(goal_yaw, 8))
                    if key in seen:
                        continue
                    seen.add(key)
                    if not all(0 <= value < self.map.gs for value in pos):
                        rejected_map += 1
                        continue
                    if footprint is not None:
                        clear = self._footprint_goal_is_clear(
                            pos, goal_yaw, costs, meta, footprint, clearance)
                    else:
                        clear = self._costmap_goal_is_clear(
                            pos, costs, meta, self.between_robot_radius_m,
                            clearance, 252)
                    if not clear:
                        rejected_collision += 1
                        continue
                    score = radial_m + 0.5*abs(longitudinal_m) + 0.02*heading_change
                    candidates.append((score, pos, goal_yaw, radial_m, longitudinal_m))

        side_label = "右側" if side == "right" else "左側"
        print(
            f"[{side_label}停靠搜尋] 物件中心={tuple(center)}，"
            f"ROS yaw={math.degrees(current_yaw):.1f}°，"
            f"候選位姿={len(seen)}，碰撞拒絕={rejected_collision}，"
            f"圖外拒絕={rejected_map}，合法={len(candidates)}",
            flush=True,
        )
        if not candidates:
            raise RuntimeError(
                f"{name} 的{side_label}沒有可容納完整車身的停靠點；"
                "未送出導航目標。")

        candidates.sort(key=lambda item: item[0])
        start = self.current_world_pose
        planned = 0
        for _, pos, goal_yaw, radial_m, longitudinal_m in candidates:
            if planned >= max_path_checks:
                break
            planned += 1
            goal = self._make_goal(pos)
            q = tf_transformations.quaternion_from_euler(0, 0, goal_yaw)
            (goal.pose.orientation.x, goal.pose.orientation.y,
             goal.pose.orientation.z, goal.pose.orientation.w) = q
            path = self.navigator.getPath(
                start, goal, planner_id="GridBased", use_start=True)
            if path is None or not path.poses:
                print(f"[{side_label}候選 {planned}] {pos}：無路徑", flush=True)
                continue
            end = path.poses[-1].pose.position
            endpoint_error = math.hypot(end.x-goal.pose.position.x,
                                        end.y-goal.pose.position.y)
            if endpoint_error > meta.resolution+1e-6:
                print(f"[{side_label}候選 {planned}] {pos}：規劃終點偏差 "
                      f"{endpoint_error:.2f}m", flush=True)
                continue

            latest_costs, latest_meta = self._read_global_costmap()
            if footprint is not None:
                still_clear = self._footprint_goal_is_clear(
                    pos, goal_yaw, latest_costs, latest_meta,
                    footprint, clearance)
            else:
                still_clear = self._costmap_goal_is_clear(
                    pos, latest_costs, latest_meta,
                    self.between_robot_radius_m, clearance, 252)
            if not still_clear:
                print(f"[{side_label}候選 {planned}] {pos}：成本圖已更新，跳過",
                      flush=True)
                continue

            wx, wy = self._grid_to_world(pos)
            print(
                f"[{side_label}採用] grid={pos}，map=({wx:.3f}, {wy:.3f})m，"
                f"向外增加={radial_m:.2f}m，縱向偏移={longitudinal_m:.2f}m，"
                f"規劃參考 yaw={math.degrees(goal_yaw):.1f}°，抵達只檢查位置",
                flush=True,
            )
            return self._navigate_and_wait(goal, behavior_tree=side_behavior_tree)

        raise RuntimeError(
            f"{name} 的{side_label}前 {planned} 個安全候選點皆無可接受路徑；"
            "未送出導航目標。")

    def move_to_left(self, name: str):
        return self._move_to_object_side(name, "left")

    def move_to_right(self, name: str):
        return self._move_to_object_side(name, "right")

    def _footprint_goal_is_clear(self, pos, yaw, costs, meta, footprint_m,
                                 clearance_m):
        """Check an oriented convex polygon against lethal/unknown cells.

        Vertices are robot-frame meters relative to base_link. Check cell
        intersections including boundary cells and extra clearance.
        """
        import math
        footprint = np.asarray(footprint_m, dtype=float)
        if (footprint.ndim != 2 or footprint.shape[1] != 2 or len(footprint) < 3
                or not np.all(np.isfinite(footprint))):
            raise ValueError("footprint 必須是至少三個有效 [x,y] 頂點。")
        edges = np.roll(footprint, -1, axis=0)-footprint
        cross = edges[:,0]*np.roll(edges[:,1],-1)-edges[:,1]*np.roll(edges[:,0],-1)
        area = abs(np.sum(footprint[:,0]*np.roll(footprint[:,1],-1)
                          -footprint[:,1]*np.roll(footprint[:,0],-1)))/2
        if area < 1e-6 or (np.any(cross > 1e-9) and np.any(cross < -1e-9)):
            raise ValueError("footprint 必須是沿輪廓排序、面積大於零的凸多邊形。")
        x, y = self._grid_to_world(pos)
        c, sn = math.cos(yaw), math.sin(yaw)
        world = footprint @ np.array([[c, sn], [-sn, c]]) + [x, y]
        grid = (world - [meta.origin.position.x, meta.origin.position.y]) / meta.resolution
        height, width = costs.shape
        margin_cells = clearance_m/meta.resolution
        low = grid.min(axis=0)-margin_cells
        high = grid.max(axis=0)+margin_cells
        if np.any(low < 0) or high[0] >= width or high[1] >= height:
            return False
        lo = np.maximum(0, np.floor(low).astype(int)-1)
        hi = np.minimum([width-1,height-1], np.floor(high).astype(int)+1)
        yy, xx = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
        centers = np.column_stack([(xx+0.5).ravel(), (yy+0.5).ravel()])
        # Separating-axis intersection of convex footprint and every cell.
        # Expand each cell by the requested margin in x and y, conservatively
        # covering cell boundaries without requiring OpenCV rasterization.
        grid_edges = np.roll(grid,-1,axis=0)-grid
        axes = np.vstack([[1.,0.],[0.,1.],
                          np.column_stack([-grid_edges[:,1],grid_edges[:,0]])])
        overlaps = np.ones(len(centers), dtype=bool)
        for axis in axes:
            if np.linalg.norm(axis) < 1e-9:
                continue
            projection = grid @ axis
            centers_projection = centers @ axis
            half_extent = (0.5+margin_cells)*np.sum(np.abs(axis))
            overlaps &= ((centers_projection+half_extent >= projection.min()-1e-9)
                         & (centers_projection-half_extent <= projection.max()+1e-9))
        window = costs[lo[1]:hi[1]+1,lo[0]:hi[0]+1].ravel()
        ix = int(math.floor((x-meta.origin.position.x)/meta.resolution))
        iy = int(math.floor((y-meta.origin.position.y)/meta.resolution))
        if not (0 <= ix < width and 0 <= iy < height) or costs[iy, ix] >= 253:
            return False
        return not np.any(window[overlaps] >= 254)

    def move_in_between(self, name_a: str, name_b: str,
                        robot_radius_m=None, clearance_m=None,
                        footprint_m=None, search_band_m=0.60,
                        max_path_checks=24):
        """Find a reachable stopping pose between the selected objects.

        Sample goals near the object-center line and let Nav2 handle collision
        checking. Approximate planner endpoints are accepted. Size/clearance
        arguments are retained for API compatibility, without custom checks.
        """
        import math

        pair = {name_a.strip().casefold(), name_b.strip().casefold()}
        # if (pair == {'laptop', 'cardboard box'} and
        #         getattr(self, 'fixed_corridor_entry_map', None) is not None):
        #     return self._move_between_via_fixed_entry(name_a, name_b)
        radius = self.between_robot_radius_m if robot_radius_m is None else robot_radius_m
        margin = self.between_clearance_m if clearance_m is None else clearance_m
        footprint = self.robot_footprint_m if footprint_m is None else footprint_m
        if (not all(math.isfinite(v) for v in (radius, margin, search_band_m))
                or radius <= 0 or margin < 0 or search_band_m <= 0
                or not isinstance(max_path_checks, int) or max_path_checks <= 0):
            raise ValueError("between 搜尋參數無效。")
        self._set_nav_curr_pose()
        a = np.asarray(self.get_pos(name_a), dtype=float).reshape(2)
        b = np.asarray(self.get_pos(name_b), dtype=float).reshape(2)
        delta = b-a
        length_px = float(np.linalg.norm(delta))
        if not np.all(np.isfinite([*a, *b])) or length_px < 1:
            raise RuntimeError("兩物件座標無效或重疊；無法定義 between。")
        direction = delta/length_px
        normal = np.array([-direction[1], direction[0]])
        midpoint = (a+b)/2
        # Sample at VLMap resolution, capped to a bounded number of points.
        count_along = min(201, max(3, int(math.ceil(length_px))+1))
        band_px = search_band_m/self.map.cs
        count_across = min(81, max(3, int(math.ceil(2*band_px))+1))
        curr_yaw = math.radians(self.curr_ang_deg_on_map)
        ax, ay = self._grid_to_world(a)
        bx, by = self._grid_to_world(b)
        # If the objects are opposite sides of a corridor, the corridor's
        # direction is perpendicular to their connecting line. Also retain
        # current heading; geometric alignment is only a candidate heuristic.
        tangent_yaw = math.atan2(by-ay, bx-ax)+math.pi/2
        yaws = [curr_yaw] if footprint is None else [curr_yaw, tangent_yaw, tangent_yaw+math.pi]
        candidates, seen = [], set()
        for t in np.linspace(0.05, 0.95, count_along):
            for offset in np.linspace(-band_px, band_px, count_across):
                point = a+t*delta+offset*normal
                pos = tuple(int(v) for v in np.rint(point))
                if pos in seen or not all(0 <= v < self.map.gs for v in pos):
                    continue
                seen.add(pos)
                for yaw in yaws:
                    distance_mid = np.linalg.norm(np.asarray(pos)-midpoint)*self.map.cs
                    rotation = abs(math.atan2(math.sin(yaw-curr_yaw), math.cos(yaw-curr_yaw)))
                    score = distance_mid + 0.05*rotation
                    candidates.append((score, pos, yaw))
        print(f"between: 使用 Nav2 避障檢查，候選位姿={len(candidates)}", flush=True)
        if not candidates:
            raise RuntimeError("兩物件間沒有有效的網格候選點。")
        candidates.sort(key=lambda item:item[0])
        start = self.current_world_pose
        checks = 0
        for _, pos, yaw in candidates:
            # Limit planning calls; alternate footprint orientations may
            # need separate plans and are counted separately.
            if checks >= max_path_checks:
                break
            checks += 1
            goal = self._make_goal(pos)
            q = tf_transformations.quaternion_from_euler(0, 0, yaw)
            (goal.pose.orientation.x, goal.pose.orientation.y,
             goal.pose.orientation.z, goal.pose.orientation.w) = q
            path = self.navigator.getPath(start, goal, use_start=True)
            if path is None or not path.poses:
                print(f"between 候選 {checks}: 停靠點={pos}，"
                      f"朝向={math.degrees(yaw):.1f}°，planner 未回傳有效路徑。",
                      flush=True)
                continue
            end_pose = path.poses[-1].pose
            end = end_pose.position
            end_error = math.hypot(end.x-goal.pose.position.x,
                                   end.y-goal.pose.position.y)
            # Use the endpoint returned by Nav2; retain numeric validity checks.
            end_pos = np.array([self.map.gs/2-end.y/self.map.cs,
                                self.map.gs/2+end.x/self.map.cs])
            end_q = end_pose.orientation
            quaternion = np.array([end_q.x, end_q.y, end_q.z, end_q.w])
            if (not np.all(np.isfinite(end_pos)) or
                    not np.all(np.isfinite(quaternion)) or
                    np.linalg.norm(quaternion) < 1e-6):
                print(f"between 候選 {checks}: 路徑終點位姿無效。", flush=True)
                continue
            quaternion /= np.linalg.norm(quaternion)
            _, _, end_yaw = tf_transformations.euler_from_quaternion(quaternion)
            goal.pose.position.x = float(end.x)
            goal.pose.position.y = float(end.y)
            (goal.pose.orientation.x, goal.pose.orientation.y,
             goal.pose.orientation.z, goal.pose.orientation.w) = quaternion
            print(f"between 採用 Nav2 路徑終點=({end.x:.3f}, {end.y:.3f})m，"
                  f"偏差={end_error:.3f}m，朝向={math.degrees(end_yaw):.1f}°",
                  flush=True)
            # Do not force yaw=0: turning across a narrow aisle can collide.
            result = self._navigate_and_wait(goal)
            self._set_nav_curr_pose()
            return result
        raise RuntimeError(f"{checks} 個候選位姿皆無可接受路徑；"
                           "請查看上述規劃失敗訊息與 Nav2 planner 日誌。")


    def turn_absolute(self, angle_deg: float):
       """
        將機器人轉向地圖上的絕對角度 (例如 0 度為正東方)
        """
       self._set_nav_curr_pose()
       delta_deg = angle_deg - self.curr_ang_deg_on_map

       # 將角度限制在 -180 到 180 度之間，確保機器人走最短路徑轉向
       delta_deg = np.mod(delta_deg, 360)
       if delta_deg < -180:
            delta_deg += 360
       elif delta_deg > 180:
            delta_deg -= 360
    
       self.turn(delta_deg)

    def face(self, name: str):
        """Face the nearest object's map position using ROS world-frame yaw."""
        import math

        self._refresh_rotation_pose()
        target_pos = self.get_pos(name)
        target_x, target_y = self._grid_to_world(target_pos)
        current = self.current_world_pose.pose.position
        dx, dy = target_x - current.x, target_y - current.y
        if not all(math.isfinite(v) for v in (dx, dy)):
            raise RuntimeError("目標方向座標無效；中止指令。")
        if math.hypot(dx, dy) < 1e-6:
            raise RuntimeError("目標與機器人位置重疊；無法定義面向方向。")

        # ROS yaw: +X is zero, counterclockwise is positive. Use the
        # unrounded localization position for both bearing and stopping pose.
        yaw = math.atan2(dy, dx)
        print(f"面向 {name}，目標朝向: {math.degrees(yaw):.2f} 度", flush=True)
        return self._rotate_to_yaw(yaw)

    def move_north(self, name: str):
        self._set_nav_curr_pose()
        pos = self.map.get_north_pos(self.curr_pos_on_map, self.curr_ang_deg_on_map, name)
        self.move_to(pos)

    def move_south(self, name: str):
        self._set_nav_curr_pose()
        pos = self.map.get_south_pos(self.curr_pos_on_map, self.curr_ang_deg_on_map, name)
        self.move_to(pos)

    def move_west(self, name: str):
        self._set_nav_curr_pose()
        pos = self.map.get_west_pos(self.curr_pos_on_map, self.curr_ang_deg_on_map, name)
        self.move_to(pos)

    def move_east(self, name: str):
        self._set_nav_curr_pose()
        pos = self.map.get_east_pos(self.curr_pos_on_map, self.curr_ang_deg_on_map, name)
        self.move_to(pos)

    def _read_global_costmap(self):
        """Nav2 uint8 Costmap: 254 lethal, 255 unknown; not OccupancyGrid."""
        import math
        import time
        # A Nav2 "clear entirely" (planner recovery) leaves the global costmap
        # all unknown until its next update (1 Hz). On 2026-12-05 the dock
        # search read it right after arriving and rejected every spot.
        # A rebuilt map always has lethal walls, so wait for them.
        deadline = time.monotonic() + 3.0
        while True:
            msg = self.navigator.getGlobalCostmap()
            if msg is None or msg.header.frame_id != "map":
                raise RuntimeError("無法取得 map 座標系的 Nav2 global costmap。")
            meta = msg.metadata
            if meta.resolution <= 0 or meta.size_x <= 0 or meta.size_y <= 0:
                raise RuntimeError("Nav2 costmap 尺寸或解析度無效。")
            q = meta.origin.orientation
            _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            if abs(yaw) > 1e-6:
                raise RuntimeError("此版本僅支援未旋轉的 Nav2 costmap origin。")
            costs = np.asarray(msg.data, dtype=np.uint8).reshape(meta.size_y, meta.size_x)
            if np.any(costs == 254):
                return costs, meta
            if time.monotonic() > deadline:
                raise RuntimeError("Nav2 global costmap 3 秒內仍未重建（沒有任何障礙物格）；中止指令。")
            print("[costmap] global costmap 剛被清除、尚未重建，等待中...", flush=True)
            time.sleep(0.3)

    def _costmap_goal_is_clear(self, pos, costs, meta, radius_m,
                               clearance_m, max_center_cost):
        """Conservative disk enclosing the robot, plus clearance.

        Treat unknown/outside-map cells as blocked. Disk checks lethal/unknown
        cells; center also respects inscribed and high inflation costs.
        """
        import math
        x, y = self._grid_to_world(pos)
        res = meta.resolution
        cx = (x - meta.origin.position.x) / res
        cy = (y - meta.origin.position.y) / res
        ix, iy = math.floor(cx), math.floor(cy)
        height, width = costs.shape
        radius_cells = (radius_m + clearance_m) / res
        if (cx - radius_cells < 0 or cy - radius_cells < 0 or
                cx + radius_cells >= width or cy + radius_cells >= height):
            return False
        if int(costs[iy, ix]) > max_center_cost:
            return False
        # Include any cell intersecting the disk using half-cell diagonal.
        extent = int(math.ceil(radius_cells + 1))
        x0, x1 = max(0, ix-extent), min(width, ix+extent+1)
        y0, y1 = max(0, iy-extent), min(height, iy+extent+1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = ((xx + 0.5 - cx)**2 + (yy + 0.5 - cy)**2
                <= (radius_cells + math.sqrt(0.5))**2)
        return not np.any(costs[y0:y1, x0:x1][disk] >= 254)

    def _get_object_instances(self, name: str):
        """Return valid (polygon, center, bbox) instances in VLMap row/col units."""
        from shapely.geometry import Polygon

        if not isinstance(name, str) or not name.strip():
            raise ValueError("物件名稱不可為空。")
        contours, centers, bboxes = self.map.get_pos(name)
        ids = self.map.filter_small_objects(bboxes, area_thres=10)
        instances = []
        for index in ids:
            points = np.asarray(contours[index], dtype=float).reshape(-1, 2)
            if len(points) < 3 or not np.all(np.isfinite(points)):
                continue
            polygon = Polygon(points)
            if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
                continue
            instances.append((polygon, centers[index], bboxes[index]))
        if not instances:
            raise RuntimeError(f"找不到可靠的物件輪廓：{name}；中止指令。")
        return instances

    def _report_object_location(self, name, contour, instance_index, instance_count):
        """Report the selected semantic polygon using the runtime map transform."""
        from shapely.geometry import Point

        rmin, cmin, rmax, cmax = contour.bounds
        center_grid = ((rmin+rmax)/2, (cmin+cmax)/2)
        center_world = self._grid_to_world(center_grid)
        curr = np.asarray(self.curr_pos_on_map, dtype=float)
        boundary = contour.exterior
        nearest = boundary.interpolate(boundary.project(Point(*curr)))
        edge_grid = (nearest.x, nearest.y)
        edge_world = self._grid_to_world(edge_grid)
        vertices_world = [self._grid_to_world(point) for point in boundary.coords]
        world = np.asarray(vertices_world)
        distance = float(contour.distance(Point(*curr))*self.map.cs)
        info = dict(name=name, instance_index=int(instance_index),
                    instance_count=int(instance_count), frame_id="map",
                    center_grid=list(center_grid), center_world=list(center_world),
                    nearest_edge_grid=list(edge_grid), nearest_edge_world=list(edge_world),
                    contour_world=[list(point) for point in vertices_world],
                    robot_world=list(self._grid_to_world(curr)),
                    center_to_edge_m=distance)
        print(
            f"[VLMap 查詢] {name}：有效物件數={instance_count}，"
            f"選中索引={instance_index}（從 0 起算）\n"
            f"  輪廓包圍盒中心 grid(row,col)=({center_grid[0]:.2f}, {center_grid[1]:.2f})，"
            f"map(x,y)=({center_world[0]:.3f}, {center_world[1]:.3f})m\n"
            f"  輪廓範圍 map: x=[{world[:, 0].min():.3f}, {world[:, 0].max():.3f}]，"
            f"y=[{world[:, 1].min():.3f}, {world[:, 1].max():.3f}]m\n"
            f"  最近語意邊緣 map=({edge_world[0]:.3f}, {edge_world[1]:.3f})m，"
            f"目前中心至邊緣={distance:.3f}m", flush=True)
        return info

    def inspect_object(self, name: str):
        """Inspect the same nearest instance as move_to_object, without moving."""
        self._set_nav_curr_pose()
        instances = self._get_object_instances(name)
        index = self.map.select_nearest_obj(
            [item[1] for item in instances], [item[2] for item in instances],
            self.curr_pos_on_map)
        return self._report_object_location(name, instances[index][0], index, len(instances))

    def move_to_object(self, name: str, safe_distance_m: float = 0.3, # 中心到物件語意邊緣，目標距離 30cm
                       distance_tolerance_m: float = 0.10,
                       robot_radius_m: float = None,
                       clearance_m: float = 0.05, # 車身外額外保留 5cm 的碰撞檢查間距
                       max_path_checks: int = 12,
                       max_center_cost: int = 200): # 停靠中心所在成本格必須 ≤ 200
        """Dock around the nearest instance using center-to-edge distance.

        Prefer the configured footprint unless robot_radius_m is supplied.
        """
        self._set_nav_curr_pose()
        instances = self._get_object_instances(name)
        index = self.map.select_nearest_obj(
            [item[1] for item in instances], [item[2] for item in instances],
            self.curr_pos_on_map)
        self._report_object_location(name, instances[index][0], index, len(instances))

        # 第一段：由 Nav2 導航到選定的停靠點附近。
        result = self._move_to_object_instance(
            name,
            instances[index][0],
            safe_distance_m,
            distance_tolerance_m,
            robot_radius_m,
            clearance_m,
            max_path_checks,
            max_center_cost,
            verify_arrival_distance=False, # 因為第一項是 False，就不會因為這段「語意距離不符合」而報錯，會繼續讀取 scan、取得 distance，再決定是否直行
            max_search_distance_m=1.20,
        )

        # 第二段：讀取 scan，計算車頭還能向前多少。
        # distance = self.get_forward_approach_distance(
        #     threshold_m=0.15,
        #     front_offset_m=0.25,
        #     half_width_m=0.25,
        # )

        # print(f"[最後靠近] 計算前進距離：{distance:.3f}m", flush=True)

        # # 已經足夠近，就不前進。
        # if distance <= 0.0:
        #     return result

        # 第三段：使用既有 drive_forward() 執行固定距離直行。
        # return self.drive_forward(distance)
        return result
        

    def inspect_object_near(self, name: str, reference_name: str,
                            near_distance_m: float = None,
                            ambiguity_tolerance_m: float = 0.0):
        """Find the nearest non-overlapping raw component, without motion.

        Keep whole raw 3-D connected components without cup-size, semantic
        quality, observation-count or table-membership gates. Select the
        reference with most raw category voxels (then largest core envelope).
        For equally supported references, prefer the one with a nearer eligible
        target. Reject positive-area target overlap with either its original
        core envelope or associated processed reference contour. Boundary-only
        contact is allowed. Distances are 2-D polygon gaps in metres.
        None means no maximum search distance. Only exact target ties abort by
        default; a caller can explicitly request a larger ambiguity tolerance.
        """
        if (not math.isfinite(ambiguity_tolerance_m) or ambiguity_tolerance_m < 0
                or not math.isfinite(self.map.cs) or self.map.cs <= 0
                or (near_distance_m is not None and
                    (not math.isfinite(near_distance_m) or near_distance_m <= 0))):
            raise ValueError("near 距離、歧義容許值或地圖解析度無效。")
        if (not isinstance(name, str) or not isinstance(reference_name, str)
                or not name.strip() or not reference_name.strip()
                or name.strip().casefold() == reference_name.strip().casefold()):
            raise ValueError("目標與參考物件須為不同且非空的類別名稱。")
        candidates = self._get_relation_candidates(name, reference_name)
        targets, references = candidates[name], candidates[reference_name]
        if not targets or not references:
            raise RuntimeError(f"找不到 {name} 或 {reference_name} 的原始語意區域；中止指令。")
        processed = self._get_object_instances(reference_name)
        # Associate each reference core with the display/legacy contour. This
        # prevents small raw gaps inside a dilated laptop region from qualifying.
        regions = {}
        for ref in references:
            _, item = max(enumerate(processed), key=lambda item:
                          item[1][0].intersection(ref.polygon).area)
            regions[ref.index] = ref.polygon.union(item[0])

        def nearest_eligible_gap(ref):
            region = regions[ref.index]
            return min((target.polygon.distance(region)*self.map.cs
                        for target in targets
                        if target.polygon.intersection(region).area <= 1e-9),
                       default=float('inf'))

        reference = max(references, key=lambda ref: (
            ref.voxel_count, ref.polygon.area, -nearest_eligible_gap(ref), -ref.index))
        region = regions[reference.index]
        print(f"[near 參考] {reference_name}[{reference.index}]，"
              f"原始語意點={reference.voxel_count}；以最多原始點選定參考物件", flush=True)
        rows, ranked = [], []
        for target in targets:
            intersection = target.polygon.intersection(region).area
            overlap = float(intersection/target.polygon.area)
            distance = float(target.polygon.distance(region)*self.map.cs)
            reason = ('與參考物件區域重疊' if intersection > 1e-9 else
                      '超出指定搜尋距離' if near_distance_m is not None and
                      distance > near_distance_m + 1e-9 else '')
            center = target.polygon.centroid
            row = dict(index=target.index,
                       center_map=list(self._grid_to_world((center.x, center.y))),
                       voxel_count=target.voxel_count, span_m=list(target.span_m),
                       overlap_fraction=overlap, distance_m=distance,
                       accepted=not reason, reason=reason)
            rows.append(row)
            print(f"[near 候選] {name}[{target.index}] map={tuple(row['center_map'])}，"
                  f"原始點={target.voxel_count}，重疊={overlap:.1%}，"
                  f"區域間距={distance:.3f}m，{reason or '可選'}", flush=True)
            if not reason:
                ranked.append(dict(target=target.index, reference=reference.index,
                                   distance_m=distance, overlap_fraction=overlap))
        ranked.sort(key=lambda pair: (pair['distance_m'], pair['target']))
        ambiguous = (len(ranked) > 1 and
                     ranked[1]['distance_m']-ranked[0]['distance_m'] <=
                     ambiguity_tolerance_m + 1e-9)
        report = dict(name=name, reference_name=reference_name,
                      selection_rule='nearest_nonoverlap',
                      reference_index=reference.index,
                      reference_voxel_count=reference.voxel_count,
                      status='no_match' if not ranked else
                             'ambiguous' if ambiguous else 'selected',
                      candidates={name: rows}, ranked=ranked)
        self.last_relation_search = report
        return report

    def _get_relation_candidates(self, name, reference_name):
        from vlmaps.robot.relation_search import build_relation_candidates

        layer = getattr(self.map, 'object_layer', None)
        candidates = {}
        for item in (name, reference_name):
            found = layer.find(item) if isinstance(layer, ObjectLayer) else []
            if found:
                candidates[item] = [self._layer_candidate(i, o) for i, o in enumerate(found)]
        remaining = tuple(n for n in (name, reference_name) if n not in candidates)
        if remaining:
            categories = getattr(self.map, 'categories', None)
            if not isinstance(categories, (list, tuple)):
                raise RuntimeError("找不到原始語意類別，無法搜尋 near 候選；中止指令。")
            candidates.update(build_relation_candidates(
                self.map.grid_pos, self.map.scores_mat, list(categories),
                self.map.weight, remaining, self.map.cs,
                filter_candidates=False, infer_surfaces=False))
        self._relation_candidates = candidates
        return candidates

    def _layer_candidate(self, index, item):
        from shapely.geometry import Polygon
        from vlmaps.robot.relation_search import RelationCandidate

        span = (np.ptp(item['core'], axis=0) + 1) * self.map.cs
        # For layer objects the support count is the number of observing views.
        return RelationCandidate(
            index, Polygon(item['contour']), int(item['views']), len(item['core']),
            (float(span[0]), float(span[1]), self.map.cs), (item['z'], item['z']),
            0.0, 1.0, True, '')

    def move_to_object_near(self, name: str, reference_name: str,
                            near_distance_m: float = None,
                            safe_distance_m: float = 0.45,
                            ambiguity_tolerance_m: float = 0.0,
                            distance_tolerance_m: float = 0.10,
                            robot_radius_m: float = None,
                            clearance_m: float = 0.05,
                            max_path_checks: int = 12,
                            max_center_cost: int = 200):
        """Dock at the nearest non-overlapping component of a reference.

        Reference selection is automatic; target ranking uses distance only.
        No maximum target size, quality scoring or same-table requirement.
        Existing footprint, costmap, path and arrival checks remain mandatory.
        Align to the actual submitted goal yaw before reading scan or driving.
        If optional alignment fails after navigation, measure a fresh scan and
        approach along the current heading while pose/task state remain valid.
        """
        report = self.inspect_object_near(name, reference_name, near_distance_m,
                                          ambiguity_tolerance_m)
        if report['status'] == 'no_match':
            raise RuntimeError(
                f"找不到與 {reference_name} 不重疊且符合搜尋距離的 {name}；"
                "請查看 [near 候選]；中止指令。")
        if report['status'] == 'ambiguous':
            raise RuntimeError(
                f"{reference_name} 旁有多個不重疊且距離相同或相近的 {name}，"
                "目標不明確；中止指令。")
        pair = report['ranked'][0]
        targets = self._relation_candidates[name]
        selected = next(item for item in targets if item.index == pair['target'])
        print(f"near: 選定 {name}[{selected.index}]，"
              f"參考 {reference_name}[{pair['reference']}]，"
              f"區域間距={pair['distance_m']:.3f}m，重疊=0%", flush=True)
        self._set_nav_curr_pose()
        self._report_object_location(name, selected.polygon, selected.index, len(targets))
        
        # 第一段：記錄這次真正送出的 goal 朝向。停靠函式只回傳任務結果；
        # 在本次呼叫內攔記，不改共用函式，也不從抵達位置重算另一個方向。
        target_yaw = None
        navigate = self._navigate_and_wait
        had_local_navigate = '_navigate_and_wait' in self.__dict__
        local_navigate = self.__dict__.get('_navigate_and_wait')

        def remember_goal(goal, *args, **kwargs):
            nonlocal target_yaw
            q = goal.pose.orientation
            quaternion = (q.x, q.y, q.z, q.w)
            if (not all(math.isfinite(v) for v in quaternion)
                    or sum(v*v for v in quaternion) < 1e-12):
                raise RuntimeError("停靠目標朝向無效；中止指令。")
            target_yaw = tf_transformations.euler_from_quaternion(quaternion)[2]
            return navigate(goal, *args, **kwargs)

        self._navigate_and_wait = remember_goal
        try:
            result = self._move_to_object_instance(
                name,
                selected.polygon,
                safe_distance_m,
                distance_tolerance_m,
                robot_radius_m,
                clearance_m,
                max_path_checks,
                max_center_cost,
                verify_arrival_distance=False,
            )
        finally:
            if had_local_navigate:
                self._navigate_and_wait = local_navigate
            else:
                del self._navigate_and_wait

        if target_yaw is None:
            raise RuntimeError("未取得這次停靠目標的朝向；中止後續直行。")

        self.last_near_alignment = dict(status='pending',
                                        target_yaw_deg=math.degrees(target_yaw))

        def note_alignment_failure(reason):
            # Alignment is optional; localization and task completion are not.
            # Measure again in the CURRENT body frame before any forward move.
            if not rclpy.ok():
                raise RuntimeError("ROS 已停止；中止後續任務。")
            if self.navigator is None or not self.navigator.isTaskComplete():
                raise RuntimeError("導航尚未結束；禁止繼續後續任務。")
            self._set_nav_curr_pose()  # Failure here remains fatal.
            self.last_near_alignment.update(
                status='unaligned', reason=str(reason),
                actual_yaw_deg=float(self.curr_ang_deg_on_map))
            message = (f"[停靠朝向未完成] {reason}；目前朝向={self.curr_ang_deg_on_map:.2f}°，"
                       "改以目前朝向重新讀取 scan，依新距離執行最後靠近。")
            print(message, flush=True)
            self.navigator.get_logger().warning(message)

        # 第二段：對齊原 goal 朝向，再讀 scan。使用最新定位檢查旋轉掃過
        # 的車身範圍；沒有足夠旋轉空間時略過旋轉，仍重新量測前方距離。
        self._set_nav_curr_pose()
        current_yaw = math.radians(self.curr_ang_deg_on_map)
        error = math.atan2(math.sin(target_yaw-current_yaw),
                           math.cos(target_yaw-current_yaw))
        tolerance_deg = 5.0
        print(f"[停靠朝向對齊] 目標={math.degrees(target_yaw):.2f}°，"
              f"目前={math.degrees(current_yaw):.2f}°，"
              f"誤差={math.degrees(error):+.2f}°（正=左轉，負=右轉）", flush=True)
        if abs(error) > math.radians(tolerance_deg):
            costs, meta = self._read_global_costmap()
            p = self.current_world_pose.pose.position
            pos = (self.map.gs/2-p.y/self.map.cs,
                   self.map.gs/2+p.x/self.map.cs)
            footprint = (getattr(self, 'robot_footprint_m', None)
                         if robot_radius_m is None else None)
            if footprint is not None:
                steps = max(1, int(math.ceil(abs(error)/math.radians(5))))
                clear = all(self._footprint_goal_is_clear(
                    pos, angle, costs, meta, footprint, clearance_m)
                    for angle in np.linspace(current_yaw, current_yaw+error, steps+1))
            else:
                radius = 0.4 if robot_radius_m is None else robot_radius_m
                clear = self._costmap_goal_is_clear(
                    pos, costs, meta, radius, clearance_m, max_center_cost)
            if not clear:
                note_alignment_failure("目前位置沒有安全的朝向對齊空間")
            else:
                try:
                    rotation_result = self._rotate_to_yaw(
                        target_yaw, timeout_s=30.0, max_wz=0.20,
                        yaw_tolerance_deg=tolerance_deg)
                except RuntimeError as exc:
                    # The helper publishes stop in its finally block. A fresh
                    # pose/task check is still required before continuing.
                    note_alignment_failure(f"旋轉未完成：{exc}")
                else:
                    if rotation_result != TaskResult.SUCCEEDED:
                        note_alignment_failure("停靠朝向對齊未成功")
                    else:
                        self._set_nav_curr_pose()

        aligned_yaw = math.radians(self.curr_ang_deg_on_map)
        remaining = math.atan2(math.sin(target_yaw-aligned_yaw),
                               math.cos(target_yaw-aligned_yaw))
        if self.last_near_alignment['status'] != 'unaligned':
            if abs(remaining) > math.radians(tolerance_deg) + 1e-9:
                note_alignment_failure("停靠朝向仍未對齊至 5° 內")
            else:
                self.last_near_alignment.update(status='aligned',
                                                actual_yaw_deg=float(self.curr_ang_deg_on_map))
                print(f"[停靠朝向對齊完成] 目前={self.curr_ang_deg_on_map:.2f}°，"
                      f"目標={math.degrees(target_yaw):.2f}°，"
                      f"剩餘誤差={math.degrees(remaining):+.2f}°", flush=True)

        # 第三段：無論對齊是否完成，重新讀取目前車頭方向的 scan。
        distance = self.get_forward_approach_distance(
            threshold_m=0.15,
            front_offset_m=0.25,
            half_width_m=0.30,
        )

        print(f"[最後靠近] 計算前進距離：{distance:.3f}m", flush=True)

        # 已經足夠近，就不前進。
        if distance <= 0.0:
            return result

        # 第四段：使用既有 drive_forward() 執行固定距離直行。
        return self.drive_forward(distance)

    def _move_to_object_instance(self, name: str, contour, safe_distance_m: float = 0.45,
                                 distance_tolerance_m: float = 0.10,
                                 robot_radius_m: float = None,
                                 clearance_m: float = 0.05,
                                 max_path_checks: int = 12,
                                 max_center_cost: int = 200,
                                 verify_arrival_distance: bool = True,
                                 max_search_distance_m: float = None):
        """Navigate to a fixed Shapely polygon without reselecting its category.

        Distance is robot/base center to the nearest semantic object edge,
        not robot bumper distance or the object's intrinsic front direction.
        Use the configured footprint at the goal heading when available.
        An explicit robot_radius_m overrides it with an enclosing disk; without
        a configured footprint, retain the conservative 0.40m disk fallback.
        VLMap grid and ROS map must be aligned as in _grid_to_world().
        Optional outward search runs only after the current search has no
        usable goal; navigation or arrival failures are never retried here.
        """
        import math
        from shapely.geometry import Point
        footprint = (getattr(self, "robot_footprint_m", None)
                     if robot_radius_m is None else None)
        robot_radius_m = 0.4 if robot_radius_m is None else robot_radius_m
        values = [safe_distance_m, distance_tolerance_m, robot_radius_m,
                  clearance_m, self.map.cs]
        if (not all(math.isfinite(v) for v in values) or safe_distance_m <= 0
                or robot_radius_m <= 0 or clearance_m < 0 or self.map.cs <= 0
                or not 0 < distance_tolerance_m < safe_distance_m
                or not isinstance(max_path_checks, int) or max_path_checks <= 0
                or not 0 <= max_center_cost < 253):
            raise ValueError("停靠距離、容許誤差或安全參數無效。")
        if max_search_distance_m is not None and (
                not math.isfinite(max_search_distance_m) or max_search_distance_m <= 0):
            raise ValueError("向外搜尋距離上限必須為正有限值。")

        def retry_farther(message):
            if (max_search_distance_m is None
                    or safe_distance_m >= max_search_distance_m - 1e-9):
                raise RuntimeError(message)
            next_distance = min(round(safe_distance_m + 0.10, 10),
                                max_search_distance_m)
            print(f"[停靠向外搜尋] {name} 在 {safe_distance_m:.2f}m "
                  f"找不到可用目標，改試 {next_distance:.2f}m"
                  f"（上限 {max_search_distance_m:.2f}m）", flush=True)
            return self._move_to_object_instance(
                name, contour, next_distance, distance_tolerance_m,
                None if footprint is not None else robot_radius_m,
                clearance_m, max_path_checks, max_center_cost,
                verify_arrival_distance=verify_arrival_distance,
                max_search_distance_m=max_search_distance_m)

        # Preserve this exact semantic instance throughout planning and arrival.
        def nearest_edge(position):
            point = Point(float(position[0]), float(position[1]))
            boundary = contour.exterior
            nearest = boundary.interpolate(boundary.project(point))
            return np.array([nearest.x, nearest.y], dtype=float)

        curr = np.asarray(self.curr_pos_on_map, dtype=float)
        if not np.all(np.isfinite(curr)) or contour.covers(Point(*curr)):
            raise RuntimeError("機器人位置無效或位於目標輪廓內；中止指令。")
        edge = nearest_edge(self.curr_pos_on_map)
        if edge is None or np.array_equal(np.asarray(edge), curr):
            raise RuntimeError(f"找不到可靠的物件邊緣：{name}；中止指令。")
        edge = np.asarray(edge, dtype=float).reshape(2)
        if not np.all(np.isfinite(edge)):
            raise RuntimeError("物件邊緣座標無效。")
        direction = curr - edge
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            raise RuntimeError("機器人位置與物件邊緣重疊。")
        approach = direction / norm
        preferred = edge + approach * safe_distance_m / self.map.cs
        costs, meta = self._read_global_costmap()

        def goal_rejection_reason(pos, face_pos, costs, meta):
            if footprint is None:
                clear = self._costmap_goal_is_clear(
                    pos, costs, meta, robot_radius_m, clearance_m, max_center_cost)
                return None if clear else "disk"
            x, y = self._grid_to_world(pos)
            fx, fy = self._grid_to_world(face_pos)
            # Respect the caller's inflation limit as well as the full footprint.
            ix = math.floor((x-meta.origin.position.x)/meta.resolution)
            iy = math.floor((y-meta.origin.position.y)/meta.resolution)
            if not 0 <= iy < costs.shape[0] or not 0 <= ix < costs.shape[1]:
                return "costmap_outside"
            if int(costs[iy, ix]) > max_center_cost:
                return "center_cost"
            clear = self._footprint_goal_is_clear(
                pos, math.atan2(fy-y, fx-x), costs, meta, footprint, clearance_m)
            return None if clear else "footprint"

        # Radius swept by the robot when it turns in place.
        turn_radius_m = (float(np.max(np.hypot(*np.asarray(footprint, dtype=float).T)))
                         if footprint is not None else robot_radius_m)
        candidates = []
        seen = set()
        rejected = dict(outside=0, inside=0, distance=0, costmap_outside=0,
                        center_cost=0, footprint=0, disk=0)
        radii = (safe_distance_m, safe_distance_m-distance_tolerance_m*0.8,
                 safe_distance_m+distance_tolerance_m*0.8)

        def sample_points():
            yield curr
            yield preferred
            # Offset the entire contour, so a blocked approach edge does not
            # hide reachable stopping points on the other sides of the object.
            for radius in radii:
                ring = contour.buffer(radius/self.map.cs).exterior
                count = max(72, int(math.ceil(ring.length)))
                for index in range(count):
                    point = ring.interpolate(index*ring.length/count)
                    yield np.array([point.x, point.y])

        for point in sample_points():
            pos = tuple(np.rint(point).astype(int))
            if pos in seen:
                continue
            seen.add(pos)
            if not all(0 <= value < self.map.gs for value in pos):
                rejected['outside'] += 1
                continue
            if contour.covers(Point(*pos)):
                rejected['inside'] += 1
                continue
            nearest = nearest_edge(pos)
            measured = np.linalg.norm(np.asarray(pos)-nearest)*self.map.cs
            if abs(measured-safe_distance_m) > distance_tolerance_m + 1e-9:
                rejected['distance'] += 1
                continue
            reason = goal_rejection_reason(pos, nearest, costs, meta)
            if reason is not None:
                rejected[reason] += 1
                continue
            score = np.linalg.norm(np.asarray(pos)-preferred)*self.map.cs
            # Prefer spots where the robot can turn in place on the map: the
            # robot arrives at another heading and must rotate to face the
            # object (2026-12-05: stuck 0.37 m from a table with a 0.354 m corner).
            turnable = self._costmap_goal_is_clear(
                pos, costs, meta, turn_radius_m, clearance_m, max_center_cost)
            candidates.append((score, pos, nearest, measured, turnable))
        shape = "設定的車身輪廓" if footprint is not None else f"半徑 {robot_radius_m:.2f}m 圓形"
        diagnostics = (
            f"[停靠搜尋] 車身={shape}，額外間距={clearance_m:.2f}m，"
            f"中心成本上限={max_center_cost}，去重取樣={len(seen)}，"
            f"圖外={rejected['outside']}，物件內={rejected['inside']}，"
            f"距離不符={rejected['distance']}，中心超出成本圖={rejected['costmap_outside']}，"
            f"中心成本過高={rejected['center_cost']}，"
            f"車身輪廓碰撞/未知/越界={rejected['footprint']}，"
            f"圓形檢查拒絕={rejected['disk']}，"
            f"合格={len(candidates)}，"
            f"可原地轉向={sum(item[4] for item in candidates)}"
            f"（半徑 {turn_radius_m:.3f}m+{clearance_m:.2f}m）"
            f"，最多檢查路徑={max_path_checks}")
        print(diagnostics, flush=True)
        if not candidates:
            return retry_farther(f"找不到 {name} 外 {safe_distance_m:.2f}±"
                               f"{distance_tolerance_m:.2f}m 的安全停靠點；"
                               "距離為車身中心至物件邊緣，請查看 [停靠搜尋] 統計；中止指令。")
        # Turnable spots first; if none can turn, keep the old order.
        candidates.sort(key=lambda item: (not item[4], item[0]))

        for rank, (score, pos, nearest, measured, turnable) in enumerate(candidates, start=1):
            wx, wy = self._grid_to_world(pos)
            print(
                f"[候選 {rank:03d}] grid={pos}，"
                f"map=({wx:.3f}, {wy:.3f})m，"
                f"物件邊緣距離={measured:.3f}m，"
                f"可原地轉向={'是' if turnable else '否'}，"
                f"score={score:.3f}",
                flush=True,
            )
        start = self.current_world_pose
        for _, pos, face_pos, measured, _ in candidates[:max_path_checks]:
            goal = self._make_goal(pos, face_pos)
            path = self.navigator.getPath(
                start, goal, planner_id="GridBased", use_start=True)
            if path is None or not path.poses:
                continue
            # Planner tolerance may return a path ending near, rather than
            # at, the requested goal. Reject larger endpoint deviations.
            end = path.poses[-1].pose.position
            endpoint_error = math.hypot(end.x-goal.pose.position.x,
                                        end.y-goal.pose.position.y)
            if endpoint_error > min(distance_tolerance_m/2, meta.resolution):
                continue
            # Refresh costmap before sending the actual navigation action.
            latest_costs, latest_meta = self._read_global_costmap()
            reason = goal_rejection_reason(pos, face_pos, latest_costs, latest_meta)
            if reason is not None:
                continue
            edge_x, edge_y = self._grid_to_world(face_pos)
            print(
                f"[停靠目標] {name} grid={pos}，"
                f"map=({goal.pose.position.x:.3f}, {goal.pose.position.y:.3f})m，"
                f"語意邊緣=({edge_x:.3f}, {edge_y:.3f})m，"
                f"中心至語意邊緣={measured:.3f}m", flush=True)
            result = self._navigate_and_wait(goal)
            # Nav2 success uses its configured goal tolerance. Independently
            # check actual localized distance before allowing the next step.
            self._set_nav_curr_pose()
            p = self.current_world_pose.pose.position
            actual_pos = np.array([self.map.gs / 2 - p.y / self.map.cs,
                                   self.map.gs / 2 + p.x / self.map.cs])
            if (not np.all(np.isfinite(actual_pos)) or
                    contour.covers(Point(*actual_pos))):
                raise RuntimeError("抵達後定位無效或位於目標輪廓內；中止後續動作。")
            actual_edge = nearest_edge(actual_pos)
            if actual_edge is None:
                raise RuntimeError("抵達後無法驗證物件距離；中止後續動作。")
            ex, ey = self._grid_to_world(actual_edge)
            actual_distance = math.hypot(p.x-ex, p.y-ey)
            goal_error = math.hypot(p.x-goal.pose.position.x, p.y-goal.pose.position.y)
            print(
                f"[停靠抵達] map=({p.x:.3f}, {p.y:.3f})m，"
                f"yaw={self.curr_ang_deg_on_map:.2f}deg，"
                f"語意邊緣=({ex:.3f}, {ey:.3f})m，"
                f"中心至語意邊緣={actual_distance:.3f}m，"
                f"與導航目標偏差={goal_error:.3f}m", flush=True)
            if (verify_arrival_distance and abs(actual_distance-safe_distance_m) > distance_tolerance_m + 1e-9):
                raise RuntimeError(f"抵達後定位距離 {actual_distance:.2f}m 不符合 "
                                   f"{safe_distance_m:.2f}±{distance_tolerance_m:.2f}m；"
                                   "中止後續動作。請檢查 Nav2 goal tolerance 與定位。")
            return result
        return retry_farther(f"前 {min(len(candidates), max_path_checks)} 個候選點"
                           "皆無可接受路徑；中止指令。可增加 max_path_checks。")

    def move_forward(self, meters: float):
        self._set_nav_curr_pose()
        pos = self.map.get_forward_pos(self.curr_pos_on_map, self.curr_ang_deg_on_map, meters)
        self.move_to(pos)
