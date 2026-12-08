#!/usr/bin/env python3
"""Глобальный планировщик (опциональный слой) → nav_msgs/Path в /uav/global_path.

RL-навигатор работает и без него. Когда планировщик запущен, навигатор летит к
точке на пути в 4 м впереди, а локальное уклонение остаётся за политикой.

  # карта известна заранее (JSON мира) — A* по статическим препятствиям
  python3 ros2/global_planner_node.py --mode known --scene worlds/SC7a_clutter_field_low.json

  # карты нет — строится онлайн из облаков точек (выход из тупиков, «комнат»)
  python3 ros2/global_planner_node.py --mode online

Свой планировщик (RRT*, D* Lite, по OctoMap…): унаследуйте uav_nav.planners.GlobalPlanner
и подставьте в make_planner() ниже — интерфейс навигатора не меняется.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav_msgs.msg import Path  # noqa: E402
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,  # noqa: E402
                       qos_profile_sensor_data)
from sensor_msgs.msg import PointCloud2  # noqa: E402

from uav_nav.config import load_config  # noqa: E402
from uav_nav.frames import camera_points_to_enu, ned_to_enu, quat_to_rot  # noqa: E402
from uav_nav.pointcloud import cloud_to_xyz  # noqa: E402

QOS_PX4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
QOS_LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)


class GlobalPlannerNode(Node):
    def __init__(self, args):
        super().__init__("global_planner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.args = args
        self.cfg = load_config(args.config)
        rc = self.cfg["ros"]
        self.spawn = np.array(args.spawn if args.spawn else rc["spawn_gz"], dtype=float)
        self.cam_pitch = np.radians(self.cfg["camera"].get("pitch_deg", 0.0))
        self.radius = self.cfg["drone"]["radius"]
        self.z_max = self.cfg["env"]["z_max"]
        self.pos = None
        self.att = None
        self.goal = None
        self.last_cloud = 0.0

        if args.mode == "known":
            from uav_nav.geometry import SceneGeometry
            from uav_nav.planners import GridAStarPlanner
            from uav_nav.scene import Scene
            geo = SceneGeometry(Scene.load(args.scene))
            t0 = time.time()
            self.planner = GridAStarPlanner.from_scene(geo, res=args.res, inflate=self.radius + args.margin,
                                                       z_max=self.z_max)
            self.get_logger().info(f"Карта занятости {self.planner.occ.shape} за {time.time() - t0:.1f} с")
            self.vmap = None
        else:
            from uav_nav.mapping import VoxelMap
            half = self.cfg["env"]["arena"] / 2 + 1.0
            b = args.bounds or [-half, half, -half, half]
            self.vmap = VoxelMap(b, self.z_max, res=0.25)
            self.planner = None
            self.create_subscription(PointCloud2, rc["topic_cloud"], self._on_cloud, qos_profile_sensor_data)

        self.create_subscription(VehicleLocalPosition, rc["topic_local_position"], self._on_pos, QOS_PX4)
        self.create_subscription(VehicleAttitude, rc["topic_attitude"], self._on_att, QOS_PX4)
        self.create_subscription(PoseStamped, "/uav/goal", self._on_goal, QOS_LATCHED)
        self.pub = self.create_publisher(Path, rc["topic_global_path"], 1)
        self.timer = self.create_timer(1.0 / args.rate, self._replan)
        self.get_logger().info(f"Глобальный планировщик ({args.mode}) запущен, жду /uav/goal")

    def _on_pos(self, m):
        self.pos = ned_to_enu([m.x, m.y, m.z], self.spawn)

    def _on_att(self, m):
        self.att = np.array([m.q[0], m.q[1], m.q[2], m.q[3]], dtype=float)

    def _on_goal(self, m):
        self.goal = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
        self.get_logger().info(f"Новая цель {np.round(self.goal, 2).tolist()}")

    def _on_cloud(self, msg):
        now = time.time()
        if self.pos is None or self.att is None or now - self.last_cloud < 0.2:
            return
        self.last_cloud = now
        pts = cloud_to_xyz(msg)[::4]
        p_ned = [self.pos[1] - self.spawn[1], self.pos[0] - self.spawn[0], -(self.pos[2] - self.spawn[2])]
        pts_enu = camera_points_to_enu(pts, quat_to_rot(self.att), p_ned, self.spawn, self.cam_pitch)
        self.vmap.insert(pts_enu, sensor_pos=self.pos)

    def _replan(self):
        if self.pos is None or self.goal is None:
            return
        if np.linalg.norm(self.goal - self.pos) < 1.0:
            return
        planner = self.planner if self.planner is not None else \
            self.vmap.planner(inflate=self.radius + self.args.margin, plan_res=self.args.res)
        t0 = time.time()
        path = planner.plan(self.pos, self.goal)
        dt = time.time() - t0
        if path is None:
            self.get_logger().warn(f"Путь не найден ({dt:.2f} с)")
            return
        msg = Path()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for p in path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in p)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.pub.publish(msg)
        L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        self.get_logger().info(f"Путь: {len(path)} точек, {L:.1f} м, {dt * 1000:.0f} мс",
                               throttle_duration_sec=5.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["known", "online"], default="known")
    ap.add_argument("--scene", default=None, help="JSON мира (для --mode known)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--spawn", nargs=3, type=float, default=None)
    ap.add_argument("--bounds", nargs=4, type=float, default=None, help="xmin xmax ymin ymax для онлайн-карты")
    ap.add_argument("--res", type=float, default=0.5, help="шаг сетки A*, м")
    ap.add_argument("--margin", type=float, default=0.3, help="запас к радиусу дрона при раздутии, м")
    ap.add_argument("--rate", type=float, default=1.0, help="частота перепланирования, Гц")
    args, ros_args = ap.parse_known_args()
    if args.mode == "known" and not args.scene:
        sys.exit("--mode known требует --scene")
    rclpy.init(args=ros_args)
    node = GlobalPlannerNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
