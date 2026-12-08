#!/usr/bin/env python3
"""Проверка камеры и систем координат перед полётом политики (1–2 минуты).

  python3 ros2/check_camera.py

Печатает:
  * частоту облака, число точек, frame_id;
  * реальное поле зрения (по крайним точкам) → впишите в config: ros.real_hfov_deg/real_vfov_deg;
  * ось глубины: у правильного облака x > 0 (вперёд) для всех точек;
  * позицию дрона в мире Gazebo по PX4 (сверьте с GUI Gazebo: дрон должен стоять в спавне);
  * сохраняет кадр, который увидит политика → check_depth.png.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

from uav_nav.camera import CameraModel  # noqa: E402
from uav_nav.config import load_config  # noqa: E402
from uav_nav.frames import level_camera_matrix, ned_to_enu, quat_to_rot, yaw_from_rot_ned, yaw_ned_to_enu  # noqa: E402
from uav_nav.pointcloud import cloud_to_xyz  # noqa: E402

QOS_PX4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


class Check(Node):
    def __init__(self):
        super().__init__("check_camera")
        self.cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
        rc = self.cfg["ros"]
        self.n, self.t0, self.az, self.el, self.xmin = 0, time.time(), 0.0, 0.0, np.inf
        self.pos = self.q = None
        self.last = None
        self.create_subscription(PointCloud2, rc["topic_cloud"], self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(VehicleLocalPosition, rc["topic_local_position"],
                                 lambda m: setattr(self, "pos", (m.x, m.y, m.z)), QOS_PX4)
        self.create_subscription(VehicleAttitude, rc["topic_attitude"],
                                 lambda m: setattr(self, "q", tuple(m.q)), QOS_PX4)
        self.create_timer(3.0, self.report)

    def on_cloud(self, msg):
        pts = cloud_to_xyz(msg)
        self.n += 1
        self.frame, self.wh, self.npts = msg.header.frame_id, (msg.width, msg.height), len(pts)
        if len(pts):
            f = pts[pts[:, 0] > 0.05]
            self.az = max(self.az, float(np.degrees(np.abs(np.arctan2(f[:, 1], f[:, 0]))).max()))
            self.el = max(self.el, float(np.degrees(np.abs(np.arctan2(f[:, 2], f[:, 0]))).max()))
            self.xmin = min(self.xmin, float(pts[:, 0].min()))
        self.last = pts

    def report(self):
        dt = time.time() - self.t0
        if self.n == 0:
            print("Облака нет: проверьте мост parameter_bridge /depth_camera/points")
            return
        print(f"\nоблако: {self.n / dt:.1f} Гц, {self.wh[0]}×{self.wh[1]}, точек {self.npts}, frame_id '{self.frame}'")
        print(f"поле зрения по точкам: H ≈ {2 * self.az:.1f}°, V ≈ {2 * self.el:.1f}° "
              f"(в конфиге: {self.cfg['ros']['real_hfov_deg']}°, {self.cfg['ros']['real_vfov_deg']}°)")
        print(f"min x = {self.xmin:.2f} м " + ("(OK: ось x — глубина)" if self.xmin > 0 else
                                               "(ВНИМАНИЕ: x ≤ 0 — облако не в системе FLU камеры!)"))
        if self.pos is not None and self.q is not None:
            spawn = self.cfg["ros"]["spawn_gz"]
            p = ned_to_enu(self.pos, spawn)
            yaw_enu = math.degrees(yaw_ned_to_enu(yaw_from_rot_ned(quat_to_rot(self.q))))
            print(f"дрон в мире Gazebo: x={p[0]:.2f} y={p[1]:.2f} z={p[2]:.2f}, курс (ENU) {yaw_enu:.0f}°")
            cam = CameraModel(self.cfg["camera"])
            M = level_camera_matrix(quat_to_rot(self.q), math.radians(self.cfg["camera"].get("pitch_deg", 0.0)))
            d = cam.project_points(self.last @ M.T)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave("check_depth.png", d, cmap="magma_r", vmin=0, vmax=cam.max_range)
            print("кадр политики → check_depth.png (близкое — светлое)")


def main():
    rclpy.init()
    n = Check()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
