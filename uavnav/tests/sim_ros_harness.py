#!/usr/bin/env python3
"""Оффлайн-проверка ros2/rl_navigator_node.py без ROS, PX4 и Gazebo.

Заглушки rclpy/px4_msgs (tests/fake_ros) + имитатор «PX4 + Gazebo»:
  * PX4: обработка ARM/OFFBOARD, режимы position/velocity из OffboardControlMode,
    отработка уставок (та же модель динамики), наклон корпуса от ускорения;
  * Gazebo: облако точек 160×120 от наклонённой камеры (как OakD-Lite), часы симуляции,
    движение динамических препятствий.
Проверяет весь путь данных ноды: NED↔ENU, компенсацию ориентации, знак yawspeed,
машину состояний (взлёт → эпизоды → удержание), метрики и запись результатов.

  python tests/sim_ros_harness.py --model reactive --episodes 3
  python tests/sim_ros_harness.py --model runs/check/best_model.zip --episodes 5
"""
import argparse
import math
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests", "fake_ros"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ros2"))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402  (заглушка)
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition, VehicleStatus  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402

import rl_navigator_node as navmod  # noqa: E402
from uav_nav.camera import CameraModel  # noqa: E402
from uav_nav.dynamics import DroneDynamics  # noqa: E402
from uav_nav.frames import F_FLU_FRD, P_NED_ENU, enu_to_ned, ned_to_body_flu, rot_to_quat, rz  # noqa: E402
from uav_nav.geometry import SceneGeometry  # noqa: E402
from uav_nav.scene import Scene  # noqa: E402


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry_down(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class FakePX4Gazebo:
    def __init__(self, scene_path, cfg, spawn, yaw0_enu):
        self.geo = SceneGeometry(Scene.load(scene_path))
        self.dyn = DroneDynamics(cfg["drone"])
        self.dyn.reset([spawn[0], spawn[1], 0.0], yaw0_enu)
        self.spawn = np.array(spawn, float)
        self.armed = False
        self.offboard = False
        self.real_cam = CameraModel({"width": 160, "height": 120, "hfov_deg": 73.0, "vfov_deg": 58.0,
                                     "max_range": 19.0, "pitch_deg": 0.0})
        self.acc = np.zeros(3)
        self.collided = False
        self.min_clear = np.inf

    def t(self):
        return rclpy.CLOCK_NS[0] * 1e-9

    def R_enu_flu(self):
        c, s = math.cos(self.dyn.yaw), math.sin(self.dyn.yaw)
        a_fwd = c * self.acc[0] + s * self.acc[1]
        a_left = -s * self.acc[0] + c * self.acc[1]
        pitch = float(np.clip(a_fwd / 9.81, -0.35, 0.35))      # разгон вперёд → нос вниз
        roll = float(np.clip(-a_left / 9.81, -0.35, 0.35))
        return rz(self.dyn.yaw) @ ry_down(pitch) @ rx(roll)

    def handle(self, node):
        for m in node.pubs["/fmu/in/vehicle_command"].msgs:
            if m.command == 400 and m.param1 == 1.0:
                self.armed = True
            if m.command == 176 and m.param2 == 6.0:
                self.offboard = True
        node.pubs["/fmu/in/vehicle_command"].msgs.clear()
        ocm = node.pubs["/fmu/in/offboard_control_mode"].msgs
        tsp = node.pubs["/fmu/in/trajectory_setpoint"].msgs
        if not (self.armed and self.offboard and ocm and tsp):
            ocm.clear(), tsp.clear()
            return np.zeros(4)
        mode, sp = ocm[-1], tsp[-1]
        ocm.clear(), tsp.clear()
        yaw_ned = math.atan2(math.cos(self.dyn.yaw), math.sin(self.dyn.yaw))
        p_ned = enu_to_ned(self.dyn.pos, self.spawn)
        if mode.velocity:
            v_ned = np.array(sp.velocity, float)
            yr = -float(sp.yawspeed)
        else:
            v_ned = np.clip(1.2 * (np.array(sp.position) - p_ned), -2.0, 2.0)
            e = (sp.yaw - yaw_ned + math.pi) % (2 * math.pi) - math.pi
            yr = -1.5 * e
        v_flu = ned_to_body_flu(v_ned, yaw_ned)
        return np.array([v_flu[0], v_flu[1], v_flu[2], yr])

    def step(self, cmd, dt):
        if not self.armed:
            return
        self.acc = self.dyn.step(cmd, dt)
        self.dyn.pos[2] = max(self.dyn.pos[2], 0.0)
        d = float(self.geo.sdf(self.dyn.pos[None], t=self.t(), include_ground=False)[0])
        self.min_clear = min(self.min_clear, d)

    def publish_state(self, node, rc):
        p_ned = enu_to_ned(self.dyn.pos, self.spawn)
        v_ned = P_NED_ENU @ self.dyn.vel
        node.subs[rc["topic_local_position"]](VehicleLocalPosition(
            x=p_ned[0], y=p_ned[1], z=p_ned[2], vx=v_ned[0], vy=v_ned[1], vz=v_ned[2]))
        R_ned_frd = P_NED_ENU @ self.R_enu_flu() @ F_FLU_FRD
        node.subs[rc["topic_attitude"]](VehicleAttitude(q=list(rot_to_quat(R_ned_frd))))
        node.subs[rc["topic_status"]](VehicleStatus(arming_state=2 if self.armed else 1,
                                                   nav_state=14 if self.offboard else 4))

    def publish_cloud(self, node, rc):
        R = self.R_enu_flu()
        rr = self.geo.raycast(self.dyn.pos, self.real_cam.dirs_cam @ R.T, t=self.t(), max_range=19.0)
        pts = self.real_cam.dirs_cam * rr[:, None]
        pts[rr > 18.99] = np.nan
        buf = np.zeros((len(pts), 4), np.float32)
        buf[:, :3] = pts
        m = PointCloud2()
        m.fields = [PointField("x", 0), PointField("y", 4), PointField("z", 8)]
        m.point_step, m.width, m.height = 16, 160, 120
        m.row_step, m.is_bigendian, m.data = 160 * 16, False, buf.tobytes()
        node.subs[rc["topic_cloud"]](m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="reactive")
    ap.add_argument("--scene", default=os.path.join(ROOT, "worlds", "SC7a_clutter_field_low.json"))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-sim", type=float, default=400.0)
    ap.add_argument("--yaw0-deg", type=float, default=-90.0, help="начальный курс ENU (как у дрона в мире)")
    a = ap.parse_args()
    log_dir = tempfile.mkdtemp(prefix="harness_")
    args = SimpleNamespace(model=a.model, config=None, goal=None, scene=a.scene, episodes=a.episodes,
                           seed=a.seed, spawn=None, height=None, max_time=None, hold_time=1.0,
                           cloud_stride=1, no_safety=False, land=False, wall_time=False, log_dir=log_dir)
    node = navmod.RLNavigator(args)
    cfg, rc = node.cfg, node.rc
    sim = FakePX4Gazebo(a.scene, cfg, rc["spawn_gz"], math.radians(a.yaw0_deg))
    dt = 0.02
    k = 0
    cmd = np.zeros(4)
    while rclpy.CLOCK_NS[0] * 1e-9 < a.max_sim and node.state != "DONE":
        rclpy.CLOCK_NS[0] += int(dt * 1e9)
        sim.step(cmd, dt)
        sim.publish_state(node, rc)
        if k % 2 == 0:
            sim.publish_cloud(node, rc)
        for _, cb in node.timers:
            cb()
        cmd = sim.handle(node)
        k += 1
    print(f"\nсостояние: {node.state}, эпизодов: {len(node.results)}, "
          f"истинный мин. зазор за прогон: {sim.min_clear - node.radius:.2f} м, лог: {log_dir}")
    for r in node.results:
        print(f"  {r['outcome']:<10} t={r['time_s']:5.1f}s путь={r['path_length_m']:5.1f}м "
              f"×{r['path_ratio']:.2f} зазор={r['min_clearance_m']:.2f} safety={r['safety_interventions']}")
    print(open(os.path.join(log_dir, "summary.md")).read() if node.results else "нет результатов")


if __name__ == "__main__":
    main()
