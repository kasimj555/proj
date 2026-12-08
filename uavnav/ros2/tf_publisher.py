#!/usr/bin/env python3
"""TF для RViz/OctoMap: map → odom → base_link → camera_link (исправленная версия).

Отличия от прежнего tf_publisher_v2:
  * правильный перевод NED→ENU: x_enu = y_ned, y_enu = x_ned, z_enu = −z_ned
    (раньше было x,−y,−z — это FRD→FLU, карта в RViz получалась зеркальной
    и повёрнутой относительно мира Gazebo);
  * ориентация FRD→NED → FLU→ENU через матрицы, без ручной перестановки знаков;
  * map совпадает с миром Gazebo (сдвиг на точку спавна), поэтому OctoMap,
    глобальный путь и цели из JSON мира рисуются на своих местах;
  * камера без выдуманного наклона 15° (у x500_depth она смотрит горизонтально).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402

import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster  # noqa: E402

from uav_nav.config import load_config  # noqa: E402
from uav_nav.frames import enu_flu_quat_from_ned_frd, ned_to_enu, ry_flu, rot_to_quat  # noqa: E402

QOS_PX4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


class TFPublisher(Node):
    def __init__(self, args):
        super().__init__("tf_publisher", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        cfg = load_config(args.config)
        rc = cfg["ros"]
        self.spawn = args.spawn if args.spawn else rc["spawn_gz"]
        self.br = TransformBroadcaster(self)
        self.sbr = StaticTransformBroadcaster(self)
        self.pos = None
        self.q = None
        self.create_subscription(VehicleLocalPosition, rc["topic_local_position"], self._on_pos, QOS_PX4)
        self.create_subscription(VehicleAttitude, rc["topic_attitude"], self._on_att, QOS_PX4)

        statics = []
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "map", "odom"
        t.transform.rotation.w = 1.0
        statics.append(t)
        c = TransformStamped()
        c.header.stamp = t.header.stamp
        c.header.frame_id, c.child_frame_id = "base_link", args.camera_frame
        c.transform.translation.x, c.transform.translation.y, c.transform.translation.z = args.camera_offset
        qc = rot_to_quat(ry_flu(float(cfg["camera"].get("pitch_deg", 0.0)) * 3.141592653589793 / 180))
        c.transform.rotation.w, c.transform.rotation.x, c.transform.rotation.y, c.transform.rotation.z = \
            (float(v) for v in qc)
        statics.append(c)
        self.sbr.sendTransform(statics)
        self.create_timer(0.02, self._publish)
        self.get_logger().info(f"TF: map→odom→base_link→{args.camera_frame}, спавн {list(self.spawn)}")

    def _on_pos(self, m):
        self.pos = (m.x, m.y, m.z)

    def _on_att(self, m):
        self.q = (m.q[0], m.q[1], m.q[2], m.q[3])

    def _publish(self):
        if self.pos is None or self.q is None:
            return
        p = ned_to_enu(self.pos, self.spawn)
        w, x, y, z = enu_flu_quat_from_ned_frd(self.q)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in p)
        t.transform.rotation.w, t.transform.rotation.x = float(w), float(x)
        t.transform.rotation.y, t.transform.rotation.z = float(y), float(z)
        self.br.sendTransform(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--spawn", nargs=3, type=float, default=None)
    ap.add_argument("--camera-frame", default="camera_link")
    ap.add_argument("--camera-offset", nargs=3, type=float, default=[0.12, 0.03, 0.242],
                    help="положение камеры OakD-Lite на x500_depth, м")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = TFPublisher(args)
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
