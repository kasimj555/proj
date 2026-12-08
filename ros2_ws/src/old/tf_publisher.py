#!/usr/bin/env python3
"""
TF publisher v2 — поза + ориентация из PX4.
Фреймы: map → odom → base_link → camera_link
PX4 NED → ROS ENU конвертация.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import VehicleLocalPosition, VehicleAttitude
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
import math

QOS_PX4 = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

def ned_to_enu_pos(x, y, z):
    """PX4 NED → ROS ENU position"""
    return x, -y, -z

def ned_to_enu_quat(qw, qx, qy, qz):
    """
    PX4 NED quaternion → ROS ENU quaternion.
    Rotation: ENU = R * NED where R rotates x->x, y->-y, z->-z
    Equivalent to: rotate 180° around X axis then apply NED quat.
    """
    # NED→ENU: swap axes and flip signs
    # q_enu = q_rot * q_ned where q_rot = [0, 1, 0, 0] (180° around X)
    # Result: qw_e=qw, qx_e=qx, qy_e=-qy, qz_e=-qz  (then reorder NED→ENU axes)
    # Correct formula for PX4 NED to ROS ENU:
    return qw, qx, -qy, -qz


class TFPublisherV2(Node):
    def __init__(self):
        super().__init__('tf_publisher_v2', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.br = TransformBroadcaster(self)
        self.static_br = StaticTransformBroadcaster(self)

        self.pos = None
        self.att = None

        self.pos_sub = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
            self.pos_callback, QOS_PX4)

        self.att_sub = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude',
            self.att_callback, QOS_PX4)

        # Статический TF: base_link → camera_link
        # Depth camera смотрит вперёд (вдоль X), немного вниз
        self._publish_static_camera_tf()

        self.timer = self.create_timer(0.02, self.publish_tf)  # 50 Hz

    def _publish_static_camera_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = 'camera_link'
        # x500_depth: камера ~15cm вперёд, ~10cm вниз, наклон 15° вниз
        t.transform.translation.x = 0.15
        t.transform.translation.y = 0.0
        t.transform.translation.z = -0.10
        # наклон 15° вниз вокруг Y: quat = [cos(7.5°), 0, sin(7.5°), 0]
        angle = math.radians(15.0)
        t.transform.rotation.w = math.cos(angle / 2)
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = math.sin(angle / 2)
        t.transform.rotation.z = 0.0
        self.static_br.sendTransform(t)

    def pos_callback(self, msg):
        self.pos = msg

    def att_callback(self, msg):
        self.att = msg

    def publish_tf(self):
        if self.pos is None or self.att is None:
            return
        if len(self.att.q) < 4:
            return

        now = self.get_clock().now().to_msg()

        # map → odom (статично, совпадают)
        t0 = TransformStamped()
        t0.header.stamp = now
        t0.header.frame_id = 'map'
        t0.child_frame_id = 'odom'
        t0.transform.rotation.w = 1.0
        self.br.sendTransform(t0)

        # odom → base_link (поза дрона)
        x, y, z = ned_to_enu_pos(self.pos.x, self.pos.y, self.pos.z)
        qw, qx, qy, qz = ned_to_enu_quat(
            float(self.att.q[0]), float(self.att.q[1]),
            float(self.att.q[2]), float(self.att.q[3])
        )

        t1 = TransformStamped()
        t1.header.stamp = now
        t1.header.frame_id = 'odom'
        t1.child_frame_id = 'base_link'
        t1.transform.translation.x = float(x)
        t1.transform.translation.y = float(y)
        t1.transform.translation.z = float(z)
        t1.transform.rotation.w = float(qw)
        t1.transform.rotation.x = float(qx)
        t1.transform.rotation.y = float(qy)
        t1.transform.rotation.z = float(qz)
        self.br.sendTransform(t1)


def main():
    rclpy.init()
    node = TFPublisherV2()
    rclpy.spin(node)


if __name__ == '__main__':
    main()