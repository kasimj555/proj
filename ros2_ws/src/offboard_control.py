#!/usr/bin/env python3
"""
Offboard controller для PX4 + ROS2.

Режимы:
  IDLE → ARM → TAKEOFF → FLY_TO_GOAL → LAND

Топики:
  out: /fmu/in/offboard_control_mode
       /fmu/in/trajectory_setpoint
       /fmu/in/vehicle_command
  in:  /fmu/out/vehicle_local_position_v1
       /fmu/out/vehicle_status_v2
       /fmu/out/vehicle_land_detected

Использование:
  python3 offboard_controller.py --goal 0 12 2.0
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint,
    VehicleCommand, VehicleLocalPosition,
    VehicleStatus, VehicleLandDetected
)
import math
import argparse
import sys

QOS_PX4 = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

TAKEOFF_HEIGHT = 2.0   # м над землёй
GOAL_TOLERANCE = 0.5   # м — считать цель достигнутой
HOVER_BEFORE_LAND = 2.0  # секунд зависания над целью


class State:
    IDLE = 0
    ARMING = 1
    TAKEOFF = 2
    FLY_TO_GOAL = 3
    HOVER = 4
    LAND = 5
    DONE = 6


class OffboardController(Node):
    def __init__(self, goal_x=0.0, goal_y=12.0, goal_z=2.0):
        super().__init__('offboard_controller', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.goal = (goal_x, goal_y, goal_z)
        self.state = State.IDLE
        self.pos = None
        self.vehicle_status = None
        self.landed = True
        self.offboard_counter = 0
        self.hover_start = None

        # Publishers
        self.pub_ocm = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', 10)
        self.pub_traj = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', 10)
        self.pub_cmd = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', 10)

        # Subscribers
        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
            self.pos_callback, QOS_PX4)
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status_v2',
            self.status_callback, QOS_PX4)
        self.create_subscription(
            VehicleLandDetected, '/fmu/out/vehicle_land_detected',
            self.land_callback, QOS_PX4)

        # Основной цикл 50 Hz
        self.timer = self.create_timer(0.02, self.control_loop)
        self.get_logger().info(
            f'OffboardController started. Goal: {self.goal}')

    def pos_callback(self, msg):
        self.pos = msg

    def status_callback(self, msg):
        self.vehicle_status = msg

    def land_callback(self, msg):
        self.landed = msg.landed

    def ned_pos(self):
        """Текущая позиция в NED (как в PX4)"""
        if self.pos is None:
            return None
        return self.pos.x, self.pos.y, self.pos.z

    def enu_to_ned(self, x, y, z):
        """ROS ENU → PX4 NED"""
        return x, -y, -z

    def dist_to_goal(self):
        p = self.ned_pos()
        if p is None:
            return float('inf')
        gx, gy, gz = self.enu_to_ned(*self.goal)
        return math.sqrt(
            (p[0]-gx)**2 + (p[1]-gy)**2 + (p[2]-gz)**2
        )

    def dist_to_takeoff(self):
        p = self.ned_pos()
        if p is None:
            return float('inf')
        # взлёт: оставаться над стартовой точкой, подняться до -TAKEOFF_HEIGHT (NED z вниз)
        return abs(p[2] - (-TAKEOFF_HEIGHT))

    def publish_offboard_mode(self, position=True, velocity=False):
        msg = OffboardControlMode()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.position = position
        msg.velocity = velocity
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.pub_ocm.publish(msg)

    def publish_trajectory(self, x, y, z, yaw=float('nan')):
        """Команда позиции в NED"""
        msg = TrajectorySetpoint()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.position = [x, y, z]
        msg.yaw = yaw
        msg.velocity = [float('nan'), float('nan'), float('nan')]
        msg.acceleration = [float('nan'), float('nan'), float('nan')]
        self.pub_traj.publish(msg)

    def send_vehicle_command(self, command, param1=0.0, param2=0.0,
                              param5=0.0, param6=0.0, param7=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = command
        msg.param1 = param1
        msg.param2 = param2
        msg.param5 = param5
        msg.param6 = param6
        msg.param7 = param7
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.pub_cmd.publish(msg)

    def arm(self):
        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0)
        self.get_logger().info('ARM sent')

    def set_offboard_mode(self):
        # MAV_CMD_DO_SET_MODE: 1=MAV_MODE_FLAG_CUSTOM_MODE, 6=offboard
        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0, param2=6.0)
        self.get_logger().info('OFFBOARD mode set')

    def land_command(self):
        self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info('LAND sent')

    def control_loop(self):
        if self.pos is None:
            return

        p = self.ned_pos()
        now = self.get_clock().now()

        # Всегда публиковать OffboardControlMode чтобы PX4 не выходил из offboard
        self.publish_offboard_mode(position=True)

        if self.state == State.IDLE:
            # Нужно накопить 10 setpoint-ов до arm/offboard switch
            self.publish_trajectory(p[0], p[1], -TAKEOFF_HEIGHT)
            self.offboard_counter += 1
            if self.offboard_counter >= 10:
                self.set_offboard_mode()
                self.arm()
                self.state = State.ARMING
                self.get_logger().info('→ ARMING')

        elif self.state == State.ARMING:
            self.publish_trajectory(p[0], p[1], -TAKEOFF_HEIGHT)
            # Ждём подтверждения arming (nav_state == offboard)
            if (self.vehicle_status is not None and
                    self.vehicle_status.arming_state == 2):  # ARMED
                self.state = State.TAKEOFF
                self.get_logger().info('→ TAKEOFF')

        elif self.state == State.TAKEOFF:
            # Держать текущий X/Y, подняться до TAKEOFF_HEIGHT
            self.publish_trajectory(p[0], p[1], -TAKEOFF_HEIGHT)
            if self.dist_to_takeoff() < 0.3:
                gx, gy, gz = self.enu_to_ned(*self.goal)
                self.state = State.FLY_TO_GOAL
                self.get_logger().info(
                    f'→ FLY_TO_GOAL ({self.goal[0]}, {self.goal[1]}, {self.goal[2]})')

        elif self.state == State.FLY_TO_GOAL:
            gx, gy, gz = self.enu_to_ned(*self.goal)
            self.publish_trajectory(gx, gy, gz)
            d = self.dist_to_goal()
            if d < GOAL_TOLERANCE:
                self.hover_start = now
                self.state = State.HOVER
                self.get_logger().info(f'Goal reached (d={d:.2f}m) → HOVER')

        elif self.state == State.HOVER:
            gx, gy, gz = self.enu_to_ned(*self.goal)
            self.publish_trajectory(gx, gy, gz)
            elapsed = (now - self.hover_start).nanoseconds / 1e9
            if elapsed > HOVER_BEFORE_LAND:
                self.state = State.LAND
                self.get_logger().info('→ LAND')

        elif self.state == State.LAND:
            self.land_command()
            if self.landed:
                self.state = State.DONE
                self.get_logger().info('DONE — landed')
                self.timer.cancel()

        elif self.state == State.DONE:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--goal', nargs=3, type=float,
                        default=[0.0, 12.0, 2.0],
                        metavar=('X', 'Y', 'Z'),
                        help='Goal position in ENU (default: 0 12 2)')
    # ros2 run передаёт лишние аргументы — игнорируем
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = OffboardController(*args.goal)
    rclpy.spin(node)


if __name__ == '__main__':
    main()