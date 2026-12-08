import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from px4_msgs.msg import (TrajectorySetpoint, OffboardControlMode,
                           VehicleCommand, VehicleLocalPosition)
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import VehicleAttitude
import math
import argparse

# --- Параметры ---
GRID_SIZE    = 15       # было 11 → покрывает 3м вместо 1.65м
CELL_SIZE    = 0.4      # было 0.3
THRESHOLD    = 10       # было 20 → реагировать раньше
DETECT_DIST  = 8.0      # было 5.0 → видеть дальше
SPEED        = 2.0      # было 0.8
WP_FORWARD   = 2.5      # было 1.0 → waypoint дальше вперёд
STUCK_TIME   = 3.0      # секунд без прогресса → считать застрявшим
STUCK_DIST   = 0.3      # м — минимальный прогресс за STUCK_TIME


def inflate_obstacles(grid, threshold, margin=2):
    """Раздуваем препятствия на margin ячеек"""
    occupied = grid >= threshold
    inflated = occupied.copy()
    rows, cols = occupied.shape
    for r in range(rows):
        for c in range(cols):
            if occupied[r, c]:
                for dr in range(-margin, margin + 1):
                    for dc in range(-margin, margin + 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            inflated[nr, nc] = True
    return ~inflated


class UAVNavigator(Node):
    def __init__(self, goal_offset=(0.0, 10.0, 0.0), takeoff_height=2.0):
        super().__init__('uav_navigator', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.current_pos = None
        self.home_pos    = None
        self.setpoint    = None
        self.phase       = 'wait'
        self.current_yaw = 0.0

        self.takeoff_height = takeoff_height
        self.goal_offset    = np.array(goal_offset)
        self.goal           = None

        self.obstacle  = False
        self.avoid_dir = None

        self.count    = 0
        self.waypoint = None

        # Антизастревание
        self.last_progress_pos  = None
        self.last_progress_time = None
        self.stuck_escape_wp    = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.att_sub = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude',
            self.att_callback, qos)

        self.traj_pub    = self.create_publisher(TrajectorySetpoint,   '/fmu/in/trajectory_setpoint',   10)
        self.offboard_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', 10)
        self.cmd_pub     = self.create_publisher(VehicleCommand,       '/fmu/in/vehicle_command',       10)

        self.pos_sub = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
            self.pos_callback, qos)
        self.pc_sub = self.create_subscription(
            PointCloud2, '/depth_camera/points',
            self.pc_callback, 10)

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info('Navigator запущен')

    def pos_callback(self, msg):
        self.current_pos = np.array([msg.x, msg.y, msg.z])

        if self.home_pos is None:
            self.home_pos = self.current_pos.copy()
            self.goal = np.array([
                self.home_pos[0] + self.goal_offset[0],
                self.home_pos[1] + self.goal_offset[1],
                self.home_pos[2] - self.takeoff_height
            ])
            self.setpoint = self.current_pos.copy()
            self.last_progress_pos  = self.current_pos.copy()
            self.last_progress_time = self.get_clock().now()
            self.get_logger().info(f'Дом: {self.home_pos}')
            self.get_logger().info(f'Цель: {self.goal}')

    def pc_callback(self, msg):
        if self.phase != 'navigate':
            return
        # Не пересчитываем пока летим к waypoint — иначе мечемся
        if self.waypoint is not None:
            return
        try:
            points = np.array([
                [p[0], p[1], p[2]]
                for p in pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
            ])
        except Exception:
            return

        if len(points) == 0:
            self.obstacle = False
            return

        # Смотрим вперёд + небольшая зона по бокам (Y ±3м) и высоте (Z ±2м)
        front = points[
            (points[:, 0] > 0.3) &
            (points[:, 0] < DETECT_DIST) &
            (np.abs(points[:, 1]) < 3.0) &
            (np.abs(points[:, 2]) < 2.0)
        ]

        if len(front) < 50:  # было 100 → реагировать на меньшее кол-во точек
            self.obstacle = False
            self.avoid_dir = None
            return

        self.obstacle = True

        half = (GRID_SIZE // 2) * CELL_SIZE
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

        for p in front:
            y, z = p[1], p[2]
            col = int((-y + half) / CELL_SIZE)
            row = int((z + half) / CELL_SIZE)
            if 0 <= col < GRID_SIZE and 0 <= row < GRID_SIZE:
                grid[row, col] += 1

        free = inflate_obstacles(grid, THRESHOLD, margin=1)

        center_row = GRID_SIZE // 2
        center_col = GRID_SIZE // 2

        best_cell  = None
        best_score = float('inf')

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if free[r, c]:
                    dist = abs(r - center_row) + abs(c - center_col)
                    if dist < best_score:
                        best_score = dist
                        best_cell  = (r, c)

        if best_cell is None:
            self.avoid_dir = 'STOP'
            self.get_logger().warn('Все ячейки заняты!')
            return

        dr = best_cell[0] - center_row
        dc = best_cell[1] - center_col
        self.avoid_dir = (dr, dc)

    def _check_stuck(self):
        """Возвращает True если дрон не двигался STUCK_TIME секунд"""
        if self.current_pos is None or self.last_progress_pos is None:
            return False
        now = self.get_clock().now()
        moved = np.linalg.norm(self.current_pos - self.last_progress_pos)
        if moved > STUCK_DIST:
            self.last_progress_pos  = self.current_pos.copy()
            self.last_progress_time = now
            return False
        elapsed = (now - self.last_progress_time).nanoseconds / 1e9
        return elapsed > STUCK_TIME

    def control_loop(self):
        if self.current_pos is None or self.home_pos is None:
            return

        now = int(self.get_clock().now().nanoseconds / 1000)

        offboard = OffboardControlMode()
        offboard.position  = True
        offboard.timestamp = now
        self.offboard_pub.publish(offboard)

        if self.count == 10:
            self.phase = 'takeoff'
            self._send_command(176, 1.0, 6.0)
            self._send_command(400, 1.0, 0.0)
            self.get_logger().info('Армирование и взлёт')

        self.count += 1
        if self.count < 10:
            return

        if self.phase == 'takeoff':
            self._do_takeoff(now)
        elif self.phase == 'navigate':
            self._do_navigate(now)
        elif self.phase == 'done':
            self._publish_setpoint(self.goal, now)

    def _do_takeoff(self, now):
        target = np.array([
            self.home_pos[0],
            self.home_pos[1],
            self.home_pos[2] - self.takeoff_height
        ])
        self._publish_setpoint(target, now)
        if self.current_pos is not None and abs(self.current_pos[2] - target[2]) < 0.3:
            self.phase = 'navigate'
            self.setpoint = self.current_pos.copy()
            self.get_logger().info('Взлёт завершён! Летим к цели')

    def _do_navigate(self, now):
        if self.current_pos is None:
            return

        dist_to_goal = np.linalg.norm(self.current_pos - self.goal)
        if dist_to_goal < 1.0:
            self.phase = 'done'
            self.get_logger().info('ЦЕЛЬ ДОСТИГНУТА!')
            return

        # Антизастревание: если стоим на месте — отлететь назад и вверх
        if self._check_stuck():
            self.get_logger().warn('Застрял! Escape maneuver...')
            self.waypoint = np.array([
                self.current_pos[0],
                self.current_pos[1] - 1.5,          # назад
                self.current_pos[2] - 1.0            # вверх (NED: минус = вверх)
            ])
            self.waypoint[2] = np.clip(
                self.waypoint[2],
                self.home_pos[2] - 5.0,
                self.home_pos[2] - 0.5
            )
            self.obstacle  = False
            self.avoid_dir = None
            self.last_progress_time = self.get_clock().now()
            self.last_progress_pos  = self.current_pos.copy()

        # Есть активный waypoint — летим к нему
        if self.waypoint is not None:
            dist_wp = np.linalg.norm(self.current_pos - self.waypoint)
            if dist_wp < 0.8:
                self.waypoint = None
                self.get_logger().info('Waypoint достигнут')
            else:
                direction = self.waypoint - self.current_pos
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                self.setpoint = self.current_pos + direction * SPEED
                self._publish_setpoint(self.setpoint, now)
                return

        if not self.obstacle or self.avoid_dir is None:
            # Путь свободен — к цели
            direction = self.goal - self.current_pos
            direction = direction / (np.linalg.norm(direction) + 1e-6)
            self.setpoint = self.current_pos + direction * SPEED

        elif self.avoid_dir == 'STOP':
            # Назад
            direction = self.goal - self.current_pos
            direction = direction / (np.linalg.norm(direction) + 1e-6)
            self.setpoint = self.current_pos - direction * 0.5

        else:
            dr, dc = self.avoid_dir

            # Направление к цели в горизонтальной плоскости
            to_goal = self.goal - self.current_pos
            to_goal_norm = to_goal / (np.linalg.norm(to_goal) + 1e-6)

            # Смещение уклонения: dc → боковое (перпендикуляр к направлению цели)
            # Перпендикуляр к to_goal в плоскости XY: (-to_goal[1], to_goal[0])
            perp = np.array([-to_goal_norm[1], to_goal_norm[0], 0.0])

            # Waypoint: вперёд к цели + боковое смещение + вертикальное
            forward_dist = min(WP_FORWARD, np.linalg.norm(to_goal[:2]) * 0.8)
            self.waypoint = np.array([
                self.current_pos[0] + to_goal_norm[0] * forward_dist - dc * CELL_SIZE * perp[0],
                self.current_pos[1] + to_goal_norm[1] * forward_dist - dc * CELL_SIZE * perp[1],
                self.current_pos[2] - dr * CELL_SIZE
            ])
            self.waypoint[2] = np.clip(
                self.waypoint[2],
                self.home_pos[2] - 5.0,
                self.home_pos[2] - 0.5
            )
            self.get_logger().info(f'Waypoint: {self.waypoint}')
            direction = self.waypoint - self.current_pos
            direction = direction / (np.linalg.norm(direction) + 1e-6)
            self.setpoint = self.current_pos + direction * SPEED

        self._publish_setpoint(self.setpoint, now)

    def _publish_setpoint(self, pos, now, face_target=True):
        traj = TrajectorySetpoint()
        traj.position  = [float(pos[0]), float(pos[1]), float(pos[2])]
        traj.timestamp = now

        if face_target and self.goal is not None and self.current_pos is not None:
            # Yaw в сторону цели (NED: atan2 от оси X к оси Y)
            dx = self.goal[0] - self.current_pos[0]
            dy = self.goal[1] - self.current_pos[1]
            if abs(dx) > 0.1 or abs(dy) > 0.1:
                traj.yaw = float(math.atan2(dy, dx))
            else:
                traj.yaw = self.current_yaw
        else:
            traj.yaw = self.current_yaw

        self.traj_pub.publish(traj)

    def _send_command(self, command, param1=0.0, param2=0.0):
        cmd = VehicleCommand()
        cmd.command          = command
        cmd.param1           = param1
        cmd.param2           = param2
        cmd.target_system    = 1
        cmd.target_component = 1
        cmd.source_system    = 1
        cmd.source_component = 1
        cmd.from_external    = True
        cmd.timestamp        = int(self.get_clock().now().nanoseconds / 1000)
        self.cmd_pub.publish(cmd)

    def att_callback(self, msg):
        q = msg.q
        siny = 2.0 * (q[0] * q[3] + q[1] * q[2])
        cosy = 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
        self.current_yaw = math.atan2(siny, cosy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--goal', nargs=3, type=float, default=[0.0, -12.0, 0.0],
                        metavar=('X', 'Y', 'Z'), help='Goal offset NED (default: 0 10 0)')
    parser.add_argument('--height', type=float, default=2.0,
                        help='Takeoff height m (default: 2.0)')
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = UAVNavigator(goal_offset=args.goal, takeoff_height=args.height)
    rclpy.spin(node)


main()