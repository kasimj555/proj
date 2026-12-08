#!/usr/bin/env python3
"""
VFH+ obstacle avoidance controller для PX4 + ROS2.

Алгоритм:
  1. PointCloud2 → угловая гистограмма препятствий (азимут × высота)
  2. Найти свободный сектор ближайший к направлению на цель
  3. Скорректировать скорость по высоте (подняться/опуститься если путь заблокирован)
  4. Публиковать velocity setpoint в offboard режиме

Состояния: IDLE → ARMING → TAKEOFF → NAVIGATE → HOVER → LAND → DONE

Запуск:
  python3 vfh_controller.py --goal 0 12 2.0 --speed 1.5
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint,
    VehicleCommand, VehicleLocalPosition,
    VehicleStatus, VehicleLandDetected, VehicleAttitude
)
from sensor_msgs.msg import PointCloud2
import numpy as np
import struct
import math
import argparse

QOS_PX4 = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1
)

# --- VFH параметры ---
N_SECTORS     = 72       # секторов по азимуту (360/72 = 5° каждый)
N_VERT        = 9        # секторов по вертикали (-40° до +40°)
DANGER_DIST   = 2.5      # м — препятствие считается опасным
SAFE_DIST     = 3.5      # м — зона комфорта
MAX_RANGE     = 8.0      # м — дальше игнорировать
THRESHOLD     = 3        # точек в секторе чтобы считать заблокированным
VALLEY_WIDTH  = 3        # минимальная ширина свободного коридора (секторов)

# --- Навигация ---
TAKEOFF_HEIGHT  = 2.0
CRUISE_SPEED    = 1.5    # м/с горизонтальная
VERT_SPEED      = 0.8    # м/с вертикальная
GOAL_TOLERANCE  = 0.6    # м
HOVER_TIME      = 2.0    # сек


class State:
    IDLE      = 0
    ARMING    = 1
    TAKEOFF   = 2
    NAVIGATE  = 3
    HOVER     = 4
    LAND      = 5
    DONE      = 6


def parse_pointcloud(msg):
    """
    Быстрый парсинг PointCloud2 → numpy array (N, 3) в frame камеры.
    Берём каждую 4-ю точку для скорости.
    """
    # Определяем offsets полей x,y,z
    field_map = {f.name: f.offset for f in msg.fields}
    ox, oy, oz = field_map['x'], field_map['y'], field_map['z']
    point_step = msg.point_step
    data = msg.data

    total = msg.width * msg.height
    step = 4  # downsample
    indices = range(0, total, step)
    pts = []
    for i in indices:
        base = i * point_step
        x = struct.unpack_from('f', data, base + ox)[0]
        y = struct.unpack_from('f', data, base + oy)[0]
        z = struct.unpack_from('f', data, base + oz)[0]
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            pts.append((x, y, z))
    return np.array(pts, dtype=np.float32) if pts else np.empty((0, 3))


class VFHController(Node):
    def __init__(self, goal_enu=(0.0, 12.0, 2.0), speed=CRUISE_SPEED):
        super().__init__('vfh_controller', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.goal_enu = np.array(goal_enu, dtype=float)
        self.cruise_speed = speed

        self.state       = State.IDLE
        self.pos         = None
        self.att         = None
        self.landed      = True
        self.nav_state   = 0
        self.arming_state = 0
        self.cloud       = np.empty((0, 3))
        self.offboard_counter = 0
        self.hover_start = None

        # Сглаживание velocity (low-pass)
        self.smooth_vx   = 0.0
        self.smooth_vy   = 0.0
        self.smooth_vz   = 0.0
        self.ALPHA        = 0.15   # 0=нет изменений, 1=без сглаживания
        self.last_yaw_cmd = float('nan')
        self.vfh_counter  = 0      # VFH пересчитывается каждые N тиков

        # Publishers
        self.pub_ocm  = self.create_publisher(OffboardControlMode,  '/fmu/in/offboard_control_mode', 10)
        self.pub_traj = self.create_publisher(TrajectorySetpoint,    '/fmu/in/trajectory_setpoint',   10)
        self.pub_cmd  = self.create_publisher(VehicleCommand,        '/fmu/in/vehicle_command',       10)

        # Subscribers
        self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
                                 self.pos_cb, QOS_PX4)
        self.create_subscription(VehicleAttitude, '/fmu/out/vehicle_attitude',
                                 self.att_cb, QOS_PX4)
        self.create_subscription(VehicleStatus, '/fmu/out/vehicle_status_v2',
                                 self.status_cb, QOS_PX4)
        self.create_subscription(VehicleLandDetected, '/fmu/out/vehicle_land_detected',
                                 self.land_cb, QOS_PX4)
        self.create_subscription(PointCloud2, '/depth_camera/points',
                                 self.cloud_cb, rclpy.qos.qos_profile_sensor_data)

        self.timer = self.create_timer(0.02, self.loop)  # 50 Hz
        self.get_logger().info(f'VFH controller started. Goal ENU: {self.goal_enu}')

    # ---- Callbacks ----

    def pos_cb(self, msg):    self.pos = msg
    def att_cb(self, msg):    self.att = msg
    def land_cb(self, msg):   self.landed = msg.landed

    def status_cb(self, msg):
        self.nav_state    = msg.nav_state
        self.arming_state = msg.arming_state

    def cloud_cb(self, msg):
        self.cloud = parse_pointcloud(msg)

    # ---- Утилиты ----

    def pos_enu(self):
        """Текущая позиция ENU"""
        if self.pos is None:
            return None
        return np.array([self.pos.x, -self.pos.y, -self.pos.z])

    def yaw_ned(self):
        """Текущий yaw в NED (радианы)"""
        if self.att is None:
            return 0.0
        q = self.att.q
        # yaw из кватерниона NED
        siny = 2.0 * (float(q[0])*float(q[3]) + float(q[1])*float(q[2]))
        cosy = 1.0 - 2.0*(float(q[2])**2 + float(q[3])**2)
        return math.atan2(siny, cosy)

    def yaw_enu(self):
        """Yaw в ENU (от оси X к оси Y)"""
        yaw_n = self.yaw_ned()
        # NED yaw: от N к E; ENU yaw: от X(=N) к Y(=-E в NED)
        return -yaw_n

    def enu_to_ned_vel(self, vx, vy, vz):
        return float(vx), float(-vy), float(-vz)

    def dist_to_goal(self):
        p = self.pos_enu()
        if p is None:
            return float('inf')
        return float(np.linalg.norm(self.goal_enu - p))

    def send_cmd(self, command, p1=0.0, p2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command   = command
        msg.param1    = float(p1)
        msg.param2    = float(p2)
        msg.target_system    = 1
        msg.target_component = 1
        msg.source_system    = 1
        msg.source_component = 1
        msg.from_external    = True
        self.pub_cmd.publish(msg)

    def pub_offboard_mode(self, velocity=False, position=False):
        msg = OffboardControlMode()
        msg.timestamp    = self.get_clock().now().nanoseconds // 1000
        msg.position     = position
        msg.velocity     = velocity
        msg.acceleration = False
        msg.attitude     = False
        msg.body_rate    = False
        self.pub_ocm.publish(msg)

    def pub_vel(self, vx_ned, vy_ned, vz_ned, yaw=float('nan')):
        msg = TrajectorySetpoint()
        msg.timestamp   = self.get_clock().now().nanoseconds // 1000
        msg.position    = [float('nan'), float('nan'), float('nan')]
        msg.velocity    = [float(vx_ned), float(vy_ned), float(vz_ned)]
        msg.yaw         = float(yaw)
        msg.yawspeed    = float('nan')
        self.pub_traj.publish(msg)

    def pub_pos(self, x_ned, y_ned, z_ned, yaw=float('nan')):
        msg = TrajectorySetpoint()
        msg.timestamp   = self.get_clock().now().nanoseconds // 1000
        msg.position    = [float(x_ned), float(y_ned), float(z_ned)]
        msg.velocity    = [float('nan'), float('nan'), float('nan')]
        msg.yaw         = float(yaw)
        self.pub_traj.publish(msg)

    # ---- VFH логика ----

    def build_histogram(self):
        """
        Строим 1D полярную гистограмму по азимуту.
        Точки cloud в frame камеры: X=вперёд, Y=влево, Z=вниз.
        Возвращает: hist[N_SECTORS] = плотность препятствий,
                    blocked[N_SECTORS] = True если сектор заблокирован.
        """
        hist = np.zeros(N_SECTORS, dtype=float)

        if len(self.cloud) == 0:
            return hist, np.zeros(N_SECTORS, dtype=bool)

        pts = self.cloud
        # Дистанция в горизонтальной плоскости
        dist_horiz = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        dist_3d    = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + pts[:, 2]**2)

        # Фильтр: только точки в диапазоне и на высоте дрона (±1.5м от камеры)
        mask = (dist_3d > 0.3) & (dist_3d < MAX_RANGE) & (np.abs(pts[:, 2]) < 1.5)
        pts  = pts[mask]
        dist_horiz = dist_horiz[mask]
        dist_3d    = dist_3d[mask]

        if len(pts) == 0:
            return hist, np.zeros(N_SECTORS, dtype=bool)

        # Азимут каждой точки относительно камеры (X=вперёд)
        # atan2(y, x): 0=вперёд, +90=влево, -90=вправо
        azimuths = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))  # -180..180

        # Вес препятствия: ближе = опаснее
        weight = np.where(dist_3d < DANGER_DIST,
                          (DANGER_DIST / np.maximum(dist_3d, 0.1)) ** 2,
                          np.where(dist_3d < SAFE_DIST,
                                   1.0, 0.3))

        # Заполняем гистограмму
        sector_size = 360.0 / N_SECTORS
        for i in range(len(pts)):
            az = azimuths[i]
            if az < 0:
                az += 360.0
            s = int(az / sector_size) % N_SECTORS
            hist[s] += weight[i]

        blocked = hist > THRESHOLD
        return hist, blocked

    def find_best_direction(self, blocked, goal_az_cam):
        """
        Находим свободный сектор ближайший к goal_az_cam (градусы, 0=вперёд камеры).
        Возвращает угол в градусах (0=вперёд).
        """
        sector_size = 360.0 / N_SECTORS

        # Нормализуем goal_az в индекс
        goal_az = goal_az_cam % 360.0
        goal_idx = int(goal_az / sector_size) % N_SECTORS

        # Если целевой сектор свободен — лететь прямо туда
        if not blocked[goal_idx]:
            return goal_az_cam

        # Ищем свободный коридор ближайший к цели
        best_idx  = None
        best_dist = float('inf')

        for i in range(N_SECTORS):
            # Проверяем ширину коридора
            free = True
            for j in range(VALLEY_WIDTH):
                idx = (i + j) % N_SECTORS
                if blocked[idx]:
                    free = False
                    break
            if not free:
                continue

            # Центр коридора
            center_idx = (i + VALLEY_WIDTH // 2) % N_SECTORS
            # Угловое расстояние до цели
            d = abs(center_idx - goal_idx)
            d = min(d, N_SECTORS - d)
            if d < best_dist:
                best_dist = d
                best_idx  = center_idx

        if best_idx is None:
            # Всё заблокировано — разворот назад
            return (goal_az_cam + 180.0) % 360.0

        return best_idx * sector_size

    def vfh_velocity(self):
        """
        Вычисляет velocity setpoint в NED на основе VFH.
        Возвращает (vx_ned, vy_ned, vz_ned, yaw_ned).
        """
        p_enu = self.pos_enu()
        if p_enu is None:
            return 0.0, 0.0, 0.0, float('nan')

        # Вектор на цель в ENU
        to_goal_enu = self.goal_enu - p_enu
        dist = np.linalg.norm(to_goal_enu)

        if dist < GOAL_TOLERANCE:
            return 0.0, 0.0, 0.0, float('nan')

        # Горизонтальный угол к цели в ENU (от X оси)
        goal_yaw_enu = math.atan2(to_goal_enu[1], to_goal_enu[0])

        # Текущий yaw дрона (ENU)
        drone_yaw_enu = self.yaw_enu()

        # Угол к цели в системе камеры (камера смотрит вперёд по yaw дрона)
        # 0 = прямо перед камерой, + = влево
        rel_angle_rad = goal_yaw_enu - drone_yaw_enu
        rel_angle_deg = math.degrees(rel_angle_rad) % 360.0

        # VFH гистограмма
        _, blocked = self.build_histogram()

        # Лучшее направление (в системе камеры)
        best_az_cam = self.find_best_direction(blocked, rel_angle_deg)

        # Перевод в абсолютный yaw ENU
        best_yaw_enu = drone_yaw_enu + math.radians(best_az_cam)

        # Горизонтальная скорость
        speed = min(self.cruise_speed, dist)
        vx_enu = speed * math.cos(best_yaw_enu)
        vy_enu = speed * math.sin(best_yaw_enu)

        # Вертикальная скорость — держать высоту цели
        dz = self.goal_enu[2] - p_enu[2]
        vz_enu = float(np.clip(dz * 1.5, -VERT_SPEED, VERT_SPEED))

        # Желаемый yaw — смотреть в направлении движения (NED)
        yaw_ned = -best_yaw_enu  # ENU → NED yaw

        # ENU → NED velocity
        vx_ned, vy_ned, vz_ned = self.enu_to_ned_vel(vx_enu, vy_enu, vz_enu)

        return vx_ned, vy_ned, vz_ned, yaw_ned

    # ---- Главный цикл ----

    def loop(self):
        if self.pos is None:
            return

        now  = self.get_clock().now()
        p    = self.pos_enu()

        if self.state == State.IDLE:
            self.pub_offboard_mode(position=True)
            # NED: x=x, y=-y, z=-z_enu
            self.pub_pos(self.pos.x, self.pos.y, -TAKEOFF_HEIGHT)
            self.offboard_counter += 1
            if self.offboard_counter >= 10:
                self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self.state = State.ARMING
                self.get_logger().info('→ ARMING')

        elif self.state == State.ARMING:
            self.pub_offboard_mode(position=True)
            self.pub_pos(self.pos.x, self.pos.y, -TAKEOFF_HEIGHT)
            if self.arming_state == 2:  # ARMED
                self.state = State.TAKEOFF
                self.get_logger().info('→ TAKEOFF')

        elif self.state == State.TAKEOFF:
            self.pub_offboard_mode(position=True)
            self.pub_pos(self.pos.x, self.pos.y, -TAKEOFF_HEIGHT)
            if p is not None and abs(p[2] - TAKEOFF_HEIGHT) < 0.3:
                self.state = State.NAVIGATE
                self.get_logger().info('→ NAVIGATE (VFH active)')

        elif self.state == State.NAVIGATE:
            self.pub_offboard_mode(velocity=True)

            # VFH пересчёт каждые 5 тиков (100мс вместо 20мс)
            self.vfh_counter += 1
            if self.vfh_counter >= 5:
                self.vfh_counter = 0
                vx, vy, vz, yaw = self.vfh_velocity()
                # Low-pass сглаживание
                self.smooth_vx = self.ALPHA * vx + (1 - self.ALPHA) * self.smooth_vx
                self.smooth_vy = self.ALPHA * vy + (1 - self.ALPHA) * self.smooth_vy
                self.smooth_vz = self.ALPHA * vz + (1 - self.ALPHA) * self.smooth_vz
                # Yaw: менять только если отклонение > 10°
                if (math.isnan(self.last_yaw_cmd) or
                        abs(yaw - self.last_yaw_cmd) > math.radians(10)):
                    self.last_yaw_cmd = yaw

            self.pub_vel(self.smooth_vx, self.smooth_vy, self.smooth_vz,
                         self.last_yaw_cmd)

            d = self.dist_to_goal()
            if d < GOAL_TOLERANCE:
                self.hover_start = now
                self.state = State.HOVER
                self.get_logger().info(f'Goal reached (d={d:.2f}m) → HOVER')
            else:
                if self.get_clock().now().nanoseconds % 2_000_000_000 < 20_000_000:
                    self.get_logger().info(
                        f'dist={d:.1f}m  vel=({self.smooth_vx:.1f},{self.smooth_vy:.1f},{self.smooth_vz:.1f})'
                    )

        elif self.state == State.HOVER:
            self.pub_offboard_mode(velocity=True)
            self.pub_vel(0.0, 0.0, 0.0)
            elapsed = (now - self.hover_start).nanoseconds / 1e9
            if elapsed > HOVER_TIME:
                self.state = State.LAND
                self.get_logger().info('→ LAND')

        elif self.state == State.LAND:
            self.pub_offboard_mode(position=True)
            self.send_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            if self.landed:
                self.state = State.DONE
                self.get_logger().info('DONE')
                self.timer.cancel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--goal', nargs=3, type=float, default=[0.0, 12.0, 2.0],
                        metavar=('X', 'Y', 'Z'), help='Goal ENU (default: 0 12 2)')
    parser.add_argument('--speed', type=float, default=CRUISE_SPEED,
                        help=f'Cruise speed m/s (default: {CRUISE_SPEED})')
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = VFHController(goal_enu=args.goal, speed=args.speed)
    rclpy.spin(node)


if __name__ == '__main__':
    main()