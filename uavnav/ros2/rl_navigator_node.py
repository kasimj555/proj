#!/usr/bin/env python3
"""RL-навигатор для PX4 SITL + Gazebo Harmonic (ROS 2 Jazzy).

Делает в Gazebo ровно то же, что политика делала в обучающем симуляторе:
  облако /depth_camera/points → компенсация крена/тангажа → проекция в виртуальную
  камеру 32×24 → стек кадров + вектор состояния → политика (10 Гц) → скорость FLU →
  NED → TrajectorySetpoint(velocity, yawspeed) в PX4 (50 Гц).

Режимы:
  # одна цель (координаты мира Gazebo, ENU, как в GUI Gazebo)
  python3 ros2/rl_navigator_node.py --model runs/ppo_v1/best_model.zip --goal 10 -8 2.5

  # несколько целей подряд
  python3 ros2/rl_navigator_node.py --model ... --goal 10 -8 2.5 --goal -9 9 2 --goal 0 0 2

  # серия случайных целей по карте мира + метрики для статьи
  python3 ros2/rl_navigator_node.py --model ... --scene worlds/SC7a_clutter_field_low.json \
        --episodes 30 --seed 1 --log-dir results/gz_rl

  # тот же прогон для классического реактивного алгоритма
  python3 ros2/rl_navigator_node.py --model reactive --scene ... --episodes 30 --seed 1 --log-dir results/gz_reactive

Глобальный планировщик (опционально): если в топик /uav/global_path (nav_msgs/Path,
frame map = мир Gazebo) приходит путь, политика летит к «морковке» на нём;
иначе — прямо к цели. Нода публикует цель в /uav/goal (для планировщика) и то,
что видит политика, в /uav/policy_depth (смотреть: ros2 run rqt_image_view rqt_image_view).
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav_msgs.msg import Path  # noqa: E402
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleAttitude,  # noqa: E402
                          VehicleCommand, VehicleLocalPosition, VehicleStatus)
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,  # noqa: E402
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image, PointCloud2  # noqa: E402

from uav_nav.camera import CameraModel  # noqa: E402
from uav_nav.frames import (P_NED_ENU, body_flu_to_ned, level_camera_matrix,  # noqa: E402
                            ned_to_body_flu, ned_to_enu, quat_to_rot, tilt_angle, yaw_from_rot_ned)
from uav_nav.metrics import EpisodeTracker  # noqa: E402
from uav_nav.observation import ActionMapper, ObservationBuilder  # noqa: E402
from uav_nav.planners import carrot_point  # noqa: E402
from uav_nav.pointcloud import cloud_to_xyz  # noqa: E402
from uav_nav.runtime import load_cfg_for, load_policy  # noqa: E402

QOS_PX4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
QOS_LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

ARMED = getattr(VehicleStatus, "ARMING_STATE_ARMED", 2)
NAV_OFFBOARD = getattr(VehicleStatus, "NAVIGATION_STATE_OFFBOARD", 14)


class RLNavigator(Node):
    def __init__(self, args):
        super().__init__("rl_navigator", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, not args.wall_time)])
        self.args = args
        self.cfg = load_cfg_for(args.model, args.config)
        c = self.cfg
        rc = c["ros"]
        self.rc = rc
        self.spawn = np.array(args.spawn if args.spawn else rc["spawn_gz"], dtype=float)
        self.cam = CameraModel(c["camera"])
        self.cam_pitch = math.radians(c["camera"].get("pitch_deg", 0.0))
        self.obs_builder = ObservationBuilder(c)
        self.amap = ActionMapper(c["drone"])
        self.dt = float(c["env"]["dt"])
        self.z_min, self.z_max = float(c["env"]["z_min"]), float(c["env"]["z_max"])
        self.goal_radius = float(c["env"]["goal_radius"])
        self.max_time = args.max_time or c["env"]["max_steps"] * self.dt
        self.radius = float(c["drone"]["radius"])
        self.takeoff_h = args.height or rc["takeoff_height"]
        self.safety = rc["safety_layer"] and not args.no_safety

        self.get_logger().info(f"Политика: {args.model}")
        self.policy = load_policy(args.model, c, device="cpu")

        # ---- сцена (для случайных целей и метрик); без неё — только --goal
        self.geo = None
        if args.scene:
            from uav_nav.geometry import SceneGeometry
            from uav_nav.scene import Scene
            self.geo = SceneGeometry(Scene.load(args.scene))
            self.get_logger().info(f"Сцена: {args.scene} ({len(self.geo.dynamic)} динамических)")
            # эталон кратчайшего пути для SPL (A* по статической карте мира)
            from uav_nav.planners import GridAStarPlanner
            self.ref_planner = GridAStarPlanner.from_scene(self.geo, res=0.5, inflate=self.radius + 0.3,
                                                           z_max=self.z_max)
        self.rng = np.random.default_rng(args.seed)
        self.goals_fixed = [np.array(g, dtype=float) for g in (args.goal or [])]
        self.n_episodes = len(self.goals_fixed) if self.goals_fixed else args.episodes
        if self.n_episodes == 0:
            raise SystemExit("нужно --goal X Y Z или --scene + --episodes N")

        # ---- состояние
        self.pos_msg = None
        self.att_q = None
        self.status = None
        self.depth = None
        self.depth_stamp = -1.0
        self.raw_front_min = np.inf
        self.path = None
        self.path_stamp = -1.0
        self.state = "WAIT_PX4"
        self.state_t0 = None
        self.last_cmd_t = -1.0
        self.v_ned_cmd = np.zeros(3)
        self.yawspeed_cmd = 0.0
        self.prev_action = np.zeros(4)
        self.hold_pos = None
        self.hold_yaw = 0.0
        self.tick = 0
        self.episode = 0
        self.goal_enu = None
        self.ep_t0 = None
        self.tracker = EpisodeTracker(self.dt, self.radius, self.goal_radius)
        self.results = []
        self.safety_events = 0
        self.log_dir = args.log_dir
        if self.log_dir:
            os.makedirs(os.path.join(self.log_dir, "trajectories"), exist_ok=True)

        # ---- ROS
        self.pub_ocm = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
        self.pub_traj = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", 10)
        self.pub_goal = self.create_publisher(PoseStamped, "/uav/goal", QOS_LATCHED)
        self.pub_depth = self.create_publisher(Image, "/uav/policy_depth", 5)
        self.create_subscription(VehicleLocalPosition, rc["topic_local_position"], self._on_pos, QOS_PX4)
        self.create_subscription(VehicleAttitude, rc["topic_attitude"], self._on_att, QOS_PX4)
        self.create_subscription(VehicleStatus, rc["topic_status"], self._on_status, QOS_PX4)
        self.create_subscription(PointCloud2, rc["topic_cloud"], self._on_cloud, qos_profile_sensor_data)
        self.create_subscription(Path, rc["topic_global_path"], self._on_path, 1)
        self.timer = self.create_timer(0.02, self._loop)          # 50 Гц
        self.wall_start = time.time()
        self.get_logger().info(
            f"Готов. Эпизодов: {self.n_episodes}, safety_layer={self.safety}, спавн (мир): {self.spawn.tolist()}")

    # ================================================================ подписки
    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pos(self, msg):
        self.pos_msg = msg

    def _on_att(self, msg):
        self.att_q = np.array([msg.q[0], msg.q[1], msg.q[2], msg.q[3]], dtype=float)

    def _on_status(self, msg):
        self.status = msg

    def _on_path(self, msg: Path):
        if len(msg.poses) >= 2:
            self.path = np.array([[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses])
            self.path_stamp = self.now_s()

    def _on_cloud(self, msg: PointCloud2):
        if self.att_q is None:
            return
        pts = cloud_to_xyz(msg)
        if self.args.cloud_stride > 1:
            pts = pts[::self.args.cloud_stride]
        # безопасность: минимум «сырой» глубины в центральном конусе (до компенсации)
        if len(pts):
            front = pts[(pts[:, 0] > 0.05) & (np.abs(pts[:, 1]) < 0.6) & (np.abs(pts[:, 2]) < 0.4)]
            self.raw_front_min = float(front[:, 0].min()) if len(front) else np.inf
        R = quat_to_rot(self.att_q)
        M = level_camera_matrix(R, self.cam_pitch)
        depth = self.cam.project_points(pts @ M.T)
        covered = self.cam.coverage_mask(M, self.rc.get("real_hfov_deg", 73.0), self.rc.get("real_vfov_deg", 58.0))
        self.depth = self.cam.fill_uncovered(depth, covered)
        self.depth_stamp = self.now_s()

    # ================================================================ PX4 команды
    def _us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def _send_cmd(self, command, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.command, m.param1, m.param2 = command, float(p1), float(p2)
        m.target_system = m.target_component = m.source_system = m.source_component = 1
        m.from_external = True
        m.timestamp = self._us()
        self.pub_cmd.publish(m)

    def _publish_ocm(self, velocity: bool):
        m = OffboardControlMode()
        m.position = not velocity
        m.velocity = velocity
        m.acceleration = m.attitude = m.body_rate = False
        m.timestamp = self._us()
        self.pub_ocm.publish(m)

    def _publish_position(self, p_ned, yaw):
        self._publish_ocm(velocity=False)
        m = TrajectorySetpoint()
        m.position = [float(v) for v in p_ned]
        m.velocity = [math.nan] * 3
        m.acceleration = [math.nan] * 3
        m.yaw = float(yaw)
        m.yawspeed = math.nan
        m.timestamp = self._us()
        self.pub_traj.publish(m)

    def _publish_velocity(self, v_ned, yawspeed):
        self._publish_ocm(velocity=True)
        m = TrajectorySetpoint()
        m.position = [math.nan] * 3
        m.velocity = [float(v) for v in v_ned]
        m.acceleration = [math.nan] * 3
        m.yaw = math.nan
        m.yawspeed = float(yawspeed)
        m.timestamp = self._us()
        self.pub_traj.publish(m)

    # ================================================================ геттеры
    def p_ned(self):
        m = self.pos_msg
        return np.array([m.x, m.y, m.z], dtype=float)

    def v_ned(self):
        m = self.pos_msg
        return np.array([m.vx, m.vy, m.vz], dtype=float)

    def yaw_ned(self):
        return yaw_from_rot_ned(quat_to_rot(self.att_q))

    def p_enu(self):
        return ned_to_enu(self.p_ned(), self.spawn)

    def _set_state(self, s):
        self.state = s
        self.state_t0 = self.now_s()
        self.get_logger().info(f"→ {s}")

    # ================================================================ эпизоды
    def _next_goal(self):
        if self.goals_fixed:
            return self.goals_fixed[self.episode]
        from uav_nav.worldgen import sample_free_point
        e = self.cfg["env"]
        g = sample_free_point(self.rng, self.geo, self.cfg, e["goal_z"], e["start_clearance"],
                              others=self.p_enu(), min_dist=e["goal_dist"][0], max_dist=e["goal_dist"][1])
        if g is None:
            g = sample_free_point(self.rng, self.geo, self.cfg, e["goal_z"], 1.0)
        return g

    def _start_episode(self):
        self.goal_enu = np.asarray(self._next_goal(), dtype=float)
        self.ref_length = None
        if self.geo is not None:
            from uav_nav.planners import path_length
            ref = self.ref_planner.plan(self.p_enu(), self.goal_enu)
            self.ref_length = path_length(ref) if ref is not None else None
        self.ep_t0 = self.now_s()
        self.obs_builder.reset()
        self.prev_action = np.zeros(4)
        self.tracker.reset(self.p_enu(), self.goal_enu)
        self.ep_safety = 0
        gm = PoseStamped()
        gm.header.frame_id = "map"
        gm.header.stamp = self.get_clock().now().to_msg()
        gm.pose.position.x, gm.pose.position.y, gm.pose.position.z = (float(v) for v in self.goal_enu)
        gm.pose.orientation.w = 1.0
        self.pub_goal.publish(gm)
        self.path = None
        self.get_logger().info(
            f"Эпизод {self.episode + 1}/{self.n_episodes}: цель (мир) {np.round(self.goal_enu, 2).tolist()}, "
            f"дальность {np.linalg.norm(self.goal_enu - self.p_enu()):.1f} м")
        self._set_state("NAVIGATE")

    def _end_episode(self, outcome):
        m = self.tracker.summary(outcome, self.ref_length)
        m.update({"episode": self.episode, "goal_x": self.goal_enu[0], "goal_y": self.goal_enu[1],
                  "goal_z": self.goal_enu[2], "safety_interventions": self.ep_safety})
        self.results.append(m)
        self.get_logger().info(
            f"Эпизод {self.episode + 1}: {outcome.upper()} — {m['time_s']:.1f} с, путь {m['path_length_m']:.1f} м "
            f"(×{m['path_ratio']:.2f}), мин. зазор {m['min_clearance_m']:.2f} м")
        if self.log_dir:
            np.savez(os.path.join(self.log_dir, "trajectories", f"ep{self.episode:03d}.npz"),
                     traj=np.array(self.tracker.positions), start=self.tracker.start, goal=self.goal_enu,
                     outcome=outcome)
            self._save_results()
        self.episode += 1
        self.v_ned_cmd = np.zeros(3)
        self.yawspeed_cmd = 0.0
        self.hold_pos = self.p_ned()
        if outcome == "collision":
            self.hold_pos = self._backoff_point()
        self.hold_yaw = self.yaw_ned()
        self._set_state("HOLD")

    def _backoff_point(self):
        """Точка отхода после столкновения: назад против последней скорости и/или вверх,
        первая, где зазор до препятствий ≥ 0.8 м (по карте мира, если она есть)."""
        p = self.p_ned()
        v = self.v_ned()
        n = float(np.linalg.norm(v[:2]))
        back = -v[:2] / n if n > 0.1 else np.zeros(2)
        cands = []
        for k in (1.0, 1.5, 2.0, 2.5, 3.0):
            for up in (0.0, 0.7, -0.5):
                q = p.copy()
                q[:2] += k * back
                q[2] -= up                                    # NED: минус = вверх
                cands.append(q)
        if self.geo is None:
            return cands[0]
        best, best_d = cands[0], -np.inf
        for q in cands:
            q_enu = ned_to_enu(q, self.spawn)
            if not (self.z_min + 0.5 < q_enu[2] < self.z_max - 0.5):
                continue
            d = float(self.geo.sdf(q_enu[None], t=self.now_s(), include_ground=False)[0]) - self.radius
            if d >= 0.8:
                return q
            if d > best_d:
                best, best_d = q, d
        return best

    def _save_results(self):
        import csv
        if not self.results:
            return
        keys = list(self.results[0].keys())
        with open(os.path.join(self.log_dir, "episodes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.results)
        from uav_nav.evaluation import format_summary, summarize
        s = summarize(self.results)
        s.update({"model": self.args.model, "scene": self.args.scene, "seed": self.args.seed,
                  "safety_layer": self.safety,
                  "safety_interventions": int(sum(r["safety_interventions"] for r in self.results))})
        with open(os.path.join(self.log_dir, "summary.json"), "w") as f:
            json.dump(s, f, indent=1, default=float, ensure_ascii=False)
        with open(os.path.join(self.log_dir, "summary.md"), "w") as f:
            f.write(format_summary(s, f"Gazebo: {os.path.basename(str(self.args.model))}") + "\n")

    # ================================================================ главный цикл 50 Гц
    def _loop(self):
        self.tick += 1
        if self.pos_msg is None or self.att_q is None:
            if self.tick % 150 == 0:
                self.get_logger().warn("Жду данных PX4 (vehicle_local_position / vehicle_attitude)… "
                                       "MicroXRCEAgent запущен?")
            return
        if self.args.wall_time is False and self.now_s() == 0.0:
            if self.tick % 150 == 0:
                self.get_logger().warn("Время симуляции = 0: мост /clock не запущен?")
            return
        st = self.state
        now = self.now_s()
        if self.state_t0 is None:
            self.state_t0 = now
        p = self.p_ned()
        yaw = self.yaw_ned()

        if st == "WAIT_PX4":
            self.home_xy = p[:2].copy()
            self._set_state("PREFLIGHT")
            return

        if st == "PREFLIGHT":
            target = np.array([self.home_xy[0], self.home_xy[1], -self.takeoff_h])
            self._publish_position(target, yaw)
            armed = self.status is not None and self.status.arming_state == ARMED
            offb = self.status is not None and self.status.nav_state == NAV_OFFBOARD
            if now - self.state_t0 > 1.0 and self.tick % 50 == 0 and not (armed and offb):
                self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self.get_logger().info("Запрос OFFBOARD + ARM")
            if armed and offb:
                self._set_state("TAKEOFF")
            return

        if st == "TAKEOFF":
            target = np.array([self.home_xy[0], self.home_xy[1], -self.takeoff_h])
            self._publish_position(target, yaw)
            if abs(p[2] - target[2]) < 0.25 and np.linalg.norm(self.v_ned()) < 0.4:
                self._start_episode()
            return

        if st == "HOLD":
            self._publish_position(self.hold_pos, self.hold_yaw)
            if now - self.state_t0 > self.args.hold_time:
                if self.episode < self.n_episodes:
                    self._start_episode()
                else:
                    self._finish()
            return

        if st == "DONE":
            self._publish_position(self.hold_pos, self.hold_yaw)
            return

        if st == "NAVIGATE":
            if self.tick % int(round(self.dt / 0.02)) == 0:
                self._policy_step(now)
                if self.state != "NAVIGATE":
                    return
            self._publish_velocity(self.v_ned_cmd, self.yawspeed_cmd)

    # ================================================================ шаг политики 10 Гц
    def _policy_step(self, now):
        p_enu = self.p_enu()
        R = quat_to_rot(self.att_q)
        yaw = yaw_from_rot_ned(R)
        t_ep = now - self.ep_t0

        # --- исходы эпизода
        clearance = math.nan
        if self.geo is not None:
            clearance = float(self.geo.sdf(p_enu[None], t=now, include_ground=False)[0])
        if tilt_angle(R) > 1.0:
            self.get_logger().error("Крен/тангаж > 57° — дрон, вероятно, перевернулся. Остановка.")
            self._end_episode("collision")
            self._finish(abort=True)
            return
        if (self.geo is not None and clearance < self.radius) or p_enu[2] < self.z_min - 0.15:
            self._end_episode("collision")
            return
        if np.linalg.norm(self.goal_enu - p_enu) < self.goal_radius:
            self._end_episode("success")
            return
        if t_ep > self.max_time:
            self._end_episode("timeout")
            return

        # --- свежесть глубины
        if self.depth is None or now - self.depth_stamp > self.rc["depth_timeout"]:
            self.v_ned_cmd = np.zeros(3)
            self.yawspeed_cmd = 0.0
            if int(t_ep * 10) % 20 == 0:
                self.get_logger().warn("Нет свежего облака точек — зависание")
            return

        # --- цель политики: «морковка» на глобальном пути или конечная цель
        target = self.goal_enu
        if self.path is not None and now - self.path_stamp < self.rc["path_timeout"]:
            target = carrot_point(self.path, p_enu, self.rc["path_lookahead"])
        goal_flu = ned_to_body_flu(P_NED_ENU @ (target - p_enu), yaw)
        vel_flu = ned_to_body_flu(self.v_ned(), yaw)
        obs = self.obs_builder.build(self.depth, goal_flu, vel_flu, p_enu[2], self.prev_action)
        action, _ = self.policy.predict(obs, deterministic=True)
        action = np.clip(np.asarray(action, dtype=float).reshape(-1)[:4], -1, 1)
        cmd = self.amap.to_command(action)

        # --- слой безопасности (не входит в политику; отключается --no-safety)
        if self.safety:
            fired = False
            if p_enu[2] < self.z_min + 0.3 and cmd[2] < 0.3:
                cmd[2], fired = 0.3, True
            if p_enu[2] > self.z_max - 0.3 and cmd[2] > -0.2:
                cmd[2], fired = -0.2, True
            if self.raw_front_min < self.rc["brake_distance"] and cmd[0] > 0:
                cmd[0], fired = 0.0, True
            if fired:
                self.safety_events += 1
                self.ep_safety += 1

        self.v_ned_cmd = body_flu_to_ned(cmd[:3], yaw)
        self.yawspeed_cmd = -cmd[3]                 # FLU (против часовой) → NED (по часовой)
        self.prev_action = action
        self.tracker.step(p_enu, P_NED_ENU @ self.v_ned(), action, clearance)
        self._publish_depth_image()

    def _publish_depth_image(self):
        img = (np.clip(self.depth / self.cam.max_range, 0, 1) * 255).astype(np.uint8)
        m = Image()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "camera_link"
        m.height, m.width = img.shape
        m.encoding = "mono8"
        m.step = m.width
        m.data = img.tobytes()
        self.pub_depth.publish(m)

    def _finish(self, abort=False):
        if self.log_dir:
            self._save_results()
        if self.results:
            from uav_nav.evaluation import format_summary, summarize
            self.get_logger().info("\n" + format_summary(summarize(self.results), "Итог в Gazebo"))
        if self.args.land or abort:
            self._send_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.get_logger().info("Посадка")
        self.hold_pos = self.p_ned()
        self.hold_yaw = self.yaw_ned()
        self._set_state("DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="путь к .zip модели или 'reactive'")
    ap.add_argument("--config", default=None, help="по умолчанию — config.yaml из каталога запуска модели")
    ap.add_argument("--goal", nargs=3, type=float, action="append", metavar=("X", "Y", "Z"),
                    help="цель в мире Gazebo (ENU), можно несколько раз")
    ap.add_argument("--scene", default=None, help="JSON мира (случайные цели + метрики столкновений)")
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spawn", nargs=3, type=float, default=None, help="спавн в мире Gazebo (по умолчанию из конфига)")
    ap.add_argument("--height", type=float, default=None, help="высота взлёта, м")
    ap.add_argument("--max-time", type=float, default=None, help="лимит эпизода, с")
    ap.add_argument("--hold-time", type=float, default=2.0)
    ap.add_argument("--cloud-stride", type=int, default=1, help="прореживание облака (ускорение)")
    ap.add_argument("--no-safety", action="store_true", help="отключить слой безопасности (чистая политика)")
    ap.add_argument("--land", action="store_true", help="сесть после последнего эпизода")
    ap.add_argument("--wall-time", action="store_true", help="не использовать /clock симуляции")
    ap.add_argument("--log-dir", default=None)
    args, ros_args = ap.parse_known_args()

    rclpy.init(args=ros_args)
    node = RLNavigator(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.log_dir and node.results:
            node._save_results()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
