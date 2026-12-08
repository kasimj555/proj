"""Gymnasium-среда: полёт к случайной цели среди неизвестных препятствий.

Эпизод:
  1. Случайные старт и цель (8…26 м, растёт с куррикулумом), случайный начальный курс.
  2. Новая процедурная сцена вокруг отрезка старт→цель (или фиксированная сцена из JSON).
  3. Случайные параметры динамики, задержки, ветра и шума датчика.
  4. Политика 10 Гц выдаёт скорость; динамика и столкновения считаются 50 Гц.
  5. Конец: цель (<1 м), столкновение, выход за потолок или 60 с.

Награда (веса в конфиге, раздел reward):
  progress·Δ(дальность до цели) + step
  + clearance·(1 − зазор/clearance_dist), если зазор < clearance_dist
  + action_rate·‖a_t − a_{t−1}‖²  + heading·(движение туда, куда не смотрит камера)
  + success | collision | out_of_bounds  (терминальные)
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .camera import CameraModel
from .config import load_config
from .dynamics import DroneDynamics
from .geometry import SceneGeometry
from .metrics import EpisodeTracker
from .observation import ActionMapper, ObservationBuilder
from .planners import GridAStarPlanner, carrot_point, path_length
from .scene import Scene
from .worldgen import generate_scene, sample_free_point


class UAVNavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict | None = None, difficulty: float | None = None,
                 scene_path: str | None = None, planner: str = "direct",
                 compute_ref: bool = False, randomize: bool = True, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or load_config()
        c = self.cfg
        self.cam = CameraModel(c["camera"])
        self.obs_builder = ObservationBuilder(c)
        self.amap = ActionMapper(c["drone"])
        self.dyn = DroneDynamics(c["drone"])
        self.observation_space = self.obs_builder.observation_space
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)

        e = c["env"]
        self.dt = float(e["dt"])
        self.substeps = int(e["substeps"])
        self.max_steps = int(e["max_steps"])
        self.radius = float(c["drone"]["radius"])
        self.z_min, self.z_max = float(e["z_min"]), float(e["z_max"])
        self.rw = c["reward"]
        self.difficulty = float(c["curriculum"]["start"] if difficulty is None else difficulty)
        self.fixed_scene = Scene.load(scene_path) if scene_path else None
        self.fixed_geo = SceneGeometry(self.fixed_scene) if self.fixed_scene else None
        self._fixed_planner = None
        self.planner_mode = planner
        self.compute_ref = compute_ref
        self.randomize = randomize
        self.tracker = EpisodeTracker(self.dt, self.radius, float(e["goal_radius"]))
        self.geo: SceneGeometry | None = None
        self.path = None
        self.lookahead = float(c["ros"]["path_lookahead"])
        self.record = False
        if seed is not None:
            self.reset(seed=seed)

    # ------------------------------------------------------------- куррикулум
    def set_difficulty(self, d: float):
        self.difficulty = float(np.clip(d, 0.0, 1.0))

    def get_difficulty(self) -> float:
        return self.difficulty

    def set_record(self, flag: bool):
        """Включает возврат траектории и сцены в info в конце эпизода (для рисунков)."""
        self.record = bool(flag)

    # ------------------------------------------------------------- reset
    def _sample_start_goal_empty(self, rng):
        e = self.cfg["env"]
        half = e["arena"] / 2.0 - 2.0
        lo, hi = e["goal_dist"]
        hi_d = lo + 6.0 + (hi - lo - 6.0) * self.difficulty
        for _ in range(200):
            s = np.array([rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(*e["start_z"])])
            r = rng.uniform(lo, hi_d)
            a = rng.uniform(-math.pi, math.pi)
            g = np.array([s[0] + r * math.cos(a), s[1] + r * math.sin(a), rng.uniform(*e["goal_z"])])
            if abs(g[0]) < half and abs(g[1]) < half:
                return s, g
        return np.array([-8.0, 0.0, 2.0]), np.array([8.0, 0.0, 2.0])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        if "difficulty" in options:
            self.set_difficulty(options["difficulty"])
        e = self.cfg["env"]
        clear = e["start_clearance"]

        if self.fixed_scene is not None:
            self.geo = self.fixed_geo
            start = options.get("start")
            goal = options.get("goal")
            if start is None:
                start = sample_free_point(rng, self.geo, self.cfg, e["start_z"], clear)
            if goal is None:
                lo, hi = e["goal_dist"]
                goal = sample_free_point(rng, self.geo, self.cfg, e["goal_z"], clear,
                                         others=start, min_dist=lo, max_dist=hi)
            if start is None or goal is None:
                raise RuntimeError("не удалось выбрать свободные старт/цель в фиксированной сцене")
            start, goal = np.asarray(start, float), np.asarray(goal, float)
        else:
            start, goal = self._sample_start_goal_empty(rng)
            scene = generate_scene(rng, self.difficulty, self.cfg, start=start, goal=goal)
            self.geo = SceneGeometry(scene)

        self.start, self.goal = start, goal
        self.t = float(rng.uniform(0.0, 200.0))           # фаза динамических препятствий
        to_goal = math.atan2(goal[1] - start[1], goal[0] - start[0])
        yaw0 = to_goal + rng.normal(0.0, 0.5) if rng.random() < 0.5 else rng.uniform(-math.pi, math.pi)
        if self.randomize:
            self.dyn.randomize(rng)
        else:
            self.dyn.randomize(rng, nominal=True)
        self.dyn.reset(start, yaw0)

        # глобальный планировщик (точка расширения): по умолчанию прямая на цель
        self.path = None
        ref = None
        if self.planner_mode == "astar" or self.compute_ref:
            pl = self._astar_for_current_scene()
            p = pl.plan(start, goal)
            if p is not None:
                ref = path_length(p)
                if self.planner_mode == "astar":
                    self.path = p
        self.ref_length = ref

        self.prev_action = np.zeros(4)
        self.steps = 0
        self.obs_builder.reset()
        self.tracker.reset(start, goal)
        self.prev_dist = float(np.linalg.norm(goal - start))
        obs = self._observe()
        return obs, {"start": start.copy(), "goal": goal.copy()}

    def _astar_for_current_scene(self) -> GridAStarPlanner:
        if self.fixed_scene is not None:
            if self._fixed_planner is None:
                self._fixed_planner = GridAStarPlanner.from_scene(
                    self.fixed_geo, res=0.5, inflate=self.radius + 0.3, z_max=self.z_max)
            return self._fixed_planner
        return GridAStarPlanner.from_scene(self.geo, res=0.5, inflate=self.radius + 0.3,
                                           z_max=self.z_max)

    # ------------------------------------------------------------- наблюдение
    def target(self) -> np.ndarray:
        if self.path is not None:
            return carrot_point(self.path, self.dyn.pos, self.lookahead)
        return self.goal

    def render_depth(self, pos=None, yaw=None, noise=True) -> np.ndarray:
        rng = self.np_random
        pos = self.dyn.pos if pos is None else pos
        yaw = self.dyn.yaw if yaw is None else yaw
        cc = self.cfg["camera"]
        tn = math.radians(cc["tilt_noise_deg"]) if (noise and self.randomize) else 0.0
        pitch, roll = (rng.normal(0.0, tn), rng.normal(0.0, tn)) if tn > 0 else (0.0, 0.0)
        dirs = self.cam.world_dirs(yaw, pitch, roll)
        ranges = self.geo.raycast(pos, dirs, t=self.t, max_range=self.cam.ray_range,
                                  forward=self.cam.last_axis, cos_half_fov=self.cam.cos_half_cone)
        depth = self.cam.ranges_to_depth(ranges)
        if noise and self.randomize:
            depth = depth * (1.0 + rng.normal(0.0, cc["noise_rel_std"], depth.shape))
            drop = rng.random(depth.shape) < cc["dropout"]
            depth[drop] = self.cam.max_range
        return np.clip(depth, 0.0, self.cam.max_range)

    def _observe(self):
        rng = self.np_random
        dc = self.cfg["drone"]
        n_p = dc["pos_noise"] if self.randomize else 0.0
        n_v = dc["vel_noise"] if self.randomize else 0.0
        pos = self.dyn.pos + rng.normal(0.0, n_p, 3)
        vel = self.dyn.vel + rng.normal(0.0, n_v, 3)
        c, s = math.cos(self.dyn.yaw), math.sin(self.dyn.yaw)
        g = self.target() - pos
        goal_flu = np.array([c * g[0] + s * g[1], -s * g[0] + c * g[1], g[2]])
        vel_flu = np.array([c * vel[0] + s * vel[1], -s * vel[0] + c * vel[1], vel[2]])
        depth = self.render_depth()
        self.last_depth = depth
        return self.obs_builder.build(depth, goal_flu, vel_flu, pos[2], self.prev_action)

    # ------------------------------------------------------------- шаг
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        cmd = self.amap.to_command(a)
        exec_cmd = self.dyn.push_command(cmd)
        sub_dt = self.dt / self.substeps
        outcome = None
        min_obs = np.inf
        for _ in range(self.substeps):
            self.dyn.step(exec_cmd, sub_dt)
            self.t += sub_dt
            p = self.dyn.pos
            d_obs = float(self.geo.sdf(p[None], t=self.t, include_ground=False)[0])
            min_obs = min(min_obs, d_obs)
            if d_obs < self.radius or p[2] < self.z_min:
                outcome = "collision"
                break
            if p[2] > self.z_max:
                outcome = "out_of_bounds"
                break
        self.steps += 1

        rw = self.rw
        dist = float(np.linalg.norm(self.goal - self.dyn.pos))
        r = rw["progress"] * (self.prev_dist - dist) + rw["step"]
        self.prev_dist = dist
        gap = min_obs - self.radius
        if gap < rw["clearance_dist"]:
            r += rw["clearance"] * (1.0 - max(gap, 0.0) / rw["clearance_dist"])
        r += rw["action_rate"] * float(np.sum((a - self.prev_action) ** 2))
        c, s = math.cos(self.dyn.yaw), math.sin(self.dyn.yaw)
        v = self.dyn.vel
        v_fwd, v_left = c * v[0] + s * v[1], -s * v[0] + c * v[1]
        r += rw["heading"] * (abs(v_left) + max(-v_fwd, 0.0))

        if outcome is None and dist < self.cfg["env"]["goal_radius"]:
            outcome = "success"
        terminated = outcome is not None
        truncated = (not terminated) and self.steps >= self.max_steps
        if outcome == "success":
            r += rw["success"]
        elif outcome == "collision":
            r += rw["collision"]
        elif outcome == "out_of_bounds":
            r += rw["out_of_bounds"]

        self.tracker.step(self.dyn.pos, self.dyn.vel, a, min_obs)
        self.prev_action = a
        obs = self._observe()
        info = {"is_success": outcome == "success", "outcome": outcome, "clearance": min_obs,
                "difficulty": self.difficulty}
        if terminated or truncated:
            info["episode_metrics"] = self.tracker.summary(outcome or "timeout", self.ref_length)
            info["episode_metrics"]["difficulty"] = self.difficulty
            if self.record:
                info["trajectory"] = np.array(self.tracker.positions)
                info["scene"] = self.geo.scene.to_dict()
                info["start"], info["goal"] = self.start.copy(), self.goal.copy()
                info["sim_t_end"] = self.t
                info["path"] = None if self.path is None else np.asarray(self.path)
        return obs, float(r), terminated, truncated, info
