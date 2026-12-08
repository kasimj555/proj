"""Наблюдение и действие — ЕДИНЫЙ код для симулятора обучения и ROS-ноды.

Если наблюдение в Gazebo хоть немного отличается по смыслу от обучающего
(другая нормировка, другая система координат, другой порядок компонент),
политика «ломается» без видимой причины. Поэтому оба места вызывают только
эти классы.

Наблюдение (dict):
  depth : (frame_stack, H, W) float32 ∈ [0,1] — нормированная глубина, последние кадры
  state : (12,) float32
     [0:3]  единичный вектор на цель в системе FLU, связанной с курсом
     [3]    дальность до цели / goal_dist_norm (обрезана до 1)
     [4:7]  скорость в FLU / (v_fwd_max, v_lat, v_vert)
     [7]    высота: (z − z_min) / (z_max − z_min)
     [8:12] предыдущее действие (в [-1,1])
Действие: a ∈ [-1,1]^4 → (v_forward, v_left, v_up, yaw_rate).
"""
from __future__ import annotations

from collections import deque

import numpy as np
from gymnasium import spaces

STATE_DIM = 12


class ActionMapper:
    def __init__(self, drone_cfg: dict):
        f_lo, f_hi = drone_cfg["v_forward"]
        self.lo = np.array([f_lo, -drone_cfg["v_lateral"], -drone_cfg["v_vertical"],
                            -drone_cfg["yaw_rate"]], dtype=np.float64)
        self.hi = np.array([f_hi, drone_cfg["v_lateral"], drone_cfg["v_vertical"],
                            drone_cfg["yaw_rate"]], dtype=np.float64)

    def to_command(self, a) -> np.ndarray:
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        return self.lo + (a + 1.0) * 0.5 * (self.hi - self.lo)

    def from_command(self, cmd) -> np.ndarray:
        cmd = np.clip(np.asarray(cmd, dtype=np.float64), self.lo, self.hi)
        return 2.0 * (cmd - self.lo) / (self.hi - self.lo) - 1.0


class ObservationBuilder:
    def __init__(self, cfg: dict):
        cam, env, drone = cfg["camera"], cfg["env"], cfg["drone"]
        self.H, self.W = int(cam["height"]), int(cam["width"])
        self.stack = int(cam["frame_stack"])
        self.max_range = float(cam["max_range"])
        self.goal_norm = float(env["goal_dist_norm"])
        self.z_min, self.z_max = float(env["z_min"]), float(env["z_max"])
        self.v_scale = np.array([drone["v_forward"][1], drone["v_lateral"], drone["v_vertical"]])
        self.frames: deque = deque(maxlen=self.stack)

    @property
    def observation_space(self) -> spaces.Dict:
        return spaces.Dict({
            "depth": spaces.Box(0.0, 1.0, (self.stack, self.H, self.W), np.float32),
            "state": spaces.Box(-5.0, 5.0, (STATE_DIM,), np.float32),
        })

    def reset(self):
        self.frames.clear()

    def normalize_depth(self, depth_m: np.ndarray) -> np.ndarray:
        d = np.nan_to_num(depth_m, nan=self.max_range, posinf=self.max_range, neginf=0.0)
        return np.clip(d / self.max_range, 0.0, 1.0).astype(np.float32)

    def push_depth(self, depth_m: np.ndarray):
        f = self.normalize_depth(depth_m)
        if not self.frames:
            for _ in range(self.stack):
                self.frames.append(f)
        else:
            self.frames.append(f)

    def state_vector(self, goal_rel_flu, vel_flu, height, last_action) -> np.ndarray:
        g = np.asarray(goal_rel_flu, dtype=np.float64)
        dist = float(np.linalg.norm(g))
        gdir = g / dist if dist > 1e-6 else np.zeros(3)
        s = np.empty(STATE_DIM, dtype=np.float32)
        s[0:3] = gdir
        s[3] = min(dist / self.goal_norm, 1.0)
        s[4:7] = np.clip(np.asarray(vel_flu) / self.v_scale, -2.0, 2.0)
        s[7] = np.clip((height - self.z_min) / (self.z_max - self.z_min), -1.0, 2.0)
        s[8:12] = np.clip(last_action, -1.0, 1.0)
        return s

    def build(self, depth_m, goal_rel_flu, vel_flu, height, last_action) -> dict:
        """depth_m — новый кадр (H,W) в метрах (или None — повторить последний)."""
        if depth_m is not None:
            self.push_depth(depth_m)
        elif not self.frames:
            self.push_depth(np.full((self.H, self.W), self.max_range))
        return {
            "depth": np.stack(list(self.frames), 0),
            "state": self.state_vector(goal_rel_flu, vel_flu, height, last_action),
        }
