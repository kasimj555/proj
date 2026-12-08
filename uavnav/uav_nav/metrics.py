"""Метрики эпизода для статьи — одинаково считаются в симуляторе и в Gazebo.

success / collision / timeout / out_of_bounds — исход эпизода
time_s            — время полёта
path_length_m     — длина фактической траектории
straight_m        — расстояние по прямой от старта до сферы цели (|цель−старт| − goal_radius)
path_ratio        — path_length / straight (≥1, чем ближе к 1, тем лучше)
ref_length_m      — длина опорного пути A* по карте (если посчитана)
spl               — Success weighted by Path Length (Anderson et al., 2018):
                    success · ref / max(path, ref)
mean_speed        — средняя скорость, м/с
min_clearance_m   — минимальный зазор до препятствий (поверхность−поверхность корпуса)
mean_clearance_m  — средний зазор
action_rate       — средняя ‖a_t − a_{t−1}‖ (гладкость управления)
mean_jerk         — средний модуль рывка, м/с³ (по скорости)
"""
from __future__ import annotations

import math

import numpy as np

OUTCOMES = ("success", "collision", "timeout", "out_of_bounds")


class EpisodeTracker:
    def __init__(self, dt: float, drone_radius: float, goal_radius: float = 1.0):
        self.dt = dt
        self.radius = drone_radius
        self.goal_radius = goal_radius
        self.reset(np.zeros(3), np.zeros(3))

    def reset(self, start, goal):
        self.start = np.asarray(start, dtype=float).copy()
        self.goal = np.asarray(goal, dtype=float).copy()
        self.positions = [self.start.copy()]
        self.velocities = []
        self.actions = []
        self.clearances = []
        self.steps = 0

    def step(self, pos, vel, action, clearance):
        self.positions.append(np.asarray(pos, dtype=float).copy())
        self.velocities.append(np.asarray(vel, dtype=float).copy())
        self.actions.append(np.asarray(action, dtype=float).copy())
        if clearance is not None and np.isfinite(clearance):
            self.clearances.append(float(clearance) - self.radius)
        self.steps += 1

    def summary(self, outcome: str, ref_length: float | None = None) -> dict:
        P = np.array(self.positions)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)
        L = float(seg.sum())
        straight = max(float(np.linalg.norm(self.goal - self.start)) - self.goal_radius, 1e-6)
        T = self.steps * self.dt
        succ = outcome == "success"
        out = {
            "outcome": outcome,
            "success": float(succ),
            "collision": float(outcome == "collision"),
            "timeout": float(outcome == "timeout"),
            "out_of_bounds": float(outcome == "out_of_bounds"),
            "time_s": T,
            "path_length_m": L,
            "straight_m": straight,
            "path_ratio": L / straight if straight > 1e-6 else math.nan,
            "mean_speed": L / T if T > 0 else 0.0,
            "min_clearance_m": float(np.min(self.clearances)) if self.clearances else math.nan,
            "mean_clearance_m": float(np.mean(self.clearances)) if self.clearances else math.nan,
        }
        if ref_length is not None and np.isfinite(ref_length):
            ref = max(float(ref_length) - self.goal_radius, 1e-6)   # эталон тоже до сферы цели
            out["ref_length_m"] = ref
            out["spl"] = ref / max(L, ref) if succ else 0.0
        else:
            out["ref_length_m"] = math.nan
            out["spl"] = math.nan
        A = np.array(self.actions)
        out["action_rate"] = float(np.linalg.norm(np.diff(A, axis=0), axis=1).mean()) if len(A) > 1 else 0.0
        V = np.array(self.velocities)
        if len(V) > 2:
            acc = np.diff(V, axis=0) / self.dt
            jerk = np.diff(acc, axis=0) / self.dt
            out["mean_jerk"] = float(np.linalg.norm(jerk, axis=1).mean())
        else:
            out["mean_jerk"] = 0.0
        return out
