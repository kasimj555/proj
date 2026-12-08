"""Упрощённая модель отработки скоростных уставок контроллером PX4.

Политика выдаёт команду скорости в связанной с курсом системе FLU
(v_forward, v_left, v_up, yaw_rate) — ровно то, что ROS-нода отправляет в PX4
через TrajectorySetpoint (velocity + yawspeed). Контроллер PX4 отрабатывает её
с ограничением ускорения и инерцией; здесь это апериодическое звено первого
порядка с насыщением ускорения + задержка команды. Параметры случайны в каждом
эпизоде (domain randomization), чтобы политика не привязалась к одной динамике.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class DroneDynamics:
    def __init__(self, drone_cfg: dict):
        self.cfg = drone_cfg
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.yaw = 0.0
        self.yaw_rate = 0.0
        self._cmd_queue: deque = deque()
        self.randomize(np.random.default_rng(0), nominal=True)

    def randomize(self, rng: np.random.Generator, nominal: bool = False):
        c = self.cfg

        def pick(rng_pair):
            lo, hi = rng_pair
            return 0.5 * (lo + hi) if nominal else float(rng.uniform(lo, hi))

        self.tau_xy = pick(c["tau_xy"])
        self.tau_z = pick(c["tau_z"])
        self.tau_yaw = pick(c["tau_yaw"])
        self.acc_xy = pick(c["acc_xy"])
        self.acc_z = pick(c["acc_z"])
        lat = c["latency_steps"]
        self.latency = int(lat[0]) if nominal else int(rng.integers(lat[0], lat[1] + 1))
        if nominal:
            self.wind = np.zeros(3)
        else:
            ang = rng.uniform(-math.pi, math.pi)
            mag = rng.uniform(0.0, c.get("wind_max", 0.0))
            self.wind = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0])

    def reset(self, pos, yaw: float):
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros(3)
        self.yaw = float(yaw)
        self.yaw_rate = 0.0
        self._cmd_queue = deque([np.zeros(4)] * self.latency)

    def push_command(self, cmd_flu: np.ndarray) -> np.ndarray:
        """Ставит команду в очередь задержки, возвращает ту, что исполняется сейчас."""
        self._cmd_queue.append(np.asarray(cmd_flu, dtype=np.float64))
        return self._cmd_queue.popleft()

    def step(self, cmd_flu: np.ndarray, dt: float):
        """Один подшаг интегрирования. cmd_flu = (v_fwd, v_left, v_up, yaw_rate)."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        v_cmd = np.array([
            cy * cmd_flu[0] - sy * cmd_flu[1],
            sy * cmd_flu[0] + cy * cmd_flu[1],
            cmd_flu[2],
        ])
        a = np.empty(3)
        a[:2] = (v_cmd[:2] - self.vel[:2]) / self.tau_xy
        n = float(np.hypot(a[0], a[1]))
        if n > self.acc_xy:
            a[:2] *= self.acc_xy / n
        a[2] = float(np.clip((v_cmd[2] - self.vel[2]) / self.tau_z, -self.acc_z, self.acc_z))
        self.vel += a * dt
        self.pos += (self.vel + self.wind) * dt
        self.yaw_rate += (cmd_flu[3] - self.yaw_rate) / self.tau_yaw * dt
        self.yaw = (self.yaw + self.yaw_rate * dt + math.pi) % (2 * math.pi) - math.pi
        return a
