"""Классический реактивный алгоритм — базовая линия для сравнения с RL в статье.

Это развитие прежнего uav_navigator.py (сетка свободных ячеек по облаку точек),
переписанное на то же наблюдение, что получает RL-политика, чтобы сравнение было
честным: одинаковый датчик, одинаковые ограничения скорости, одинаковые сцены.

Алгоритм (VFH-подобный выбор направления в изображении глубины):
 1. Каждый пиксель — кандидат-направление (азимут/угол места).
 2. «Раздуваем» препятствия: пиксель p заблокирован пикселем q, если угол между
    ними меньше atan(r_safe / d_q); эффективная глубина D(p) = min таких d_q.
 3. Свободные направления: D(p) > safe_dist.
 4. Выбираем свободное направление, ближайшее по углу к направлению на цель.
 5. Курс поворачиваем на выбранный азимут, вертикальная скорость — по углу места,
    скорость вперёд — по свободной дальности. Если свободных нет — тормоз и разворот.
"""
from __future__ import annotations

import math

import numpy as np

from .camera import CameraModel
from .observation import ActionMapper


DEFAULT_PARAMS = dict(safe_dist=2.5, inflate=0.8, k_yaw=1.8, k_up=1.5, speed_scale=1.0,
                      blocked_climb=0.3)


class ReactiveDepthPolicy:
    """Параметры берутся из раздела reactive конфига (его пишет scripts/tune_reactive.py),
    затем из аргументов-переопределений, иначе — DEFAULT_PARAMS."""

    def __init__(self, cfg: dict, **overrides):
        p = dict(DEFAULT_PARAMS)
        p.update(cfg.get("reactive", {}) or {})
        p.update({k: v for k, v in overrides.items() if v is not None})
        self.params = p
        self.cam = CameraModel(cfg["camera"])
        self.amap = ActionMapper(cfg["drone"])
        self.dcfg = cfg["drone"]
        self.env_cfg = cfg["env"]
        self.safe = float(p["safe_dist"])
        self.inflate = float(p["inflate"])
        self.k_yaw, self.k_up = float(p["k_yaw"]), float(p["k_up"])
        self.speed_scale = float(p["speed_scale"])
        self.blocked_climb = float(p["blocked_climb"])
        W, H = self.cam.W, self.cam.H
        u = (np.arange(W) + 0.5 - W / 2) / self.cam.fx
        v = (np.arange(H) + 0.5 - H / 2) / self.cam.fy
        uu, vv = np.meshgrid(u, v)
        self.az = np.arctan(uu).ravel()            # вправо > 0
        self.el = np.arctan(-vv).ravel()           # вверх > 0
        d = self.cam.dirs_cam
        self.ang = np.arccos(np.clip(d @ d.T, -1.0, 1.0))  # (N,N) углы между пикселями

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        """Интерфейс как у SB3: возвращает (action, state). Поддерживает батч из VecEnv."""
        depth = obs["depth"]
        st = obs["state"]
        if depth.ndim == 4:
            acts = np.stack([self._act(depth[i], st[i]) for i in range(depth.shape[0])])
            return acts.astype(np.float32), None
        return self._act(depth, st).astype(np.float32), None

    def _height(self, state):
        return state[7] * (self.env_cfg["z_max"] - self.env_cfg["z_min"]) + self.env_cfg["z_min"]

    def _finish(self, cmd, height):
        """Ограничение высоты — во ВСЕХ ветках (раньше его не было в ветке «всё занято»,
        и алгоритм, застревая, уходил вверх сквозь потолок)."""
        if height > self.env_cfg["z_max"] - 0.7:
            cmd[2] = min(cmd[2], -0.3)
        elif height > self.env_cfg["z_max"] - 1.2:
            cmd[2] = min(cmd[2], 0.0)
        if height < self.env_cfg["z_min"] + 0.6:
            cmd[2] = max(cmd[2], 0.3)
        return self.amap.from_command(cmd)

    def _act(self, depth_stack, state):
        d = depth_stack[-1].ravel() * self.cam.max_range
        # эффективная глубина с учётом радиуса дрона
        thr = np.arctan(self.inflate / np.maximum(d, 0.05))          # (N,)
        blocked = self.ang < thr[None, :]                             # p заблокирован q
        D = np.where(blocked, d[None, :], np.inf).min(axis=1)
        g = state[0:3]
        g_az = math.atan2(-g[1], g[0])                                # вправо > 0
        g_el = math.atan2(g[2], math.hypot(g[0], g[1]))
        height = self._height(state)
        free = D > self.safe
        # не выбирать направления, уводящие под землю/под потолок
        if height < 1.0:
            free &= self.el > -0.05
        if height > self.env_cfg["z_max"] - 1.2:
            free &= self.el < 0.05
        v_max = self.dcfg["v_forward"][1] * self.speed_scale
        half_h = self.cam.hfov / 2
        if abs(g_az) > half_h + 0.2:
            # цель вне поля зрения — разворот на месте, медленно вперёд если свободно
            front = D.reshape(self.cam.H, self.cam.W)[:, self.cam.W // 3: 2 * self.cam.W // 3].min()
            cmd = np.array([0.5 if front > self.safe else 0.0, 0.0, 0.0,
                            -math.copysign(self.dcfg["yaw_rate"], g_az)])
            return self._finish(cmd, height)
        if not free.any():
            cmd = np.array([-0.4, 0.0, self.blocked_climb,
                            -math.copysign(0.8 * self.dcfg["yaw_rate"], g_az or 1.0)])
            return self._finish(cmd, height)
        cost = np.hypot(self.az - np.clip(g_az, -half_h, half_h), self.el - g_el)
        cost = np.where(free, cost, np.inf)
        i = int(np.argmin(cost))
        az, el = self.az[i], self.el[i]
        speed = v_max * float(np.clip((min(D[i], self.cam.max_range) - self.safe) / 3.0, 0.25, 1.0))
        speed *= max(0.3, math.cos(az))
        dist = state[3] * self.env_cfg["goal_dist_norm"]
        speed = min(speed, max(0.6, dist))
        cmd = np.array([
            speed,
            0.0,
            float(np.clip(self.k_up * speed * math.tan(el), -self.dcfg["v_vertical"], self.dcfg["v_vertical"])),
            float(np.clip(-self.k_yaw * az, -self.dcfg["yaw_rate"], self.dcfg["yaw_rate"])),
        ])
        return self._finish(cmd, height)
