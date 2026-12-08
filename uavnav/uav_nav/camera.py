"""Модель камеры глубины, общая для симулятора и реального облака точек.

Система камеры — FLU: x вперёд, y влево, z вверх (так приходит облако
/depth_camera/points из Gazebo: frame_id camera_link, X = глубина).
«Глубина» пикселя = планарная дальность по оси x (как в depth-image Gazebo).

Ключевая идея переноса sim→Gazebo: политика никогда не видит «сырой» кадр
датчика. И в симуляторе, и в ROS-ноде кадр строится в одной и той же
виртуальной камере (W×H, hfov, vfov): в симуляторе — трассировкой лучей,
в ROS — проекцией реального облака точек. Поэтому разрешение и FOV реальной
камеры (320×240, ~73°) не обязаны совпадать с тем, что видит сеть.
"""
from __future__ import annotations

import math

import numpy as np


class CameraModel:
    def __init__(self, cam_cfg: dict):
        self.W = int(cam_cfg["width"])
        self.H = int(cam_cfg["height"])
        self.hfov = math.radians(cam_cfg["hfov_deg"])
        self.vfov = math.radians(cam_cfg["vfov_deg"])
        self.max_range = float(cam_cfg["max_range"])
        self.pitch = math.radians(cam_cfg.get("pitch_deg", 0.0))
        self.fx = (self.W / 2.0) / math.tan(self.hfov / 2.0)
        self.fy = (self.H / 2.0) / math.tan(self.vfov / 2.0)
        u = (np.arange(self.W) + 0.5 - self.W / 2.0) / self.fx      # вправо
        v = (np.arange(self.H) + 0.5 - self.H / 2.0) / self.fy      # вниз
        uu, vv = np.meshgrid(u, v)                                  # (H,W)
        d = np.stack([np.ones_like(uu), -uu, -vv], -1).reshape(-1, 3)  # FLU
        self.dirs_cam = d / np.linalg.norm(d, axis=1, keepdims=True)   # единичные (H*W,3)
        self.cos_x = self.dirs_cam[:, 0].copy()                        # для планарной глубины
        self.cos_half_cone = float(self.cos_x.min()) - 0.02             # конус, охватывающий все лучи
        # дальность вдоль луча, при которой планарная глубина на краю кадра = max_range
        self.ray_range = self.max_range / float(self.cos_x.min()) + 0.01

    # ---------- симулятор: лучи в мировой системе ----------
    def world_dirs(self, yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
        """Направления лучей в мире (ENU) для камеры с курсом yaw (против часовой от +x).
        pitch > 0 — камера опущена вниз."""
        p = self.pitch + pitch
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(yaw), math.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])     # поворот носа вниз при p>0
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        self.last_axis = R[:, 0].copy()
        return self.dirs_cam @ R.T

    def ranges_to_depth(self, ranges: np.ndarray) -> np.ndarray:
        """Дальность вдоль луча → планарная глубина, (H,W). Трассировать нужно до
        self.ray_range (а не max_range), иначе на краях кадра «пустота» превращается
        в ложное препятствие на max_range·cos(угла)."""
        depth = np.minimum(ranges * self.cos_x, self.max_range)
        return depth.reshape(self.H, self.W)

    # ---------- ROS: проекция реального облака ----------
    def project_points(self, pts_flu: np.ndarray, center_frac: float = 0.12) -> np.ndarray:
        """Облако (N,3) в системе виртуальной камеры FLU (после компенсации крена/тангажа
        корпуса, см. frames.level_camera_matrix) → изображение глубины (H,W).

        Симулятор берёт глубину по лучу через ЦЕНТР пикселя. Чтобы кадр из реального
        облака совпадал с обучающим, берём минимум только по точкам, попавшим в
        центральную область пикселя (±center_frac пикселя); если таких нет (редкое
        облако) — минимум по всему пикселю. Пиксели без точек = max_range: так же в
        симуляторе выглядит луч, ничего не встретивший."""
        n = self.H * self.W
        img = np.full(n, np.inf)
        if pts_flu is None or len(pts_flu) == 0:
            return np.full((self.H, self.W), self.max_range)
        x = pts_flu[:, 0]
        m = x > 0.05
        x = x[m]
        uf = self.fx * (-pts_flu[m, 1] / x) + self.W / 2.0
        vf = self.fy * (-pts_flu[m, 2] / x) + self.H / 2.0
        u = np.floor(uf).astype(np.int64)
        v = np.floor(vf).astype(np.int64)
        ok = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v, x, uf, vf = u[ok], v[ok], x[ok], uf[ok], vf[ok]
        idx = v * self.W + u
        central = (np.abs(uf - u - 0.5) < center_frac) & (np.abs(vf - v - 0.5) < center_frac)
        np.minimum.at(img, idx[central], x[central])
        empty = ~np.isfinite(img)
        if empty.any():
            fb = np.full(n, np.inf)
            np.minimum.at(fb, idx, x)
            img[empty] = fb[empty]
        img = np.where(np.isfinite(img), np.minimum(img, self.max_range), self.max_range)
        return img.reshape(self.H, self.W)

    # ---------- ROS: области, которые реальная камера не видит из-за наклона корпуса ----------
    def coverage_mask(self, M: np.ndarray, real_hfov_deg: float, real_vfov_deg: float) -> np.ndarray:
        """True — пиксель виртуальной камеры попадает в поле зрения реальной камеры.
        M — матрица из frames.level_camera_matrix (реальная → виртуальная)."""
        d = self.dirs_cam @ M                      # виртуальная → реальная система
        az = np.abs(np.arctan2(d[:, 1], d[:, 0]))
        el = np.abs(np.arctan2(d[:, 2], d[:, 0]))
        ok = (d[:, 0] > 0) & (az < np.radians(real_hfov_deg) / 2) & (el < np.radians(real_vfov_deg) / 2)
        return ok.reshape(self.H, self.W)

    @staticmethod
    def fill_uncovered(depth: np.ndarray, covered: np.ndarray) -> np.ndarray:
        """Непокрытые пиксели заполняем ближайшим покрытым по столбцу (затем по строке),
        а не max_range: «не вижу» не должно превращаться в «свободно»."""
        if covered.all():
            return depth
        out = depth.copy()
        H, W = depth.shape
        rows = np.arange(H)
        for c in range(W):
            ok = covered[:, c]
            if ok.all():
                continue
            if ok.any():
                src = rows[ok]
                nearest = src[np.abs(rows[:, None] - src[None, :]).argmin(1)]
                out[~ok, c] = depth[nearest[~ok], c]
        bad = ~covered.any(axis=0)
        if bad.any() and (~bad).any():
            cols = np.arange(W)
            src = cols[~bad]
            nearest = src[np.abs(cols[:, None] - src[None, :]).argmin(1)]
            out[:, bad] = out[:, nearest[bad]]
        return out
