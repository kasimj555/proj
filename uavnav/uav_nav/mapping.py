"""Онлайн-карта занятости из облаков точек (для глобального планировщика без
заранее известной карты). Упрощённая версия OctoMap: счётчик попаданий в
вокселе, порог → занято; неизвестное пространство считается свободным
(оптимистичное планирование — реактивная политика страхует от ошибок карты).
Отвечает на вопрос «что делать, если дрон залетел в комнату/тупик»: A* по
накопленной карте выводит из тупика, чего локальная политика сама не умеет."""
from __future__ import annotations

import numpy as np

from .planners.astar import GridAStarPlanner, dilate


class VoxelMap:
    def __init__(self, bounds, z_max: float, res: float = 0.25, hit_threshold: int = 2,
                 max_range: float = 8.0):
        xmin, xmax, ymin, ymax = bounds
        self.origin = np.array([xmin, ymin, 0.0])
        self.res = res
        self.shape = (int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res)),
                      int(np.ceil(z_max / res)))
        self.hits = np.zeros(self.shape, dtype=np.uint8)
        self.thr = hit_threshold
        self.max_range = max_range

    def insert(self, pts_enu: np.ndarray, sensor_pos=None):
        if pts_enu is None or len(pts_enu) == 0:
            return
        p = pts_enu
        if sensor_pos is not None:
            p = p[np.linalg.norm(p - np.asarray(sensor_pos), axis=1) < self.max_range]
        p = p[p[:, 2] > 0.15]                       # пол не наносим
        idx = np.floor((p - self.origin) / self.res).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        idx = np.unique(idx[ok], axis=0)
        if len(idx):
            v = self.hits[idx[:, 0], idx[:, 1], idx[:, 2]]
            self.hits[idx[:, 0], idx[:, 1], idx[:, 2]] = np.minimum(v.astype(int) + 1, 255)

    def occupied(self) -> np.ndarray:
        return self.hits >= self.thr

    def planner(self, inflate: float = 0.6, plan_res: float = 0.5) -> GridAStarPlanner:
        """A* на огрублённой сетке plan_res с раздутием препятствий на inflate."""
        occ = self.occupied()
        f = max(1, int(round(plan_res / self.res)))
        nx, ny, nz = (s // f for s in occ.shape)
        coarse = occ[:nx * f, :ny * f, :nz * f].reshape(nx, f, ny, f, nz, f).any(axis=(1, 3, 5))
        cells = int(np.ceil(inflate / plan_res))
        coarse = dilate(coarse, cells)
        coarse[:, :, 0] = True                      # нижний слой — земля
        return GridAStarPlanner(coarse, self.origin, plan_res)
