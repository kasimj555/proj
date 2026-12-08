"""Интерфейс глобального планировщика — точка расширения системы.

Архитектура двухуровневая:
  глобальный планировщик (редко, ~1 Гц)  →  путь (ломаная в мире ENU)
  локальная RL-политика (10 Гц)          →  уклонение от препятствий

Политика всегда получает «цель» как вектор в своей системе координат. Без
планировщика это конечная цель; с планировщиком — точка-«морковка» на пути
на расстоянии lookahead впереди. Политика обучена на целях на дальностях от
единиц до десятков метров, поэтому ей всё равно, откуда пришла точка, и
подключение планировщика не требует переобучения.

Новый планировщик = подкласс GlobalPlanner с методом plan(). Примеры:
StraightLinePlanner (по умолчанию) и GridAStarPlanner (A* по 3D-карте занятости,
построенной из известной сцены или онлайн из облаков точек — см. mapping.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class GlobalPlanner(ABC):
    @abstractmethod
    def plan(self, start, goal) -> np.ndarray | None:
        """Возвращает путь (K,3) от start до goal или None, если пути нет."""


def path_length(path: np.ndarray) -> float:
    if path is None or len(path) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def carrot_point(path: np.ndarray, pos, lookahead: float) -> np.ndarray:
    """Точка на ломаной на расстоянии lookahead (по пути) впереди ближайшей к pos точки."""
    path = np.asarray(path, dtype=float)
    pos = np.asarray(pos, dtype=float)
    if len(path) == 1:
        return path[0].copy()
    best_d, best_i, best_t = np.inf, 0, 0.0
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-12 else float(np.clip((pos - a) @ ab / L2, 0.0, 1.0))
        d = float(np.linalg.norm(a + t * ab - pos))
        if d < best_d:
            best_d, best_i, best_t = d, i, t
    remaining = lookahead
    i, t = best_i, best_t
    while i < len(path) - 1:
        a, b = path[i], path[i + 1]
        seg = float(np.linalg.norm(b - a))
        left = seg * (1.0 - t)
        if left >= remaining:
            return a + (t + remaining / max(seg, 1e-9)) * (b - a)
        remaining -= left
        i, t = i + 1, 0.0
    return path[-1].copy()
