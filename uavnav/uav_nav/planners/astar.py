"""3D A* по воксельной карте занятости (26-связность) со сглаживанием пути по
прямой видимости. Используется: (1) как глобальный планировщик в архитектуре,
(2) для расчёта опорной длины пути при метрике SPL."""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from .base import GlobalPlanner

_NEIGH = [(dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
          for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3) if (dx, dy, dz) != (0, 0, 0)]


def dilate(occ: np.ndarray, cells: int) -> np.ndarray:
    """Морфологическое расширение занятых ячеек кубом (2·cells+1)^3."""
    out = occ.copy()
    for _ in range(cells):
        o = out.copy()
        for ax in range(3):
            o[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))] |= \
                out[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))]
            o[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))] |= \
                out[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))]
        out = o
    return out


class GridAStarPlanner(GlobalPlanner):
    def __init__(self, occ: np.ndarray, origin, res: float, max_expansions: int = 300000):
        self.occ = occ
        self.origin = np.asarray(origin, dtype=float)
        self.res = float(res)
        self.max_expansions = max_expansions

    @staticmethod
    def from_scene(geo, res: float = 0.5, inflate: float = 0.7, z_max: float = 5.0,
                   t: float | None = None) -> "GridAStarPlanner":
        occ, origin, res = geo.occupancy_grid(res, inflate, z_max, t=t)
        return GridAStarPlanner(occ, origin, res)

    # ---------------------------------------------------------------
    def to_cell(self, p):
        c = np.floor((np.asarray(p, dtype=float) - self.origin) / self.res).astype(int)
        return tuple(np.clip(c, 0, np.array(self.occ.shape) - 1))

    def to_world(self, c):
        return self.origin + (np.asarray(c, dtype=float) + 0.5) * self.res

    def _nearest_free(self, c, radius=4):
        if not self.occ[c]:
            return c
        best, bd = None, np.inf
        nx, ny, nz = self.occ.shape
        for dx, dy, dz in itertools.product(range(-radius, radius + 1), repeat=3):
            q = (c[0] + dx, c[1] + dy, c[2] + dz)
            if 0 <= q[0] < nx and 0 <= q[1] < ny and 0 <= q[2] < nz and not self.occ[q]:
                d = dx * dx + dy * dy + dz * dz
                if d < bd:
                    best, bd = q, d
        return best

    def _line_free(self, a, b) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.ceil(np.linalg.norm(b - a) / (0.5 * self.res))) + 1
        for s in np.linspace(0.0, 1.0, n):
            if self.occ[self.to_cell(a + s * (b - a))]:
                return False
        return True

    def plan(self, start, goal):
        s = self._nearest_free(self.to_cell(start))
        g = self._nearest_free(self.to_cell(goal))
        if s is None or g is None:
            return None
        occ = self.occ
        nx, ny, nz = occ.shape
        gx, gy, gz = g

        def h(c):
            return math.sqrt((c[0] - gx) ** 2 + (c[1] - gy) ** 2 + (c[2] - gz) ** 2)

        openq = [(h(s), 0.0, s)]
        came = {s: None}
        cost = {s: 0.0}
        n = 0
        while openq:
            _, gc, c = heapq.heappop(openq)
            if c == g:
                break
            if gc > cost.get(c, np.inf):
                continue
            n += 1
            if n > self.max_expansions:
                return None
            cx, cy, cz = c
            for dx, dy, dz, w in _NEIGH:
                q = (cx + dx, cy + dy, cz + dz)
                if not (0 <= q[0] < nx and 0 <= q[1] < ny and 0 <= q[2] < nz) or occ[q]:
                    continue
                ng = gc + w
                if ng < cost.get(q, np.inf):
                    cost[q] = ng
                    came[q] = c
                    heapq.heappush(openq, (ng + h(q), ng, q))
        if g not in came:
            return None
        cells = []
        c = g
        while c is not None:
            cells.append(c)
            c = came[c]
        cells.reverse()
        pts = [np.asarray(start, float)] + [self.to_world(c) for c in cells[1:-1]] + [np.asarray(goal, float)]
        # сглаживание: выбрасываем промежуточные точки при прямой видимости
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._line_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out)
