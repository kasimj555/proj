"""Векторизованная геометрия сцены: трассировка лучей (рендер глубины) и
поле расстояний (столкновения, зазор до препятствий, карта занятости).

Все операции — чистый numpy, без циклов по лучам/примитивам: рендер изображения
32×24 при ~60 примитивах занимает ~1 мс, что и позволяет учить PPO на ноутбуке.
"""
from __future__ import annotations

import numpy as np

from .scene import Scene

_EPS = 1e-9


class SceneGeometry:
    def __init__(self, scene: Scene):
        self.scene = scene
        b = scene.boxes
        self.box_c = np.array([x.center for x in b], dtype=np.float64).reshape(-1, 3)
        self.box_h = 0.5 * np.array([x.size for x in b], dtype=np.float64).reshape(-1, 3)
        yaw = np.array([x.yaw for x in b], dtype=np.float64)
        self.box_cos, self.box_sin = np.cos(yaw), np.sin(yaw)
        c = scene.cylinders
        # (x, y, r, z0, z1)
        self.cyl = np.array([[o.xy[0], o.xy[1], o.radius, o.z0, o.z1] for o in c],
                            dtype=np.float64).reshape(-1, 5)
        s = scene.spheres
        self.sph = np.array([[*o.center, o.radius] for o in s], dtype=np.float64).reshape(-1, 4)
        self.dynamic = list(scene.dynamic)
        # ограничивающие сферы для отсечения при трассировке
        self.box_brad = np.linalg.norm(self.box_h, axis=1)
        self.cyl_cen = np.stack([self.cyl[:, 0], self.cyl[:, 1], 0.5 * (self.cyl[:, 3] + self.cyl[:, 4])], 1) \
            if len(self.cyl) else np.zeros((0, 3))
        self.cyl_brad = np.hypot(self.cyl[:, 2], 0.5 * (self.cyl[:, 4] - self.cyl[:, 3])) \
            if len(self.cyl) else np.zeros(0)

    # ------------------------------------------------------------------
    def _dynamic_prims(self, t: float):
        """Динамические препятствия в момент t: (сферы (n,4), боксы-центры (m,3), полуразмеры (m,3))."""
        sph, bc, bh = [], [], []
        for d in self.dynamic:
            p = d.position(t)
            if d.shape == "sphere":
                sph.append([p[0], p[1], p[2], d.size[0]])
            else:
                bc.append(p)
                bh.append(0.5 * np.asarray(d.size, dtype=np.float64))
        return (np.array(sph, dtype=np.float64).reshape(-1, 4),
                np.array(bc, dtype=np.float64).reshape(-1, 3),
                np.array(bh, dtype=np.float64).reshape(-1, 3))

    def _all_prims(self, t: float | None):
        box_c, box_h, bcos, bsin, sph = self.box_c, self.box_h, self.box_cos, self.box_sin, self.sph
        if t is not None and self.dynamic:
            dsph, dbc, dbh = self._dynamic_prims(t)
            if len(dbc):
                box_c = np.vstack([box_c, dbc])
                box_h = np.vstack([box_h, dbh])
                bcos = np.concatenate([bcos, np.ones(len(dbc))])
                bsin = np.concatenate([bsin, np.zeros(len(dbc))])
            if len(dsph):
                sph = np.vstack([sph, dsph])
        return box_c, box_h, bcos, bsin, self.cyl, sph

    # ------------------------------------------------------------------
    def sdf(self, pts: np.ndarray, t: float | None = 0.0, include_ground: bool = True,
            include_dynamic: bool = True) -> np.ndarray:
        """Расстояние со знаком от точек (P,3) до ближайшего препятствия (P,)."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        box_c, box_h, bcos, bsin, cyl, sph = self._all_prims(t if include_dynamic else None)
        d = np.full(len(pts), np.inf)
        if include_ground:
            d = np.minimum(d, pts[:, 2])
        if len(box_c):
            rel = pts[:, None, :] - box_c[None, :, :]                      # (P,B,3)
            lx = bcos * rel[..., 0] + bsin * rel[..., 1]
            ly = -bsin * rel[..., 0] + bcos * rel[..., 1]
            q = np.stack([np.abs(lx), np.abs(ly), np.abs(rel[..., 2])], -1) - box_h
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
            inside = np.minimum(q.max(-1), 0.0)
            d = np.minimum(d, (outside + inside).min(1))
        if len(cyl):
            dr = np.hypot(pts[:, None, 0] - cyl[:, 0], pts[:, None, 1] - cyl[:, 1]) - cyl[:, 2]
            zc, hz = 0.5 * (cyl[:, 3] + cyl[:, 4]), 0.5 * (cyl[:, 4] - cyl[:, 3])
            dz = np.abs(pts[:, None, 2] - zc) - hz
            outside = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
            inside = np.minimum(np.maximum(dr, dz), 0.0)
            d = np.minimum(d, (outside + inside).min(1))
        if len(sph):
            ds = np.linalg.norm(pts[:, None, :] - sph[None, :, :3], axis=-1) - sph[:, 3]
            d = np.minimum(d, ds.min(1))
        return d

    # ------------------------------------------------------------------
    def raycast(self, origin: np.ndarray, dirs: np.ndarray, t: float | None = 0.0,
                max_range: float = 10.0, forward: np.ndarray | None = None,
                cos_half_fov: float = -1.0) -> np.ndarray:
        """Расстояние вдоль единичных лучей dirs (R,3) из точки origin (3,) до первого
        пересечения. Без пересечения → max_range.
        forward/cos_half_fov — ось и косинус половины угла конуса лучей: примитивы
        вне дальности или вне конуса отбрасываются до трассировки (ускорение ×2–4)."""
        o = np.asarray(origin, dtype=np.float64)
        dirs = np.asarray(dirs, dtype=np.float64)
        R = len(dirs)
        best = np.full(R, max_range)
        box_c, box_h, bcos, bsin, cyl, sph = self._all_prims(t)
        nb_static = len(self.box_c)
        brad = np.concatenate([self.box_brad, np.linalg.norm(box_h[nb_static:], axis=1)])
        keep_b = self._cull(o, box_c, brad, max_range, forward, cos_half_fov)
        box_c, box_h, bcos, bsin = box_c[keep_b], box_h[keep_b], bcos[keep_b], bsin[keep_b]
        if len(cyl):
            keep_c = self._cull(o, self.cyl_cen, self.cyl_brad, max_range, forward, cos_half_fov)
            cyl = cyl[keep_c]

        # --- земля z = 0
        dz = dirs[:, 2]
        down = dz < -_EPS
        tg = np.where(down, -o[2] / np.where(down, dz, -1.0), np.inf)
        best = np.minimum(best, np.where(tg > 0, tg, np.inf))

        # --- параллелепипеды (slab-метод в локальной системе каждого бокса)
        if len(box_c):
            rel = o[None, :] - box_c                                     # (B,3)
            ox = bcos * rel[:, 0] + bsin * rel[:, 1]
            oy = -bsin * rel[:, 0] + bcos * rel[:, 1]
            oz = rel[:, 2]
            dx = dirs[:, 0:1] * bcos + dirs[:, 1:2] * bsin               # (R,B)
            dy = -dirs[:, 0:1] * bsin + dirs[:, 1:2] * bcos
            dzz = np.broadcast_to(dirs[:, 2:3], dx.shape)
            tmin = np.full(dx.shape, -np.inf)
            tmax = np.full(dx.shape, np.inf)
            for dd, oo, hh in ((dx, ox, box_h[:, 0]), (dy, oy, box_h[:, 1]), (dzz, oz, box_h[:, 2])):
                safe = np.where(np.abs(dd) < _EPS, _EPS, dd)
                inv = 1.0 / safe
                t1 = (-hh - oo) * inv
                t2 = (hh - oo) * inv
                tmin = np.maximum(tmin, np.minimum(t1, t2))
                tmax = np.minimum(tmax, np.maximum(t1, t2))
            hit = (tmax >= np.maximum(tmin, 0.0))
            th = np.where(hit, np.maximum(tmin, 0.0), np.inf)
            best = np.minimum(best, th.min(1))

        # --- вертикальные цилиндры (боковая поверхность + торцы)
        if len(cyl):
            ox = o[0] - cyl[:, 0]
            oy = o[1] - cyl[:, 1]
            r2 = cyl[:, 2] ** 2
            a = (dirs[:, 0] ** 2 + dirs[:, 1] ** 2)[:, None]             # (R,1)
            b = 2.0 * (ox * dirs[:, 0:1] + oy * dirs[:, 1:2])            # (R,C)
            c = ox ** 2 + oy ** 2 - r2                                   # (C,)
            disc = b * b - 4.0 * a * c
            ok = (disc >= 0) & (a > _EPS)
            sq = np.sqrt(np.where(ok, disc, 0.0))
            ts = (-b - sq) / (2.0 * np.where(a > _EPS, a, 1.0))
            zs = o[2] + ts * dirs[:, 2:3]
            side = ok & (ts > 0) & (zs >= cyl[:, 3]) & (zs <= cyl[:, 4]) & (c > 0)
            tbest = np.where(side, ts, np.inf)
            dzc = dirs[:, 2:3]
            safe = np.where(np.abs(dzc) < _EPS, _EPS, dzc)
            for zp in (cyl[:, 3], cyl[:, 4]):
                tc = (zp - o[2]) / safe
                px = ox + tc * dirs[:, 0:1]
                py = oy + tc * dirs[:, 1:2]
                cap = (tc > 0) & (px * px + py * py <= r2) & (np.abs(dzc) > _EPS)
                tbest = np.minimum(tbest, np.where(cap, tc, np.inf))
            best = np.minimum(best, tbest.min(1))

        # --- сферы
        if len(sph):
            oc = o[None, :] - sph[:, :3]                                 # (S,3)
            b = dirs @ oc.T                                              # (R,S)
            c = (oc ** 2).sum(1) - sph[:, 3] ** 2
            disc = b * b - c
            ok = disc >= 0
            ts = -b - np.sqrt(np.where(ok, disc, 0.0))
            best = np.minimum(best, np.where(ok & (ts > 0), ts, np.inf).min(1))

        return np.minimum(best, max_range)

    @staticmethod
    def _cull(o, centers, brad, max_range, forward, cos_half_fov):
        if len(centers) == 0:
            return np.zeros(0, dtype=bool)
        rel = centers - o
        dist = np.linalg.norm(rel, axis=1)
        keep = dist - brad < max_range
        if forward is not None and cos_half_fov > -1.0:
            # примитив вне конуса, если угол до центра больше полуугла + угловой радиус
            along = rel @ forward
            sin_half = np.sqrt(max(0.0, 1.0 - cos_half_fov ** 2))
            # расстояние от центра до поверхности конуса > радиуса → вне
            perp = np.sqrt(np.maximum(dist ** 2 - along ** 2, 0.0))
            cone_dist = perp * cos_half_fov - along * sin_half
            keep &= (cone_dist < brad) | (dist < brad)
        return keep

    # ------------------------------------------------------------------
    def occupancy_grid(self, res: float, inflate: float, z_max: float, t: float | None = None,
                       chunk: int = 4096):
        """3D-карта занятости (статическая часть сцены) для глобального планировщика.

        Возвращает (occ[nx,ny,nz] bool, origin(3,), res). Занятой считается ячейка,
        центр которой ближе inflate к препятствию."""
        xmin, xmax, ymin, ymax = self.scene.bounds
        xs = np.arange(xmin + res / 2, xmax, res)
        ys = np.arange(ymin + res / 2, ymax, res)
        zs = np.arange(res / 2, z_max + 1e-6, res)
        G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
        d = np.empty(len(G))
        for i in range(0, len(G), chunk):
            d[i:i + chunk] = self.sdf(G[i:i + chunk], t=t, include_ground=True,
                                      include_dynamic=t is not None)
        occ = (d < inflate).reshape(len(xs), len(ys), len(zs))
        return occ, np.array([xmin, ymin, 0.0]), res
