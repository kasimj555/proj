"""Процедурная генерация сцен с препятствиями всех классов манёвра.

Каждый класс заставляет искать свой способ обхода:
  column      — колонна выше потолка полёта → только слева/справа
  stump       — короткая толстая колонна → сверху или сбоку
  low_block   — низкий блок → сверху или сбоку
  beam        — горизонтальная балка (иногда на стойках) → снизу или сверху
  window_wall — стена выше потолка с проёмом → сквозь проём или в обход стены
  gate        — арка/ворота → сквозь, сверху или в обход
  platform    — парящая плита → снизу, сверху или сбоку
  dynamic     — движущиеся сферы/кубы (линия, круг, вертикаль, восьмёрка)

Сложность d ∈ [0,1] (куррикулум) задаёт плотность, число и скорость динамических
препятствий. Часть препятствий ставится вблизи отрезка старт→цель, чтобы каждый
эпизод содержал реальные конфликты, а не пустой пролёт.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import SceneGeometry
from .scene import Box, Cylinder, DynamicObstacle, Scene


def _lerp(a, b, t):
    return a + (b - a) * float(np.clip(t, 0.0, 1.0))


def _rot(dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return dx * c - dy * s, dx * s + dy * c


class _Builder:
    def __init__(self, rng: np.random.Generator, z_max: float, wall_h: float):
        self.rng = rng
        self.z_max = z_max
        self.wall_h = wall_h
        self.k = 0

    def _n(self, kind):
        self.k += 1
        return f"{kind}_{self.k:03d}"

    def column(self, x, y):
        r = self.rng.uniform(0.15, 0.5)
        return [Cylinder(self._n("column"), [x, y], r, 0.0, self.wall_h, "column")]

    def stump(self, x, y):
        r = self.rng.uniform(0.3, 0.8)
        return [Cylinder(self._n("stump"), [x, y], r, 0.0, self.rng.uniform(0.8, 2.4), "stump")]

    def low_block(self, x, y):
        sx, sy = self.rng.uniform(1.0, 3.5, 2)
        sz = self.rng.uniform(0.6, 2.2)
        return [Box(self._n("low_block"), [x, y, sz / 2], [sx, sy, sz],
                    self.rng.uniform(-math.pi, math.pi), "low_block")]

    def beam(self, x, y):
        L = self.rng.uniform(4.0, 12.0)
        th = self.rng.uniform(0.3, 0.5)
        bottom = self.rng.uniform(1.4, 3.4)
        yaw = self.rng.uniform(-math.pi, math.pi)
        out = [Box(self._n("beam"), [x, y, bottom + th / 2], [L, th, th], yaw, "beam")]
        if self.rng.random() < 0.5:  # стойки по краям — нельзя обойти «по торцу» балки
            for sgn in (-1, 1):
                dx, dy = _rot(sgn * L / 2, 0.0, yaw)
                out.append(Cylinder(self._n("post"), [x + dx, y + dy], 0.15, 0.0,
                                    bottom + th, "post"))
        return out

    def window_wall(self, x, y):
        L = self.rng.uniform(4.0, 9.0)
        th = 0.3
        H = self.wall_h
        ww = self.rng.uniform(1.5, 2.6)
        wh = self.rng.uniform(1.4, 2.2)
        wb = self.rng.uniform(0.8, 2.2)
        yaw = self.rng.uniform(-math.pi, math.pi)
        off = self.rng.uniform(-(L - ww) / 2 + 0.3, (L - ww) / 2 - 0.3)
        segs = []
        left_len = (off - ww / 2) + L / 2
        right_len = L / 2 - (off + ww / 2)
        if left_len > 0.05:
            segs.append((-L / 2 + left_len / 2, 0.0, H / 2, left_len, th, H))
        if right_len > 0.05:
            segs.append((L / 2 - right_len / 2, 0.0, H / 2, right_len, th, H))
        segs.append((off, 0.0, wb / 2, ww, th, wb))                         # под проёмом
        top_h = H - (wb + wh)
        segs.append((off, 0.0, wb + wh + top_h / 2, ww, th, top_h))         # над проёмом
        out = []
        for lx, ly, cz, sx, sy, sz in segs:
            dx, dy = _rot(lx, ly, yaw)
            out.append(Box(self._n("wall"), [x + dx, y + dy, cz], [sx, sy, sz], yaw, "window_wall"))
        return out

    def gate(self, x, y):
        w = self.rng.uniform(1.6, 3.0)
        H = self.rng.uniform(2.5, 4.0)
        th = 0.3
        yaw = self.rng.uniform(-math.pi, math.pi)
        out = []
        for sgn in (-1, 1):
            dx, dy = _rot(sgn * (w / 2 + th / 2), 0.0, yaw)
            out.append(Box(self._n("gate"), [x + dx, y + dy, H / 2], [th, th, H], yaw, "gate"))
        out.append(Box(self._n("gate"), [x, y, H + th / 2], [w + 2 * th, th, th], yaw, "gate"))
        return out

    def platform(self, x, y):
        sx, sy = self.rng.uniform(1.5, 4.0, 2)
        sz = self.rng.uniform(0.2, 0.5)
        z = self.rng.uniform(1.6, 4.0)
        return [Box(self._n("platform"), [x, y, z], [sx, sy, sz],
                    self.rng.uniform(-math.pi, math.pi), "platform")]


def _boundary(scene: Scene, height: float):
    xmin, xmax, ymin, ymax = scene.bounds
    t = 0.3
    Lx, Ly = xmax - xmin, ymax - ymin
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    scene.boxes += [
        Box("boundary_e", [xmax + t / 2, cy, height / 2], [t, Ly + 2 * t, height], 0.0, "boundary"),
        Box("boundary_w", [xmin - t / 2, cy, height / 2], [t, Ly + 2 * t, height], 0.0, "boundary"),
        Box("boundary_n", [cx, ymax + t / 2, height / 2], [Lx, t, height], 0.0, "boundary"),
        Box("boundary_s", [cx, ymin - t / 2, height / 2], [Lx, t, height], 0.0, "boundary"),
    ]


def _clear_of(prims, protected, clearance) -> bool:
    if not protected:
        return True
    tmp = Scene(boxes=[p for p in prims if isinstance(p, Box)],
                cylinders=[p for p in prims if isinstance(p, Cylinder)])
    d = SceneGeometry(tmp).sdf(np.asarray(protected), t=None, include_ground=False)
    return bool(np.all(d > clearance))


def _inside(prims, bounds, margin=0.2) -> bool:
    xmin, xmax, ymin, ymax = bounds
    for p in prims:
        x, y = (p.xy if isinstance(p, Cylinder) else p.center[:2])
        if not (xmin + margin < x < xmax - margin and ymin + margin < y < ymax - margin):
            return False
    return True


def dynamic_clearance(dyn: DynamicObstacle, pts: np.ndarray, n: int = 32) -> float:
    """Минимальное расстояние от точек до поверхности динамического препятствия за период."""
    ts = np.linspace(0.0, dyn.period, n, endpoint=False)
    traj = np.array([dyn.position(t) for t in ts])
    d = np.linalg.norm(np.asarray(pts)[:, None, :] - traj[None], axis=-1).min()
    return float(d - dyn.bounding_radius())


def _make_dynamic(rng, k, x, y, d, cfg_wg, z_max):
    vlo, vhi = cfg_wg["dyn_speed"]
    speed = rng.uniform(vlo, _lerp(vlo + 0.2, vhi, d))
    motion = rng.choice(["line", "circle", "vertical", "figure8"], p=[0.4, 0.25, 0.15, 0.2])
    if rng.random() < 0.7:
        shape, size = "sphere", [float(rng.uniform(0.3, 0.6))]
    else:
        s = float(rng.uniform(0.5, 1.0))
        shape, size = "box", [s, s, s]
    rad = size[0] if shape == "sphere" else 0.5 * size[0]
    if motion == "vertical":
        A = float(rng.uniform(0.8, 1.4))
        z = float(rng.uniform(rad + A + 0.3, max(rad + A + 0.35, z_max - 0.5)))
    else:
        A = float(rng.uniform(1.5, 4.0))
        z = float(rng.uniform(1.0, 3.5))
    w_amp = A * (math.sqrt(2.0) if motion == "figure8" else 1.0)
    period = float(2 * math.pi * w_amp / max(speed, 0.05))
    return DynamicObstacle(
        name=f"dyn_{k:02d}", shape=shape, size=size, motion=str(motion),
        center=[float(x), float(y), z], amplitude=A, period=period,
        phase=float(rng.uniform(0, 2 * math.pi)), yaw=float(rng.uniform(-math.pi, math.pi)),
    )


def generate_scene(rng: np.random.Generator, difficulty: float, cfg: dict,
                   start=None, goal=None, protected=None, name: str = "train") -> Scene:
    """Строит сцену. start/goal (если заданы) защищаются свободной зоной и задают
    «коридор», вдоль которого ставится часть препятствий.
    protected — дополнительные точки, вокруг которых пространство должно остаться свободным."""
    env, wg = cfg["env"], cfg["worldgen"]
    half = env["arena"] / 2.0
    z_max = env["z_max"]
    scene = Scene(name=name, bounds=[-half, half, -half, half], z_max=z_max)
    _boundary(scene, wg["wall_height"])
    b = _Builder(rng, z_max, wg["wall_height"])
    d = float(np.clip(difficulty, 0.0, 1.0))
    clearance = env["start_clearance"]

    prot = [] if protected is None else [list(p) for p in protected]
    if start is not None:
        prot.append(list(start))
    if goal is not None:
        prot.append(list(goal))

    n_lo, n_hi = wg["n_static"]
    n_static = int(round(_lerp(n_lo, n_hi, d) * rng.uniform(0.85, 1.15)))
    kinds = list(wg["type_weights"].keys())
    w = np.array([wg["type_weights"][k] for k in kinds], dtype=float)
    w /= w.sum()
    corridor = start is not None and goal is not None
    s2 = np.asarray(start)[:2] if corridor else None
    g2 = np.asarray(goal)[:2] if corridor else None

    def sample_xy():
        if corridor and rng.random() < wg["corridor_fraction"]:
            tt = rng.uniform(0.15, 0.85)
            p = s2 + tt * (g2 - s2)
            seg = g2 - s2
            nrm = np.array([-seg[1], seg[0]]) / (np.linalg.norm(seg) + 1e-9)
            p = p + nrm * rng.normal(0.0, 2.0)
            return float(p[0]), float(p[1])
        return float(rng.uniform(-half + 1.5, half - 1.5)), float(rng.uniform(-half + 1.5, half - 1.5))

    placed = 0
    for _ in range(n_static * 25):
        if placed >= n_static:
            break
        x, y = sample_xy()
        kind = kinds[rng.choice(len(kinds), p=w)]
        prims = getattr(b, kind)(x, y)
        if not _inside(prims, scene.bounds):
            continue
        if not _clear_of(prims, prot, clearance):
            continue
        for p in prims:
            (scene.cylinders if isinstance(p, Cylinder) else scene.boxes).append(p)
        placed += 1

    # ---- динамические препятствия
    geo_static = SceneGeometry(scene)
    nd_lo, nd_hi = wg["n_dynamic"]
    n_dyn = int(rng.binomial(int(round(_lerp(nd_lo, nd_hi, d))) + 1, 0.8)) if d > 0.05 else 0
    n_dyn = min(n_dyn, nd_hi)
    k = 0
    for _ in range(n_dyn * 30):
        if k >= n_dyn:
            break
        x, y = sample_xy()
        dyn = _make_dynamic(rng, k, x, y, d, wg, z_max)
        ts = np.linspace(0.0, dyn.period, 24, endpoint=False)
        traj = np.array([dyn.position(t) for t in ts])
        if np.any(np.abs(traj[:, :2]) > half - 0.8):
            continue
        if np.any(traj[:, 2] - dyn.bounding_radius() < 0.2):
            continue
        if geo_static.sdf(traj, t=None).min() < dyn.bounding_radius() + 0.15:
            continue
        if prot and dynamic_clearance(dyn, np.asarray(prot)) < clearance:
            continue
        scene.dynamic.append(dyn)
        k += 1

    scene.meta = {"difficulty": d, "counts": scene.counts()}
    return scene


def sample_free_point(rng, geo: SceneGeometry, cfg, z_range, clearance, others=None,
                      min_dist=0.0, max_dist=1e9, tries=400):
    """Случайная свободная точка в арене (с учётом траекторий динамических препятствий)."""
    xmin, xmax, ymin, ymax = geo.scene.bounds
    m = 1.5
    for _ in range(tries):
        p = np.array([rng.uniform(xmin + m, xmax - m), rng.uniform(ymin + m, ymax - m),
                      rng.uniform(*z_range)])
        if others is not None:
            dd = np.linalg.norm(p[:2] - np.asarray(others)[:2])
            if not (min_dist <= dd <= max_dist):
                continue
        if geo.sdf(p[None], t=None, include_ground=False)[0] < clearance:
            continue
        if any(dynamic_clearance(o, p[None]) < clearance for o in geo.dynamic):
            continue
        return p
    return None
