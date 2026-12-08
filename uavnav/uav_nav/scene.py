"""Описание сцены: статические примитивы + динамические препятствия.

Система координат сцены = мировая система Gazebo (ENU: x — восток, y — север, z — вверх).
Сцена сериализуется в JSON: один и тот же файл используют обучающий симулятор,
экспорт в SDF, нода движения динамических препятствий и расчёт метрик в Gazebo.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Box:
    """Параллелепипед, повёрнутый вокруг z на yaw. size — полные размеры (sx, sy, sz)."""
    name: str
    center: list
    size: list
    yaw: float = 0.0
    kind: str = "box"


@dataclass
class Cylinder:
    """Вертикальный цилиндр: ось вдоль z, от z0 до z1."""
    name: str
    xy: list
    radius: float
    z0: float
    z1: float
    kind: str = "column"


@dataclass
class Sphere:
    name: str
    center: list
    radius: float
    kind: str = "sphere"


@dataclass
class DynamicObstacle:
    """Препятствие, движущееся по замкнутой аналитической траектории.

    Позиция — функция времени симуляции, поэтому в Gazebo (нода dynamic_obstacles_node)
    и в обучающем симуляторе препятствие находится в одном и том же месте в момент t.
    shape: 'sphere' (size=[r]) или 'box' (size=[sx, sy, sz], без поворота).
    motion: 'line' | 'circle' | 'vertical' | 'figure8'.
    """
    name: str
    shape: str
    size: list
    motion: str
    center: list
    amplitude: float
    period: float
    phase: float = 0.0
    yaw: float = 0.0

    def position(self, t: float) -> np.ndarray:
        c = np.asarray(self.center, dtype=np.float64)
        w = 2.0 * math.pi / self.period
        s = w * t + self.phase
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        if self.motion == "line":
            a = self.amplitude * math.sin(s)
            return c + np.array([a * cy, a * sy, 0.0])
        if self.motion == "circle":
            return c + self.amplitude * np.array([math.cos(s), math.sin(s), 0.0])
        if self.motion == "vertical":
            return c + np.array([0.0, 0.0, self.amplitude * math.sin(s)])
        if self.motion == "figure8":
            u = self.amplitude * math.sin(s)
            v = 0.5 * self.amplitude * math.sin(2.0 * s)
            return c + np.array([u * cy - v * sy, u * sy + v * cy, 0.0])
        raise ValueError(f"unknown motion {self.motion}")

    def max_speed(self) -> float:
        w = 2.0 * math.pi / self.period
        if self.motion == "figure8":
            return self.amplitude * w * math.sqrt(2.0)
        return self.amplitude * w

    def bounding_radius(self) -> float:
        if self.shape == "sphere":
            return float(self.size[0])
        return 0.5 * float(np.linalg.norm(self.size))


@dataclass
class Scene:
    name: str = "scene"
    bounds: list = field(default_factory=lambda: [-15.0, 15.0, -15.0, 15.0])
    z_max: float = 5.0
    boxes: list = field(default_factory=list)
    cylinders: list = field(default_factory=list)
    spheres: list = field(default_factory=list)
    dynamic: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---------------- сериализация ----------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "bounds": list(self.bounds),
            "z_max": self.z_max,
            "boxes": [asdict(b) for b in self.boxes],
            "cylinders": [asdict(c) for c in self.cylinders],
            "spheres": [asdict(s) for s in self.spheres],
            "dynamic": [asdict(d) for d in self.dynamic],
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: dict) -> "Scene":
        return Scene(
            name=d.get("name", "scene"),
            bounds=d["bounds"],
            z_max=d.get("z_max", 5.0),
            boxes=[Box(**b) for b in d.get("boxes", [])],
            cylinders=[Cylinder(**c) for c in d.get("cylinders", [])],
            spheres=[Sphere(**s) for s in d.get("spheres", [])],
            dynamic=[DynamicObstacle(**o) for o in d.get("dynamic", [])],
            meta=d.get("meta", {}),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1, ensure_ascii=False)

    @staticmethod
    def load(path: str) -> "Scene":
        with open(path, "r", encoding="utf-8") as f:
            return Scene.from_dict(json.load(f))

    def counts(self) -> dict:
        kinds: dict = {}
        for o in list(self.boxes) + list(self.cylinders) + list(self.spheres):
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
        kinds["dynamic"] = len(self.dynamic)
        return kinds
