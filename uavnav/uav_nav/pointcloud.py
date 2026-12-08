"""Быстрый разбор sensor_msgs/PointCloud2 в numpy без python-цикла по точкам.

Старый навигатор строил список из ~77 тыс. точек генератором read_points на
каждом кадре (25 Гц) — это и были основные «задержки». Здесь — один view на буфер.
Функция принимает любой объект с полями PointCloud2 (fields, point_step, row_step,
width, height, is_bigendian, data), поэтому тестируется без ROS.
"""
from __future__ import annotations

import numpy as np


def cloud_to_xyz(msg) -> np.ndarray:
    offs = {f.name: f.offset for f in msg.fields}
    if not all(k in offs for k in ("x", "y", "z")):
        return np.zeros((0, 3), np.float32)
    end = ">" if msg.is_bigendian else "<"
    dt = np.dtype({"names": ["x", "y", "z"], "formats": [end + "f4"] * 3,
                   "offsets": [offs["x"], offs["y"], offs["z"]], "itemsize": msg.point_step})
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    n = msg.width * msg.height
    if msg.height > 1 and msg.row_step != msg.width * msg.point_step:
        raw = np.ascontiguousarray(raw.reshape(msg.height, msg.row_step)[:, :msg.width * msg.point_step]).ravel()
    pts = np.frombuffer(raw, dtype=dt, count=n)
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1)
    return xyz[np.isfinite(xyz).all(axis=1)]
