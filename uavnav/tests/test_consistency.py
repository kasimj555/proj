"""Тесты согласованности симулятора обучения и ROS-конвейера (запуск: python -m pytest tests/ или python tests/test_consistency.py)."""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uav_nav.camera import CameraModel  # noqa: E402
from uav_nav.config import load_config  # noqa: E402
from uav_nav.frames import (F_FLU_FRD, P_NED_ENU, body_flu_to_ned, enu_to_ned, level_camera_matrix,  # noqa: E402
                            ned_to_body_flu, ned_to_enu, rz, yaw_from_rot_ned, yaw_ned_to_enu)
from uav_nav.geometry import SceneGeometry  # noqa: E402
from uav_nav.pointcloud import cloud_to_xyz  # noqa: E402
from uav_nav.worldgen import generate_scene  # noqa: E402


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry_down(p):  # FLU, нос вниз при p > 0
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_frames_roundtrip():
    spawn = np.array([1.0, -2.0, 0.0])
    p = np.array([3.0, 4.0, -2.5])
    assert np.allclose(enu_to_ned(ned_to_enu(p, spawn), spawn), p)
    for yaw in np.linspace(-3, 3, 7):
        v = np.array([0.7, -0.2, 0.4])
        assert np.allclose(ned_to_body_flu(body_flu_to_ned(v, yaw), yaw), v)
    # курс 0 в NED (на север) = π/2 в ENU
    assert abs(yaw_ned_to_enu(0.0) - math.pi / 2) < 1e-9


def test_goal_velocity_same_as_sim():
    """Вектор на цель и скорость в FLU: формулы ROS-ноды == формулы симулятора."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        th = rng.uniform(-math.pi, math.pi)                 # курс ENU (как в симуляторе)
        R_enu_flu = rz(th)
        R_ned_frd = P_NED_ENU @ R_enu_flu @ F_FLU_FRD
        yaw_ned = yaw_from_rot_ned(R_ned_frd)
        d_enu = rng.normal(size=3)
        c, s = math.cos(th), math.sin(th)
        sim = np.array([c * d_enu[0] + s * d_enu[1], -s * d_enu[0] + c * d_enu[1], d_enu[2]])
        ros = ned_to_body_flu(P_NED_ENU @ d_enu, yaw_ned)
        assert np.allclose(sim, ros), (sim, ros)


def test_cloud_parse():
    pts = np.random.default_rng(1).normal(size=(240, 320, 3)).astype(np.float32)
    pts[0, 0] = np.nan
    step = 16
    buf = np.zeros((240, 320, 4), np.float32)
    buf[..., :3] = pts
    fields = [SimpleNamespace(name=n, offset=4 * i) for i, n in enumerate("xyz")]
    msg = SimpleNamespace(fields=fields, point_step=step, row_step=320 * step, width=320, height=240,
                          is_bigendian=False, data=buf.tobytes())
    xyz = cloud_to_xyz(msg)
    assert xyz.shape == (240 * 320 - 1, 3)
    assert np.allclose(xyz[0], pts[0, 1])


def test_depth_pipeline_matches_sim():
    """Облако от наклонённой «реальной» камеры 320×240 (73°) → компенсация ориентации →
    проекция в виртуальную камеру должно совпасть с кадром, который рендерит симулятор."""
    cfg = load_config()
    rng = np.random.default_rng(3)
    scene = generate_scene(rng, 1.0, cfg, start=[-8, -8, 2], goal=[8, 8, 2])
    geo = SceneGeometry(scene)
    cam = CameraModel(cfg["camera"])
    real = CameraModel({"width": 320, "height": 240, "hfov_deg": 73.0, "vfov_deg": 58.0,
                        "max_range": 19.0, "pitch_deg": 0.0})
    good = []
    for k in range(12):
        while True:
            pos = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(1.2, 3.0)])
            if geo.sdf(pos[None], t=0.0)[0] > 0.6:
                break
        th = rng.uniform(-math.pi, math.pi)
        pitch, roll = rng.uniform(-0.17, 0.17), rng.uniform(-0.12, 0.12)
        R_enu_flu = rz(th) @ ry_down(pitch) @ rx(roll)
        dirs_w = real.dirs_cam @ R_enu_flu.T
        rr = geo.raycast(pos, dirs_w, t=0.0, max_range=19.0)
        hit = rr < 18.99
        pts_cam = real.dirs_cam[hit] * rr[hit, None]          # облако в системе камеры (FLU)
        R_ned_frd = P_NED_ENU @ R_enu_flu @ F_FLU_FRD
        M = level_camera_matrix(R_ned_frd, 0.0)
        d_ros = cam.project_points(pts_cam @ M.T)
        d_ros = cam.fill_uncovered(d_ros, cam.coverage_mask(M, 73.0, 58.0))
        d_sim = cam.ranges_to_depth(geo.raycast(pos, cam.world_dirs(th), t=0.0, max_range=cam.ray_range))
        err = np.abs(d_ros - d_sim)
        good.append(np.mean(err < 0.3))
    print("доля пикселей с |Δ| < 0.3 м по кадрам:", np.round(good, 3))
    assert np.mean(good) > 0.95


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
