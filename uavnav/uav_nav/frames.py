"""Системы координат и преобразования между ними (без ROS-зависимостей).

  NED  — локальная система PX4 (x — север, y — восток, z — вниз)
  ENU  — мир Gazebo / RViz «map» (x — восток, y — север, z — вверх)
  FRD  — корпус PX4 (вперёд, вправо, вниз)
  FLU  — корпус ROS / камера Gazebo (вперёд, влево, вверх)

Мир Gazebo ENU и локальная NED PX4 связаны перестановкой осей и сдвигом на точку
спавна: p_enu = spawn + P·p_ned, где P = [[0,1,0],[1,0,0],[0,0,-1]] (P = P⁻¹).
"""
from __future__ import annotations

import math

import numpy as np

P_NED_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
F_FLU_FRD = np.diag([1.0, -1.0, -1.0])


def quat_to_rot(q) -> np.ndarray:
    """Кватернион [w, x, y, z] → матрица поворота."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Матрица поворота → кватернион [w, x, y, z]."""
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return np.array([w, x, y, z])


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry_flu(p: float) -> np.ndarray:
    """Наклон камеры носом вниз на p (FLU)."""
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def yaw_from_rot_ned(R_nb: np.ndarray) -> float:
    return math.atan2(R_nb[1, 0], R_nb[0, 0])


# ---------------------------------------------------------------- позиции
def ned_to_enu(p_ned, spawn_enu) -> np.ndarray:
    return np.asarray(spawn_enu, dtype=float) + P_NED_ENU @ np.asarray(p_ned, dtype=float)


def enu_to_ned(p_enu, spawn_enu) -> np.ndarray:
    return P_NED_ENU @ (np.asarray(p_enu, dtype=float) - np.asarray(spawn_enu, dtype=float))


def yaw_ned_to_enu(yaw_ned: float) -> float:
    """Курс PX4 (от севера по часовой) → курс ENU (от востока против часовой)."""
    return math.atan2(math.cos(yaw_ned), math.sin(yaw_ned))


# ---------------------------------------------------------------- векторы
def ned_to_body_flu(v_ned, yaw_ned: float) -> np.ndarray:
    """Вектор из NED в систему FLU, связанную только с курсом (без крена/тангажа)."""
    return F_FLU_FRD @ (rz(yaw_ned).T @ np.asarray(v_ned, dtype=float))


def body_flu_to_ned(v_flu, yaw_ned: float) -> np.ndarray:
    return rz(yaw_ned) @ (F_FLU_FRD @ np.asarray(v_flu, dtype=float))


def level_camera_matrix(R_ned_frd: np.ndarray, cam_pitch: float) -> np.ndarray:
    """Матрица M: точки реальной камеры (FLU) → виртуальная камера, у которой нет
    крена и тангажа корпуса (только монтажный наклон cam_pitch). Применять как pts @ M.T."""
    R_bc = ry_flu(cam_pitch)
    R_yaw = rz(yaw_from_rot_ned(R_ned_frd))
    return R_bc.T @ F_FLU_FRD @ R_yaw.T @ R_ned_frd @ F_FLU_FRD @ R_bc


def camera_points_to_enu(pts_cam: np.ndarray, R_ned_frd: np.ndarray, p_ned, spawn_enu,
                         cam_pitch: float = 0.0, cam_offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Облако из системы камеры (FLU) → мир Gazebo ENU (для онлайн-карты планировщика)."""
    R_bc = ry_flu(cam_pitch)
    pts_body_flu = pts_cam @ R_bc.T + np.asarray(cam_offset)
    pts_ned = (pts_body_flu @ F_FLU_FRD.T) @ R_ned_frd.T + np.asarray(p_ned)
    return pts_ned @ P_NED_ENU.T + np.asarray(spawn_enu)


def enu_flu_quat_from_ned_frd(q_ned_frd) -> np.ndarray:
    """Ориентация корпуса PX4 (FRD→NED) → ориентация для TF (FLU→ENU), [w,x,y,z]."""
    R = P_NED_ENU @ quat_to_rot(q_ned_frd) @ F_FLU_FRD
    return rot_to_quat(R)


def tilt_angle(R_ned_frd: np.ndarray) -> float:
    """Угол между осью z корпуса и вертикалью, рад."""
    return math.acos(max(-1.0, min(1.0, R_ned_frd[2, 2])))
