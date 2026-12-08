"""Экспорт сцены в SDF-мир Gazebo Harmonic.

Структура как у walls.sdf из PX4: в мире НЕТ <plugin> — системы (физика, сенсоры,
user-commands, imu, магнитометр, барометр…) грузятся из server.config PX4. Иначе
датчики x500_depth не инициализируются (проблема, которую уже решали).

Динамические препятствия — обычные нестатические модели без гравитации; двигает
их нода ros2/dynamic_obstacles_node.py через сервис /world/<имя>/set_pose_vector
по тем же формулам, что и обучающий симулятор.
"""
from __future__ import annotations

from .scene import Scene

COLORS = {
    "boundary": (0.50, 0.50, 0.50), "column": (0.35, 0.42, 0.55), "post": (0.35, 0.42, 0.55),
    "stump": (0.50, 0.58, 0.70), "low_block": (0.55, 0.68, 0.50), "beam": (0.70, 0.58, 0.40),
    "window_wall": (0.55, 0.45, 0.40), "gate": (0.62, 0.48, 0.60), "platform": (0.85, 0.72, 0.32),
    "dynamic": (0.90, 0.20, 0.45), "sphere": (0.6, 0.6, 0.6), "box": (0.6, 0.6, 0.6),
}

HEADER = """<?xml version="1.0" encoding="UTF-8"?>
<!-- Сгенерировано uav_rl_nav/scripts/make_gazebo_world.py. Сцена: {json_name} -->
<sdf version="1.9">
  <world name="{name}">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>
    <scene>
      <grid>false</grid>
      <ambient>0.72 0.72 0.72 1</ambient>
      <background>0.85 0.90 0.95 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <intensity>1</intensity>
      <direction>-0.3 0.2 -1</direction>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation><range>2000</range><linear>0</linear><constant>1</constant><quadratic>0</quadratic></attenuation>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <surface><friction><ode/></friction><bounce/><contact/></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.86 0.86 0.84 1</ambient><diffuse>0.86 0.86 0.84 1</diffuse></material>
        </visual>
      </link>
    </model>
"""

FOOTER = """  </world>
</sdf>
"""


def _mat(rgb):
    r, g, b = rgb
    return (f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>"
            f"<diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse></material>")


def _static_model(name, pose, geom, rgb):
    x, y, z, yaw = pose
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.5f}</pose>
      <link name="link">
        <collision name="col"><geometry>{geom}</geometry></collision>
        <visual name="vis"><geometry>{geom}</geometry>{_mat(rgb)}</visual>
      </link>
    </model>
"""


def _dynamic_model(d):
    p = d.position(0.0)
    if d.shape == "sphere":
        r = d.size[0]
        geom = f"<sphere><radius>{r:.3f}</radius></sphere>"
    else:
        geom = f"<box><size>{d.size[0]:.3f} {d.size[1]:.3f} {d.size[2]:.3f}</size></box>"
    return f"""    <model name="{d.name}">
      <static>false</static>
      <pose>{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} 0 0 0</pose>
      <link name="link">
        <gravity>false</gravity>
        <inertial><mass>20</mass><inertia><ixx>2</ixx><iyy>2</iyy><izz>2</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="col"><geometry>{geom}</geometry></collision>
        <visual name="vis"><geometry>{geom}</geometry>{_mat(COLORS['dynamic'])}</visual>
      </link>
    </model>
"""


def scene_to_sdf(scene: Scene, world_name: str, json_name: str = "") -> str:
    parts = [HEADER.format(name=world_name, json_name=json_name)]
    for b in scene.boxes:
        geom = f"<box><size>{b.size[0]:.4f} {b.size[1]:.4f} {b.size[2]:.4f}</size></box>"
        parts.append(_static_model(b.name, (*b.center, b.yaw), geom, COLORS.get(b.kind, COLORS["box"])))
    for c in scene.cylinders:
        L = c.z1 - c.z0
        geom = f"<cylinder><radius>{c.radius:.4f}</radius><length>{L:.4f}</length></cylinder>"
        parts.append(_static_model(c.name, (c.xy[0], c.xy[1], c.z0 + L / 2, 0.0), geom,
                                   COLORS.get(c.kind, COLORS["column"])))
    for s in scene.spheres:
        geom = f"<sphere><radius>{s.radius:.4f}</radius></sphere>"
        parts.append(_static_model(s.name, (*s.center, 0.0), geom, COLORS["sphere"]))
    for d in scene.dynamic:
        parts.append(_dynamic_model(d))
    parts.append(FOOTER)
    return "".join(parts)
