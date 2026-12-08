#!/usr/bin/env python3
"""Генерирует мир для Gazebo (SDF) и его точное описание (JSON) из одного зерна.

JSON нужен ROS-нодам: dynamic_obstacles_node (движение препятствий),
rl_navigator_node (случайные цели в свободном пространстве + метрики столкновений),
global_planner_node (A* по известной карте) и scripts/evaluate.py --scene.

  # мир SC7a (перезаписывает файл, который запускает PX4_GZ_WORLD=SC7a_clutter_field_low)
  python scripts/make_gazebo_world.py --seed 7 --difficulty 0.9 \
      --name SC7a_clutter_field_low \
      --sdf ~/PX4-Autopilot/Tools/simulation/gz/worlds/SC7a_clutter_field_low.sdf \
      --json worlds/SC7a_clutter_field_low.json

Точка спавна дрона (0,0) и столб над ней до потолка остаются свободными.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from uav_nav.config import load_config  # noqa: E402
from uav_nav.sdf_export import scene_to_sdf  # noqa: E402
from uav_nav.worldgen import generate_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--difficulty", type=float, default=0.9)
    ap.add_argument("--name", default="SC7a_clutter_field_low", help="имя мира (= PX4_GZ_WORLD)")
    ap.add_argument("--arena", type=float, default=None, help="сторона арены, м (по умолчанию из конфига)")
    ap.add_argument("--sdf", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--spawn", nargs=2, type=float, default=[0.0, 0.0], help="x y спавна в мире")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-static", type=int, default=50, help="число статических препятствий")
    ap.add_argument("--n-dynamic", type=int, default=6, help="число динамических препятствий")
    ap.add_argument("--preview", action="store_true", help="сохранить PNG вида сверху рядом с JSON")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.arena:
        cfg["env"]["arena"] = args.arena
    rng = np.random.default_rng(args.seed)
    sx, sy = args.spawn
    # зона взлёта: столб свободного пространства над точкой спавна
    protected = [[sx, sy, z] for z in np.arange(0.5, cfg["env"]["z_max"] + 0.01, 0.5)]
    cfg2 = {**cfg, "env": {**cfg["env"], "start_clearance": 2.5},
            "worldgen": {**cfg["worldgen"], "n_static": [args.n_static, args.n_static],
                         "n_dynamic": [args.n_dynamic, args.n_dynamic]}}
    scene = generate_scene(rng, args.difficulty, cfg2, protected=protected, name=args.name)
    scene.meta.update({"seed": args.seed, "spawn": [sx, sy, 0.0]})

    sdf_path = os.path.expanduser(args.sdf)
    json_path = os.path.expanduser(args.json)
    for p in (sdf_path, json_path):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(scene_to_sdf(scene, args.name, os.path.basename(json_path)))
    scene.save(json_path)
    print(f"SDF:  {sdf_path}")
    print(f"JSON: {json_path}")
    print("Состав:", scene.counts())
    if args.preview:
        from uav_nav.viz import draw_scene_top
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        draw_scene_top(ax, scene, t=0.0)
        ax.plot(sx, sy, "o", color="#1f78b4", ms=9, label="спавн")
        ax.legend(fontsize=7, loc="upper left", ncol=2)
        ax.set_title(args.name)
        png = os.path.splitext(json_path)[0] + ".png"
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print(f"PNG:  {png}")


if __name__ == "__main__":
    main()
