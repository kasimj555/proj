#!/usr/bin/env python3
"""Подробная визуализация отдельных эпизодов: вид сверху + профиль высоты (PNG/PDF)
и, по желанию, анимация (GIF): карта с дроном + то, что видит камера политики.

  python scripts/visualize.py --model runs/ppo_v1/best_model.zip --episodes 4 --out media/demo
  python scripts/visualize.py --model runs/ppo_v1/best_model.zip --seed 5 --gif --out media/demo
  python scripts/visualize.py --model reactive --scene worlds/SC7a_clutter_field_low.json --out media/sc7a
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from uav_nav.env import UAVNavEnv  # noqa: E402
from uav_nav.runtime import load_cfg_for, load_policy  # noqa: E402
from uav_nav.viz import draw_scene_top, episode_figure  # noqa: E402


def run(env, policy, seed, keep_frames):
    obs, _ = env.reset(seed=seed)
    frames = []
    done = False
    while not done:
        a, _ = policy.predict({k: v[None] for k, v in obs.items()}, deterministic=True)
        obs, _, te, tr, info = env.step(a[0])
        done = te or tr
        if keep_frames:
            frames.append((env.dyn.pos.copy(), env.dyn.yaw, env.t, env.last_depth.copy()))
    return info, frames


def make_gif(env, info, frames, path, stride=3):
    scene = env.geo.scene
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    draw_scene_top(ax1, scene, legend=False)
    traj = np.array([f[0] for f in frames])
    ax1.plot(*info["goal"][:2], "*", ms=14, color="#1a9850", mec="k")
    line, = ax1.plot([], [], "-", color="#d73027", lw=1.6)
    drone = Circle((0, 0), env.radius, fc="#1f78b4", ec="k", zorder=8)
    ax1.add_patch(drone)
    head, = ax1.plot([], [], "-", color="k", lw=2, zorder=9)
    dyn_patches = [Circle((0, 0), d.bounding_radius(), fc="#e7298a", alpha=0.7) for d in scene.dynamic]
    for p in dyn_patches:
        ax1.add_patch(p)
    im = ax2.imshow(frames[0][3], cmap="magma_r", vmin=0, vmax=env.cam.max_range)
    fig.colorbar(im, ax=ax2, fraction=0.035, label="глубина, м")
    ax2.set_title("вход политики (камера глубины)")
    ax2.axis("off")
    title = ax1.set_title("")

    def upd(k):
        k = min(k * stride, len(frames) - 1)
        pos, yaw, t, depth = frames[k]
        line.set_data(traj[:k + 1, 0], traj[:k + 1, 1])
        drone.center = pos[:2]
        head.set_data([pos[0], pos[0] + 1.2 * np.cos(yaw)], [pos[1], pos[1] + 1.2 * np.sin(yaw)])
        for p, d in zip(dyn_patches, scene.dynamic):
            p.center = d.position(t)[:2]
        im.set_data(depth)
        title.set_text(f"t = {k * env.dt:4.1f} с   z = {pos[2]:.1f} м")
        return [line, drone, head, im, title] + dyn_patches

    n = (len(frames) + stride - 1) // stride
    anim = FuncAnimation(fig, upd, frames=n, blit=False)
    anim.save(path, writer=PillowWriter(fps=int(round(1 / (env.dt * stride)))), dpi=72)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--planner", default="direct", choices=["direct", "astar"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--out", default="media/vis")
    args = ap.parse_args()

    cfg = load_cfg_for(args.model, args.config)
    policy = load_policy(args.model, cfg)
    env = UAVNavEnv(cfg=cfg, difficulty=args.difficulty, scene_path=args.scene, planner=args.planner)
    env.set_record(True)
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.episodes):
        seed = args.seed + i
        info, frames = run(env, policy, seed, keep_frames=args.gif)
        m = info["episode_metrics"]
        title = (f"seed {seed}: {m['outcome']}, {m['time_s']:.1f} с, путь {m['path_length_m']:.1f} м "
                 f"(×{m['path_ratio']:.2f}), мин. зазор {m['min_clearance_m']:.2f} м")
        fig = episode_figure(info["scene"], info["trajectory"], info["start"], info["goal"], m["outcome"],
                             title=title, path=info.get("path"), t_end=info.get("sim_t_end"))
        base = os.path.join(args.out, f"episode_seed{seed}")
        fig.savefig(base + ".png", dpi=140)
        fig.savefig(base + ".pdf")
        plt.close(fig)
        if args.gif:
            make_gif(env, info, frames, base + ".gif")
        print(title)
    print(f"Сохранено в {args.out}")


if __name__ == "__main__":
    main()
