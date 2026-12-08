"""Рисунки для статьи: вид сверху сцены с траекториями и профиль высоты."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

from .scene import Scene  # noqa: E402

KIND_COLORS = {
    "boundary": "#555555", "column": "#4c6a92", "post": "#4c6a92", "stump": "#7f9cc0",
    "low_block": "#9fbf8f", "beam": "#c9a26b", "window_wall": "#8c6d62", "gate": "#b07aa1",
    "platform": "#e0b84f", "box": "#999999", "sphere": "#999999",
}
OUTCOME_COLORS = {"success": "#1a9850", "collision": "#d73027", "timeout": "#fc8d59",
                  "out_of_bounds": "#7b3294"}


def _box_corners(c, size, yaw):
    hx, hy = size[0] / 2, size[1] / 2
    pts = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    cy, sy = math.cos(yaw), math.sin(yaw)
    R = np.array([[cy, -sy], [sy, cy]])
    return pts @ R.T + np.asarray(c[:2])


def draw_scene_top(ax, scene: Scene, t: float | None = None, legend: bool = True):
    seen = set()
    for b in scene.boxes:
        col = KIND_COLORS.get(b.kind, "#999999")
        # прозрачность по высоте нижней грани: «висящие» объекты бледнее
        bottom = b.center[2] - b.size[2] / 2
        alpha = 0.85 if bottom < 0.3 else 0.45
        lab = b.kind if (legend and b.kind not in seen and b.kind != "boundary") else None
        seen.add(b.kind)
        ax.add_patch(Polygon(_box_corners(b.center, b.size, b.yaw), closed=True, fc=col,
                             ec="k", lw=0.3, alpha=alpha, label=lab))
    for c in scene.cylinders:
        col = KIND_COLORS.get(c.kind, "#999999")
        lab = c.kind if (legend and c.kind not in seen) else None
        seen.add(c.kind)
        ax.add_patch(Circle(c.xy, c.radius, fc=col, ec="k", lw=0.3, alpha=0.85, label=lab))
    for i, d in enumerate(scene.dynamic):
        ts = np.linspace(0, d.period, 80)
        tr = np.array([d.position(x) for x in ts])
        ax.plot(tr[:, 0], tr[:, 1], ls="--", lw=0.8, color="#e7298a",
                label="dynamic path" if (legend and i == 0) else None)
        if t is not None:
            p = d.position(t)
            ax.add_patch(Circle(p[:2], d.bounding_radius(), fc="#e7298a", alpha=0.6))
    xmin, xmax, ymin, ymax = scene.bounds
    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    ax.set_ylim(ymin - 0.5, ymax + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")


def draw_trajectory(ax, traj, start, goal, outcome="success", color_by_z=True, path=None):
    traj = np.asarray(traj)
    if path is not None:
        ax.plot(path[:, 0], path[:, 1], color="#666666", lw=1.0, ls=":", label="global path")
    if color_by_z and len(traj) > 1:
        sc = ax.scatter(traj[:, 0], traj[:, 1], c=traj[:, 2], s=4, cmap="viridis", vmin=0, vmax=5, zorder=5)
    else:
        sc = None
        ax.plot(traj[:, 0], traj[:, 1], color=OUTCOME_COLORS.get(outcome, "k"), lw=1.5, zorder=5)
    ax.plot(*start[:2], "o", color="#1f78b4", ms=7, zorder=6)
    ax.plot(*goal[:2], "*", color=OUTCOME_COLORS.get(outcome, "k"), ms=13, mec="k", zorder=6)
    if outcome == "collision":
        ax.plot(*traj[-1, :2], "x", color="#d73027", ms=10, mew=2.5, zorder=7)
    return sc


def episode_figure(scene_dict, traj, start, goal, outcome, title="", path=None, t_end=None):
    scene = Scene.from_dict(scene_dict) if isinstance(scene_dict, dict) else scene_dict
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    draw_scene_top(ax1, scene, t=t_end)
    sc = draw_trajectory(ax1, traj, start, goal, outcome, path=path)
    if sc is not None:
        fig.colorbar(sc, ax=ax1, fraction=0.04, label="высота, м")
    ax1.legend(loc="upper left", fontsize=6, ncol=2, framealpha=0.8)
    ax1.set_title(title or outcome)
    traj = np.asarray(traj)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))])
    ax2.plot(s, traj[:, 2], color=OUTCOME_COLORS.get(outcome, "k"))
    ax2.axhline(scene.z_max, color="k", ls="--", lw=0.8, label="потолок z_max")
    ax2.axhline(0.4, color="k", ls=":", lw=0.8, label="z_min")
    ax2.set_xlabel("пройденный путь (гориз.), м")
    ax2.set_ylabel("высота, м")
    ax2.set_ylim(0, scene.z_max + 0.8)
    ax2.legend(fontsize=7)
    ax2.set_title("профиль высоты")
    fig.tight_layout()
    return fig


def grid_figure(episodes, ncols=3, title=""):
    """episodes: список dict(scene, trajectory, start, goal, outcome, path, sim_t_end)."""
    n = len(episodes)
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        e = episodes[k]
        scene = Scene.from_dict(e["scene"]) if isinstance(e["scene"], dict) else e["scene"]
        draw_scene_top(ax, scene, t=e.get("sim_t_end"), legend=False)
        draw_trajectory(ax, e["trajectory"], e["start"], e["goal"], e["outcome"], color_by_z=False,
                        path=e.get("path"))
        ax.set_title(e["outcome"], color=OUTCOME_COLORS.get(e["outcome"], "k"), fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
