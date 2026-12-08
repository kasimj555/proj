#!/usr/bin/env python3
"""Кривые обучения для статьи из runs/<name>/progress*.csv.

  python scripts/plot_training.py runs/ppo_v1
  python scripts/plot_training.py runs/ppo_v1 runs/ppo_sc7a --labels "процедурные сцены" "одна карта" --out figures/
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def load_progress(run_dir):
    parts = sorted(glob.glob(os.path.join(run_dir, "progress_part*.csv"))) + \
        [os.path.join(run_dir, "progress.csv")]
    dfs = [pd.read_csv(p) for p in parts if os.path.exists(p) and os.path.getsize(p) > 0]
    df = pd.concat(dfs, ignore_index=True)
    return df.sort_values("time/total_timesteps").drop_duplicates("time/total_timesteps")


def smooth(s, w):
    return s.rolling(w, min_periods=1).mean()


PANELS = [
    ("rollout/success_rate", "успех (обучение)"),
    ("rollout/collision_rate", "столкновения (обучение)"),
    ("curriculum/difficulty", "сложность куррикулума"),
    ("rollout/ep_rew_mean", "средняя награда эпизода"),
    ("eval_max/success_rate", "успех, оценка d=1.0"),
    ("eval_max/collision_rate", "столкновения, оценка d=1.0"),
    ("rollout/mean_speed", "средняя скорость, м/с"),
    ("rollout/min_clearance", "мин. зазор, м"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--out", default=None, help="каталог для рисунков (по умолчанию runs/<первый>/figures)")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(os.path.normpath(r)) for r in args.runs]
    out = args.out or os.path.join(args.runs[0], "figures")
    os.makedirs(out, exist_ok=True)
    data = [load_progress(r) for r in args.runs]

    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (key, title) in zip(axes.ravel(), PANELS):
        for df, lab in zip(data, labels):
            if key not in df:
                continue
            d = df[["time/total_timesteps", key]].dropna()
            if d.empty:
                continue
            x = d["time/total_timesteps"] / 1e6
            y = d[key] if key.startswith(("eval", "curriculum")) else smooth(d[key], args.smooth)
            ax.plot(x, y, label=lab, marker="o" if key.startswith("eval") else None, ms=3)
        ax.set_title(title)
        ax.set_xlabel("шаги среды, млн")
        ax.grid(alpha=0.3)
        if "rate" in key or "success" in key or "spl" in key or "difficulty" in key:
            ax.set_ylim(-0.02, 1.02)
    axes[0, 0].legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"training_curves.{ext}"), dpi=150)
    print(f"Сохранено: {out}/training_curves.png|pdf")


if __name__ == "__main__":
    main()
