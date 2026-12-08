#!/usr/bin/env python3
"""Оценка политики в быстром симуляторе → таблицы для статьи.

Примеры:
  # RL-модель на 200 случайных сценах максимальной сложности
  python scripts/evaluate.py --model runs/ppo_v1/best_model.zip --episodes 200 --out results/rl_d1

  # классический реактивный алгоритм на тех же сценах (те же зёрна → те же сцены)
  python scripts/evaluate.py --model reactive --episodes 200 --out results/reactive_d1

  # на карте мира Gazebo (неизвестная для политики, если обучали на процедурных)
  python scripts/evaluate.py --model runs/ppo_v1/best_model.zip --scene worlds/SC7a_clutter_field_low.json --out results/rl_sc7a

  # RL + глобальный планировщик A* (демонстрация точки расширения)
  python scripts/evaluate.py --model runs/ppo_v1/best_model.zip --planner astar --out results/rl_astar

Результат в --out: episodes.csv (каждый эпизод), summary.json, summary.md, examples.png
Сводную таблицу по нескольким каталогам строит scripts/make_table.py.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from uav_nav.evaluation import format_summary, run_episodes, summarize  # noqa: E402
from uav_nav.runtime import load_cfg_for, load_policy, make_vec_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="путь к .zip или 'reactive'")
    ap.add_argument("--config", default=None, help="по умолчанию — config.yaml из каталога запуска")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--scene", default=None, help="JSON фиксированной сцены")
    ap.add_argument("--planner", default="direct", choices=["direct", "astar"])
    ap.add_argument("--no-ref", action="store_true", help="не считать A*-эталон (быстрее, без SPL)")
    ap.add_argument("--nominal", action="store_true", help="без рандомизации динамики/шума")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--n-envs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--stochastic", action="store_true", help="стохастическая политика вместо детерминированной")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_cfg_for(args.model, args.config)
    policy = load_policy(args.model, cfg)
    venv = make_vec_env(cfg, args.n_envs, seed=args.seed, scene_path=args.scene,
                        difficulty=args.difficulty, planner=args.planner,
                        compute_ref=not args.no_ref, randomize=not args.nominal)
    venv.env_method("set_difficulty", args.difficulty)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    res, rec = run_episodes(policy, venv, args.episodes, seed=args.seed,
                            deterministic=not args.stochastic, record=9, verbose=True)
    venv.close()
    s = summarize(res)
    s.update({"model": args.model, "difficulty": args.difficulty, "scene": args.scene,
              "planner": args.planner, "seed": args.seed, "wall_time_s": time.time() - t0})
    pd.DataFrame(res).to_csv(os.path.join(args.out, "episodes.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, default=float, ensure_ascii=False)
    title = f"{os.path.basename(args.model)} | d={args.difficulty} | {args.planner} | " \
            f"{os.path.basename(args.scene) if args.scene else 'процедурные сцены'}"
    txt = format_summary(s, title)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(txt + "\n")
    if rec:
        from uav_nav.viz import grid_figure
        fig = grid_figure(rec, ncols=3, title=title)
        fig.savefig(os.path.join(args.out, "examples.png"), dpi=130)
    print("\n" + txt)
    print(f"\nСохранено в {args.out}")


if __name__ == "__main__":
    main()
