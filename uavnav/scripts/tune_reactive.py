#!/usr/bin/env python3
"""Настройка параметров реактивного алгоритма (базовая линия для статьи).

Чтобы сравнение RL с классикой было честным, базовая линия настраивается так же
тщательно, как и метод. Схема:
  1. случайный поиск: --configs наборов параметров + набор по умолчанию, каждый на
     ОДНИХ И ТЕХ ЖЕ сценах (--episodes на каждую сложность из --difficulties);
  2. перепроверка --top лучших на НОВЫХ сценах (--confirm-episodes) — защита от
     выбора набора, которому просто повезло на первой выборке;
  3. лучший набор → <out>/best.yaml (раздел reactive конфига).

Сцены настройки (зерно --seed) не пересекаются со сценами итоговой оценки
(scripts/evaluate.py, зерно 2024 по умолчанию).

  python scripts/tune_reactive.py --out results/reactive_tuning
  python scripts/evaluate.py --model reactive --config results/reactive_tuning/best.yaml \
      --episodes 300 --out results/reactive_tuned_d1
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from uav_nav.baselines import DEFAULT_PARAMS, ReactiveDepthPolicy  # noqa: E402
from uav_nav.config import load_config  # noqa: E402
from uav_nav.evaluation import run_episodes, summarize  # noqa: E402
from uav_nav.runtime import make_vec_env  # noqa: E402

SPACE = {
    "safe_dist": [1.5, 2.0, 2.5, 3.0, 3.5],
    "inflate": [0.5, 0.65, 0.8, 1.0],
    "k_yaw": [1.0, 1.5, 2.0, 2.5],
    "k_up": [0.5, 1.0, 1.5, 2.5],
    "speed_scale": [0.5, 0.65, 0.8, 1.0],
    "blocked_climb": [0.0, 0.3],
}


def evaluate_params(cfg, params, venv, difficulties, n_eps, seed):
    pol = ReactiveDepthPolicy(cfg, **params)
    row = dict(params)
    succ, coll = [], []
    for d in difficulties:
        venv.env_method("set_difficulty", d)
        res, _ = run_episodes(pol, venv, n_eps, seed=seed + int(round(d * 1000)))
        s = summarize(res)
        row[f"success_d{d}"] = s["success_rate"]
        row[f"collision_d{d}"] = s["collision_rate"]
        row[f"ceiling_d{d}"] = s["out_of_bounds_rate"]
        row[f"timeout_d{d}"] = s["timeout_rate"]
        succ.append(s["success_rate"])
        coll.append(s["collision_rate"])
    row["success"] = float(np.mean(succ))
    row["collision"] = float(np.mean(coll))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--configs", type=int, default=48, help="число случайных наборов параметров")
    ap.add_argument("--episodes", type=int, default=48, help="эпизодов на сложность на этапе поиска")
    ap.add_argument("--difficulties", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--confirm-episodes", type=int, default=150, help="эпизодов на сложность при перепроверке")
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--n-envs", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default="results/reactive_tuning")
    args = ap.parse_args()

    cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    keys = list(SPACE)
    grid = list(itertools.product(*[SPACE[k] for k in keys]))
    picks = rng.choice(len(grid), size=min(args.configs, len(grid)), replace=False)
    candidates = [{k: DEFAULT_PARAMS[k] for k in keys}] + [dict(zip(keys, grid[i])) for i in picks]

    venv = make_vec_env(cfg, args.n_envs, seed=args.seed)
    t0 = time.time()
    print(f"Этап 1: {len(candidates)} наборов × {len(args.difficulties)} сложности × {args.episodes} эпизодов, "
          f"сред: {args.n_envs}", flush=True)
    rows = []
    for k, p in enumerate(candidates):
        r = evaluate_params(cfg, p, venv, args.difficulties, args.episodes, args.seed)
        r["is_default"] = k == 0
        rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "search.csv"), index=False)
        print(f"  [{k + 1:3d}/{len(candidates)}] успех {100 * r['success']:5.1f}%  столкн. {100 * r['collision']:5.1f}%  "
              f"{'(по умолчанию) ' if k == 0 else ''}{p}  — {time.time() - t0:.0f} c", flush=True)

    df = pd.DataFrame(rows).sort_values(["success", "collision"], ascending=[False, True])
    top = df.head(args.top)
    if not bool(df.iloc[0]["is_default"]) and not top["is_default"].any():
        top = pd.concat([top, df[df["is_default"]]])        # набор по умолчанию — для сравнения

    print(f"\nЭтап 2: перепроверка {len(top)} наборов на новых сценах ({args.confirm_episodes} эп./сложность)",
          flush=True)
    confirm = []
    for _, r in top.iterrows():
        p = {k: r[k] for k in keys}
        c = evaluate_params(cfg, p, venv, args.difficulties, args.confirm_episodes, args.seed + 500000)
        c["is_default"] = bool(r["is_default"])
        c["search_success"] = r["success"]
        confirm.append(c)
        print(f"  успех {100 * c['success']:5.1f}% (на поиске {100 * r['success']:5.1f}%)  "
              f"столкн. {100 * c['collision']:5.1f}%  {p}", flush=True)
    venv.close()

    cdf = pd.DataFrame(confirm).sort_values(["success", "collision"], ascending=[False, True])
    cdf.to_csv(os.path.join(args.out, "confirm.csv"), index=False)
    best = cdf.iloc[0]
    best_params = {k: float(best[k]) for k in keys}
    with open(os.path.join(args.out, "best.yaml"), "w") as f:
        yaml.safe_dump({"reactive": best_params}, f, sort_keys=False)
    dflt = cdf[cdf["is_default"]]
    print("\nЛучший набор:", best_params)
    for d in args.difficulties:
        line = f"  d={d}: успех {100 * best[f'success_d{d}']:.1f}%, столкн. {100 * best[f'collision_d{d}']:.1f}%, " \
               f"потолок {100 * best[f'ceiling_d{d}']:.1f}%"
        if len(dflt):
            line += f"   (по умолчанию: успех {100 * dflt.iloc[0][f'success_d{d}']:.1f}%)"
        print(line)
    print(f"\nСохранено: {args.out}/best.yaml, search.csv, confirm.csv ({time.time() - t0:.0f} c)")
    print(f"Итоговая оценка:\n  python scripts/evaluate.py --model reactive --config {args.out}/best.yaml "
          f"--episodes 300 --out results/reactive_tuned_d1")


if __name__ == "__main__":
    main()
