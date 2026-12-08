#!/usr/bin/env python3
"""Сводная таблица сравнения методов из нескольких results/*/summary.json.

  python scripts/make_table.py results/reactive_d1 results/rl_d1 results/rl_astar \
      --names "Реактивный (VFH)" "RL (PPO)" "RL + A*" --out results/table
→ table.md (Markdown), table.tex (LaTeX booktabs), table.csv
"""
import argparse
import json
import math
import os

import pandas as pd


def fmt(m, s=None, p=2, pct=False):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "—"
    if pct:
        return f"{100 * m:.1f}"
    return f"{m:.{p}f}" if s is None or math.isnan(s) else f"{m:.{p}f} ± {s:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--out", default="results/table")
    args = ap.parse_args()
    names = args.names or [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    rows = []
    for d, n in zip(args.dirs, names):
        s = json.load(open(os.path.join(d, "summary.json")))
        lo, hi = s["success_ci95"]
        rows.append({
            "Метод": n,
            "N": s["episodes"],
            "Успех, %": f"{fmt(s['success_rate'], pct=True)} [{100 * lo:.0f}–{100 * hi:.0f}]",
            "Столкн., %": fmt(s["collision_rate"], pct=True),
            "Таймаут, %": fmt(s["timeout_rate"], pct=True),
            "Потолок, %": fmt(s["out_of_bounds_rate"], pct=True),
            "SPL": fmt(s.get("spl_mean"), p=3),
            "Время, с": fmt(s["time_s_mean"], s["time_s_std"], 1),
            "Путь/прямая": fmt(s["path_ratio_mean"], s["path_ratio_std"]),
            "V ср., м/с": fmt(s["mean_speed_mean"], s["mean_speed_std"]),
            "Мин. зазор, м": fmt(s["min_clearance_m_mean"], s["min_clearance_m_std"]),
            "‖Δa‖": fmt(s["action_rate_mean"], p=3),
        })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out + ".csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    def tex(v):
        return str(v).replace("%", r"\%").replace("±", r"$\pm$").replace("‖Δa‖", r"$\|\Delta a\|$")
    tx = [r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\toprule",
          " & ".join(tex(c) for c in cols) + r" \\", r"\midrule"]
    tx += [" & ".join(tex(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    tx += [r"\bottomrule", r"\end{tabular}"]
    with open(args.out + ".tex", "w") as f:
        f.write("\n".join(tx) + "\n")
    print(df.to_string(index=False))
    print(f"\nСохранено: {args.out}.md / .tex / .csv")


if __name__ == "__main__":
    main()
