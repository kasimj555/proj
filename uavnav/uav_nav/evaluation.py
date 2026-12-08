"""Прогон эпизодов в векторной среде и агрегирование метрик (используется и при
периодической оценке во время обучения, и в scripts/evaluate.py)."""
from __future__ import annotations

import math

import numpy as np


def run_episodes(policy, venv, n_episodes: int, seed: int = 12345, deterministic: bool = True,
                 record: int = 0, verbose: bool = False):
    """Каждая из n сред проходит ровно ceil(n_episodes/n) эпизодов с фиксированным
    зерном → результат воспроизводим и не зависит от скорости процессов."""
    n = venv.num_envs
    per_env = math.ceil(n_episodes / n)
    venv.seed(seed)
    if record:
        venv.env_method("set_record", True)
    obs = venv.reset()
    counts = [0] * n
    results, recorded = [], []
    while min(counts) < per_env:
        actions, _ = policy.predict(obs, deterministic=deterministic)
        obs, _, dones, infos = venv.step(actions)
        for i, (d, info) in enumerate(zip(dones, infos)):
            if not d or counts[i] >= per_env:
                continue
            m = dict(info["episode_metrics"])
            m["env"], m["ep"] = i, counts[i]
            results.append(m)
            counts[i] += 1
            if record and "trajectory" in info and len(recorded) < record:
                recorded.append({k: info[k] for k in ("trajectory", "scene", "start", "goal",
                                                       "sim_t_end", "path")}
                                | {"outcome": m["outcome"]})
            if verbose:
                print(f"  [{len(results):4d}/{per_env * n}] env{i} ep{m['ep']}: {m['outcome']:<13} "
                      f"t={m['time_s']:5.1f}s L={m['path_length_m']:5.1f}m", flush=True)
    if record:
        venv.env_method("set_record", False)
    results.sort(key=lambda r: (r["ep"], r["env"]))
    return results, recorded


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _ms(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return math.nan, math.nan
    return float(v.mean()), float(v.std())


def summarize(results: list[dict]) -> dict:
    n = len(results)
    out = {"episodes": n}
    for k in ("success", "collision", "timeout", "out_of_bounds"):
        c = int(sum(r[k] for r in results))
        out[f"{k}_rate"] = c / n if n else math.nan
    ns = int(sum(r["success"] for r in results))
    out["success_ci95"] = wilson(ns, n)
    succ = [r for r in results if r["success"] > 0]
    for k in ("time_s", "path_length_m", "path_ratio", "mean_speed"):
        out[f"{k}_mean"], out[f"{k}_std"] = _ms([r[k] for r in succ])
    for k in ("min_clearance_m", "mean_clearance_m", "action_rate", "mean_jerk"):
        out[f"{k}_mean"], out[f"{k}_std"] = _ms([r[k] for r in results])
    spl = [r["spl"] for r in results if np.isfinite(r.get("spl", math.nan))]
    out["spl_mean"] = float(np.mean(spl)) if spl else math.nan
    return out


def format_summary(s: dict, title: str = "") -> str:
    lo, hi = s["success_ci95"]
    lines = [f"### {title}" if title else "",
             f"эпизодов: {s['episodes']}",
             f"успех:        {100 * s['success_rate']:.1f}%  (95% ДИ {100 * lo:.1f}–{100 * hi:.1f}%)",
             f"столкновения: {100 * s['collision_rate']:.1f}%   таймаут: {100 * s['timeout_rate']:.1f}%   "
             f"выход за потолок: {100 * s['out_of_bounds_rate']:.1f}%",
             f"SPL:          {s['spl_mean']:.3f}",
             f"время (усп.): {s['time_s_mean']:.1f} ± {s['time_s_std']:.1f} с",
             f"путь/прямая:  {s['path_ratio_mean']:.2f} ± {s['path_ratio_std']:.2f}",
             f"ср. скорость: {s['mean_speed_mean']:.2f} ± {s['mean_speed_std']:.2f} м/с",
             f"мин. зазор:   {s['min_clearance_m_mean']:.2f} ± {s['min_clearance_m_std']:.2f} м",
             f"гладкость ‖Δa‖: {s['action_rate_mean']:.3f}   рывок: {s['mean_jerk_mean']:.1f} м/с³"]
    return "\n".join(x for x in lines if x)
