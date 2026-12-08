#!/usr/bin/env python3
"""Обучение политики облёта препятствий (PPO, Stable-Baselines3).

Примеры:
  python scripts/train.py --name ppo_v1                      # с нуля, всё по умолчанию
  python scripts/train.py --name ppo_v1 --resume             # продолжить с последнего чекпоинта
  python scripts/train.py --name quick --timesteps 300000    # короткий тест
  python scripts/train.py --name sc7a_only --scene worlds/SC7a_clutter_field_low.json  # абляция: одна карта

Что появляется в runs/<name>/:
  config.yaml            — конфиг этого запуска (нужен оценке и ROS-ноде)
  run_info.json          — параметры запуска, версии библиотек
  progress.csv           — все метрики по итерациям (для графиков статьи)
  tb/                    — логи TensorBoard
  checkpoints/           — model_<шаги>_steps.zip + статистика нормализации наград
  best_model.zip         — лучшая модель по оценке на максимальной сложности
  final_model.zip
  curriculum.json        — текущая сложность (для --resume)
  media/eval_<шаги>.png  — траектории на оценочных сценах (видно, как учится дрон)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # среды в процессах — без конкуренции потоков BLAS
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback  # noqa: E402
from stable_baselines3.common.logger import Figure, configure  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize  # noqa: E402

from uav_nav.config import load_config, save_config  # noqa: E402
from uav_nav.evaluation import format_summary, run_episodes, summarize  # noqa: E402
from uav_nav.policy import policy_kwargs  # noqa: E402
from uav_nav.runtime import latest_checkpoint, make_vec_env  # noqa: E402


class CurriculumCallback(BaseCallback):
    """Следит за исходами эпизодов обучения, логирует их и повышает сложность,
    когда доля успехов в скользящем окне превышает порог."""

    def __init__(self, cfg, run_dir, difficulty, enabled=True):
        super().__init__()
        cc = cfg["curriculum"]
        self.cc = cc
        self.run_dir = run_dir
        self.difficulty = float(difficulty)
        self.enabled = enabled
        self.window = deque(maxlen=int(cc["window"]))
        self.since_change = 0
        self.episodes = 0
        self.recent = deque(maxlen=200)
        self.history = []

    def _on_training_start(self):
        self.training_env.env_method("set_difficulty", self.difficulty)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "episode_metrics" in info:
                m = info["episode_metrics"]
                self.window.append(m["outcome"])
                self.recent.append(m)
                self.episodes += 1
                self.since_change += 1
        if (self.enabled and len(self.window) >= self.window.maxlen
                and self.since_change >= self.cc["min_episodes"] and self.difficulty < self.cc["max"]):
            sr = sum(o == "success" for o in self.window) / len(self.window)
            if sr >= self.cc["success_threshold"]:
                self.difficulty = min(self.cc["max"], round(self.difficulty + self.cc["increment"], 4))
                self.training_env.env_method("set_difficulty", self.difficulty)
                self.history.append({"timesteps": int(self.num_timesteps), "difficulty": self.difficulty,
                                     "episodes": self.episodes})
                print(f"\n[curriculum] success {sr:.2f} ≥ {self.cc['success_threshold']} → "
                      f"сложность {self.difficulty:.2f} (шаг {self.num_timesteps})\n", flush=True)
                self.since_change = 0
                self.window.clear()
        return True

    def _on_rollout_end(self):
        self.logger.record("curriculum/difficulty", self.difficulty)
        self.logger.record("curriculum/episodes", self.episodes)
        if self.recent:
            R = list(self.recent)
            for k in ("success", "collision", "timeout", "out_of_bounds"):
                self.logger.record(f"rollout/{k}_rate", float(np.mean([r[k] for r in R])))
            succ = [r for r in R if r["success"] > 0]
            if succ:
                self.logger.record("rollout/path_ratio_success", float(np.mean([r["path_ratio"] for r in succ])))
                self.logger.record("rollout/time_success", float(np.mean([r["time_s"] for r in succ])))
            self.logger.record("rollout/mean_speed", float(np.mean([r["mean_speed"] for r in R])))
            mc = [r["min_clearance_m"] for r in R if np.isfinite(r["min_clearance_m"])]
            if mc:
                self.logger.record("rollout/min_clearance", float(np.mean(mc)))
            self.logger.record("rollout/action_rate", float(np.mean([r["action_rate"] for r in R])))
        self.save_state()

    def save_state(self):
        with open(os.path.join(self.run_dir, "curriculum.json"), "w") as f:
            json.dump({"difficulty": self.difficulty, "episodes": self.episodes,
                       "timesteps": int(self.num_timesteps), "history": self.history}, f, indent=1)


class PeriodicEval(BaseCallback):
    """Каждые eval_every шагов: детерминированная политика на фиксированных сценах
    (текущая сложность и максимальная), лучшая модель → best_model.zip,
    рисунок траекторий → media/ и TensorBoard (вкладка IMAGES)."""

    def __init__(self, cfg, run_dir, eval_every, n_episodes, n_envs, seed, scene_path, curriculum):
        super().__init__()
        self.cfg, self.run_dir = cfg, run_dir
        self.eval_every, self.n_episodes, self.n_envs = eval_every, n_episodes, n_envs
        self.seed, self.scene_path = seed, scene_path
        self.curriculum = curriculum
        self.last = 0
        self.best = -np.inf
        self.venv = None
        os.makedirs(os.path.join(run_dir, "media"), exist_ok=True)
        self.best_path = os.path.join(run_dir, "best_score.json")
        if os.path.exists(self.best_path):
            self.best = json.load(open(self.best_path))["score"]

    def _on_training_start(self):
        self.last = self.num_timesteps
        self.venv = make_vec_env(self.cfg, self.n_envs, seed=self.seed, scene_path=self.scene_path)

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last >= self.eval_every:
            self.last = self.num_timesteps
            self.evaluate()
        return True

    def evaluate(self):
        t0 = time.time()
        rows = {}
        for tag, d in (("current", self.curriculum.difficulty), ("max", 1.0)):
            self.venv.env_method("set_difficulty", d)
            res, rec = run_episodes(self.model, self.venv, self.n_episodes, seed=777,
                                    record=6 if tag == "max" else 0)
            s = summarize(res)
            rows[tag] = s
            for k in ("success_rate", "collision_rate", "timeout_rate", "spl_mean", "path_ratio_mean",
                      "time_s_mean", "min_clearance_m_mean"):
                if np.isfinite(s.get(k, np.nan)):
                    self.logger.record(f"eval_{tag}/{k}", s[k])
            if rec:
                from uav_nav.viz import grid_figure
                fig = grid_figure(rec, ncols=3,
                                  title=f"шаг {self.num_timesteps:,} — сложность 1.0, успех "
                                        f"{100 * s['success_rate']:.0f}%")
                fig.savefig(os.path.join(self.run_dir, "media", f"eval_{self.num_timesteps:09d}.png"), dpi=110)
                self.logger.record("eval_max/trajectories", Figure(fig, close=True),
                                   exclude=("stdout", "log", "json", "csv"))
        score = rows["max"]["success_rate"] - 0.5 * rows["max"]["collision_rate"]
        print(f"\n[eval] шаг {self.num_timesteps:,} ({time.time() - t0:.0f} c)\n"
              + format_summary(rows["max"], "сложность 1.0") + "\n", flush=True)
        if score > self.best:
            self.best = score
            self.model.save(os.path.join(self.run_dir, "best_model.zip"))
            json.dump({"score": score, "timesteps": int(self.num_timesteps), "summary": rows["max"]},
                      open(self.best_path, "w"), indent=1, default=float)
            print(f"[eval] новая лучшая модель (score={score:.3f}) → best_model.zip", flush=True)

    def _on_training_end(self):
        if self.venv is not None:
            self.venv.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="имя запуска → runs/<name>")
    ap.add_argument("--config", default=None, help="YAML с изменёнными параметрами")
    ap.add_argument("--timesteps", type=float, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", default=None, help="JSON фиксированной сцены (вместо генерации)")
    ap.add_argument("--difficulty", type=float, default=None, help="начальная сложность")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--resume", action="store_true", help="продолжить runs/<name> с последнего чекпоинта")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    run_dir = os.path.join(args.runs_dir, args.name)
    cfg_path = os.path.join(run_dir, "config.yaml")
    if args.resume:
        if not os.path.exists(cfg_path):
            sys.exit(f"нет {cfg_path} — нечего продолжать")
        cfg = load_config(cfg_path)
    else:
        if os.path.exists(os.path.join(run_dir, "progress.csv")):
            sys.exit(f"{run_dir} уже существует: используйте --resume или другое --name")
        cfg = load_config(args.config)
        os.makedirs(run_dir, exist_ok=True)
        save_config(cfg, cfg_path)

    tc = cfg["train"]
    total = int(args.timesteps or tc["total_timesteps"])
    n_envs = args.n_envs or tc["n_envs"] or max(2, min(12, (os.cpu_count() or 4) - 1))
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))

    difficulty = cfg["curriculum"]["start"] if args.difficulty is None else args.difficulty
    if args.no_curriculum and args.difficulty is None:
        difficulty = 1.0
    cur_file = os.path.join(run_dir, "curriculum.json")
    if args.resume and os.path.exists(cur_file):
        difficulty = json.load(open(cur_file))["difficulty"]

    print(f"Запуск: {run_dir} | сред: {n_envs} | шагов: {total:,} | сложность: {difficulty:.2f} | "
          f"device: {args.device}", flush=True)

    venv = make_vec_env(cfg, n_envs, seed=args.seed, scene_path=args.scene, difficulty=difficulty)
    venv = VecMonitor(venv)

    ckpt, vn_path = (latest_checkpoint(run_dir) if args.resume else (None, None))
    if vn_path:
        venv = VecNormalize.load(vn_path, venv)
        venv.training = True
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=tc["gamma"], clip_reward=10.0)

    lr0, lr1 = float(tc["learning_rate"]), float(tc["lr_final"])

    def lr_schedule(progress_remaining):
        return lr1 + (lr0 - lr1) * progress_remaining

    if ckpt:
        print(f"Продолжаю с {ckpt}", flush=True)
        model = PPO.load(ckpt, env=venv, device=args.device)
    else:
        model = PPO(
            "MultiInputPolicy", venv,
            n_steps=int(tc["n_steps"]), batch_size=int(tc["batch_size"]), n_epochs=int(tc["n_epochs"]),
            learning_rate=lr_schedule, gamma=float(tc["gamma"]), gae_lambda=float(tc["gae_lambda"]),
            clip_range=float(tc["clip_range"]), ent_coef=float(tc["ent_coef"]), vf_coef=float(tc["vf_coef"]),
            max_grad_norm=float(tc["max_grad_norm"]), target_kl=tc.get("target_kl"),
            policy_kwargs=policy_kwargs(cfg), seed=args.seed, device=args.device, verbose=1,
        )
    # SB3 перезаписывает progress.csv при каждом запуске — при продолжении сохраняем прежнюю часть
    prog = os.path.join(run_dir, "progress.csv")
    if args.resume and os.path.exists(prog):
        k = 1
        while os.path.exists(os.path.join(run_dir, f"progress_part{k}.csv")):
            k += 1
        os.rename(prog, os.path.join(run_dir, f"progress_part{k}.csv"))
    model.set_logger(configure(run_dir, ["stdout", "csv", "tensorboard"]))
    n_params = sum(p.numel() for p in model.policy.parameters())

    info = {"args": vars(args), "n_envs": n_envs, "total_timesteps": total, "params": n_params,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "sb3": stable_baselines3.__version__, "numpy": np.__version__},
            "host": platform.node(), "cuda": torch.cuda.is_available(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(run_dir, "run_info.json" if not args.resume else "run_info_resume.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"Параметров сети: {n_params:,}", flush=True)

    curriculum = CurriculumCallback(cfg, run_dir, difficulty, enabled=not args.no_curriculum)
    callbacks = CallbackList([
        curriculum,
        CheckpointCallback(save_freq=max(1, int(tc["checkpoint_every"]) // n_envs),
                           save_path=os.path.join(run_dir, "checkpoints"), name_prefix="model",
                           save_vecnormalize=True),
        PeriodicEval(cfg, run_dir, int(tc["eval_every"]), int(tc["eval_episodes"]),
                     n_envs=min(4, n_envs), seed=args.seed + 99, scene_path=args.scene,
                     curriculum=curriculum),
    ])

    remaining = total - model.num_timesteps
    try:
        model.learn(total_timesteps=max(remaining, 0), callback=callbacks,
                    reset_num_timesteps=not bool(ckpt), progress_bar=False)
    except KeyboardInterrupt:
        print("\nПрервано пользователем — сохраняю модель…", flush=True)
    finally:
        steps = int(model.num_timesteps)
        ck = os.path.join(run_dir, "checkpoints")
        os.makedirs(ck, exist_ok=True)
        model.save(os.path.join(run_dir, "final_model.zip"))
        model.save(os.path.join(ck, f"model_{steps}_steps.zip"))          # чтобы --resume начал отсюда
        venv.save(os.path.join(ck, f"model_vecnormalize_{steps}_steps.pkl"))
        venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
        curriculum.save_state()
        try:
            venv.close()
        except Exception:
            pass
        print(f"Сохранено в {run_dir} (шаг {steps:,})", flush=True)


if __name__ == "__main__":
    main()
