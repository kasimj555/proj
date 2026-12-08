"""Общие функции для скриптов: создание векторных сред, загрузка политики и её конфига."""
from __future__ import annotations

import glob
import os
import re

from .config import load_config


def find_config_for_model(model_path: str) -> str | None:
    """Ищет config.yaml рядом с моделью или в родительских каталогах (каталог запуска)."""
    d = os.path.dirname(os.path.abspath(model_path))
    for _ in range(4):
        c = os.path.join(d, "config.yaml")
        if os.path.isfile(c):
            return c
        d = os.path.dirname(d)
    return None


def load_cfg_for(model: str | None, config: str | None) -> dict:
    if config:
        return load_config(config)
    if model and model not in ("reactive",) and os.path.exists(model):
        c = find_config_for_model(model)
        if c:
            return load_config(c)
    return load_config()


def make_env_fn(cfg, rank: int, seed: int, scene_path=None, difficulty=None, planner="direct",
                compute_ref=False, randomize=True):
    def _init():
        from .env import UAVNavEnv
        env = UAVNavEnv(cfg=cfg, difficulty=difficulty, scene_path=scene_path, planner=planner,
                        compute_ref=compute_ref, randomize=randomize)
        env.reset(seed=seed + 1000 * rank)
        return env
    return _init


def make_vec_env(cfg, n_envs: int, seed: int, **kw):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    fns = [make_env_fn(cfg, i, seed, **kw) for i in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="forkserver")


def load_policy(model: str, cfg: dict, device: str = "cpu"):
    """'reactive' → классический алгоритм; иначе путь к .zip модели SB3."""
    if model == "reactive":
        from .baselines import ReactiveDepthPolicy
        return ReactiveDepthPolicy(cfg)
    import numpy as np
    from gymnasium import spaces
    from stable_baselines3 import PPO

    from .observation import ObservationBuilder
    # Объекты, сохранённые в .zip через pickle, привязаны к версии numpy обучения
    # (1.x и 2.x несовместимы). Для инференса они не нужны — подставляем свои/None.
    custom = {
        "observation_space": ObservationBuilder(cfg).observation_space,
        "action_space": spaces.Box(-1.0, 1.0, (4,), np.float32),
        "lr_schedule": lambda _: 0.0,
        "learning_rate": 0.0,
        "clip_range": lambda _: 0.2,
        "_last_obs": None,
        "_last_original_obs": None,
        "_last_episode_starts": None,
        "ep_info_buffer": None,
    }
    return PPO.load(model, device=device, custom_objects=custom)


def latest_checkpoint(run_dir: str):
    files = glob.glob(os.path.join(run_dir, "checkpoints", "model_*_steps.zip"))
    if not files:
        return None, None
    best = max(files, key=lambda f: int(re.search(r"model_(\d+)_steps", f).group(1)))
    steps = int(re.search(r"model_(\d+)_steps", best).group(1))
    vn = os.path.join(run_dir, "checkpoints", f"model_vecnormalize_{steps}_steps.pkl")
    return best, (vn if os.path.exists(vn) else None)
