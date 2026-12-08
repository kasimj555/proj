"""Архитектура сети: CNN по стеку кадров глубины + MLP по вектору состояния.

  depth (3×24×32) → Conv5×5/2(32) → Conv3×3/2(64) → Conv3×3/1(64) → FC(128)
  state (12)      → FC(64) → FC(64)
  concat(192) → актор [128,128] → 4 действия (гауссова политика, tanh не нужен:
                                              среда сама обрезает до [-1,1])
              → критик [128,128] → V(s)
Около 0.45 млн параметров: инференс < 1 мс на CPU, поэтому в ROS-ноде GPU не нужен.
"""
from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class DepthStateExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, cnn_dim: int = 128, state_dim: int = 64):
        depth_space = observation_space["depth"]
        state_space = observation_space["state"]
        super().__init__(observation_space, features_dim=cnn_dim + state_dim)
        c, h, w = depth_space.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        self.cnn_head = nn.Sequential(nn.Linear(n_flat, cnn_dim), nn.ELU())
        self.state_mlp = nn.Sequential(
            nn.Linear(state_space.shape[0], state_dim), nn.ELU(),
            nn.Linear(state_dim, state_dim), nn.ELU(),
        )

    def forward(self, obs: dict) -> torch.Tensor:
        # 1 − depth: близкие препятствия дают большие активации
        d = 1.0 - obs["depth"]
        return torch.cat([self.cnn_head(self.cnn(d)), self.state_mlp(obs["state"])], dim=1)


def policy_kwargs(cfg: dict) -> dict:
    return dict(
        features_extractor_class=DepthStateExtractor,
        features_extractor_kwargs=dict(cnn_dim=128, state_dim=64),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=nn.ELU,
        log_std_init=float(cfg["train"]["log_std_init"]),
        ortho_init=True,
    )
