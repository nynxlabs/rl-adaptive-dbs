"""SEA-DBS networks: actor, critic and predictive model (needs the `rl` extra: torch).

The paper gives no layers, widths or activations (arch.actor, arch.critic, arch.pred_model):
they all come from `SeaDbsConfig`.
"""
from __future__ import annotations

import torch
from torch import nn

from .config import SeaDbsConfig

_ACT = {"relu": nn.ReLU, "tanh": nn.Tanh}


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, activation: str) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), _ACT[activation]()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """pi_theta(s): outputs the logits log pi_theta(s), one per class (explore.logits.eq13)."""

    def __init__(self, cfg: SeaDbsConfig):
        super().__init__()
        self.net = mlp(cfg.obs_dim, cfg.actor_hidden, cfg.n_classes, cfg.activation)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class Critic(nn.Module):
    """Q_phi(s, a) (algo.backbone); the action joins the state at the input (arch.critic,
    `critic_action_at="input"`)."""

    def __init__(self, cfg: SeaDbsConfig):
        super().__init__()
        self.net = mlp(cfg.obs_dim + cfg.n_classes, cfg.critic_hidden, 1, cfg.activation)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1))


class PredictiveModel(nn.Module):
    """r̂_t = f_theta(s_t, a_t) (algo.pred_model.eq8), a separate network (algo.pred_params
    reading 1; reading 2 raises in the config)."""

    def __init__(self, cfg: SeaDbsConfig):
        super().__init__()
        self.net = mlp(cfg.obs_dim + cfg.n_classes, cfg.pred_hidden, 1, cfg.activation)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1))


def initialize(module: nn.Module, scheme: str) -> None:
    """train.init: 'torch_default' keeps PyTorch's own init; 'xavier_uniform' redraws weights."""
    if scheme == "xavier_uniform":
        for m in module.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
