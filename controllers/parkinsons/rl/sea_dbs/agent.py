"""The SEA-DBS learner: Gumbel-Softmax exploration, replay, and the Alg. 1 update (needs torch).

Every stated piece cites its spec item; every gap comes from `SeaDbsConfig`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import SeaDbsConfig
from .networks import Actor, Critic, PredictiveModel, initialize


# ---------------------------------------------------------------- Gumbel-Softmax


def gumbel_noise(shape, generator: torch.Generator) -> torch.Tensor:
    """g_i = -log(-log(U_i)), U_i ~ Uniform(0, 1)  (explore.gumbel_noise.eq12).

    U is kept inside (eps, 1 - eps) so the logs stay finite (numerics only).
    """
    u = torch.rand(shape, generator=generator).clamp(1e-10, 1 - 1e-7)
    return -torch.log(-torch.log(u))


def relaxed_sample(logits: torch.Tensor, tau: float, generator: torch.Generator,
                   composition: str) -> torch.Tensor:
    """The relaxed action ã from the actor's logits.

    z_i = (log pi_i + g_i) / tau  (explore.logits.eq13), then Eq. (11)
    ã_i = exp(...) / Σ_j exp(...)  (explore.gs.eq11).
    explore.gs_composition: 'once' = softmax(z); 'literal_twice' = Eq. (11) applied to z as
    written, i.e. softmax((z + g') / tau) with fresh noise g'.
    """
    z = (logits + gumbel_noise(logits.shape, generator)) / tau
    if composition == "once":
        return F.softmax(z, dim=-1)
    return F.softmax((z + gumbel_noise(z.shape, generator)) / tau, dim=-1)


def one_hot(a: torch.Tensor, k: int) -> torch.Tensor:
    return F.one_hot(a.long(), k).float()


# ---------------------------------------------------------------- replay


class ReplayBuffer:
    """Ring buffer of transitions (train.buffer_size). Alg. 1 line 10 stores s_t, a_t, r_t,
    s_{t+1}, r̂_t and a_logits; we also keep the relaxed sample ã and a done flag."""

    def __init__(self, size: int, obs_dim: int, k: int):
        self.size, self.n, self.i = size, 0, 0
        self.s = np.zeros((size, obs_dim), np.float32)
        self.s2 = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.relaxed = np.zeros((size, k), np.float32)
        self.logits = np.zeros((size, k), np.float32)
        self.r = np.zeros(size, np.float32)
        self.rhat = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)

    def add(self, s, a, relaxed, logits, r, rhat, s2, done) -> None:
        j = self.i
        self.s[j], self.a[j], self.relaxed[j], self.logits[j] = s, a, relaxed, logits
        self.r[j], self.rhat[j], self.s2[j], self.done[j] = r, rhat, s2, float(done)
        self.i = (j + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.n, size=batch)
        return {k: torch.from_numpy(getattr(self, k)[idx]) for k in
                ("s", "a", "relaxed", "logits", "r", "rhat", "s2", "done")}


# ---------------------------------------------------------------- agent


@dataclass(frozen=True)
class Choice:
    action: int
    relaxed: np.ndarray
    logits: np.ndarray


class SeaDbsAgent:
    """Actor, critic, predictive model and their targets (algo.backbone: DDPG with target
    critic Q_phi' and target actor pi_theta'), built reproducibly from `seed`."""

    def __init__(self, cfg: SeaDbsConfig, seed: int):
        self.cfg, self.k = cfg, cfg.n_classes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor, self.critic, self.pred = Actor(cfg), Critic(cfg), PredictiveModel(cfg)
            for m in (self.actor, self.critic, self.pred):
                initialize(m, cfg.init)
        self.actor_targ = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        opt = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[cfg.optimizer]  # train.optimizer
        self.opt_actor = opt(self.actor.parameters(), lr=cfg.actor_lr)      # train.actor_lr
        self.opt_critic = opt(self.critic.parameters(), lr=cfg.critic_lr)   # train.critic_lr
        self.opt_pred = opt(self.pred.parameters(), lr=cfg.pred_lr)         # train.pred_lr
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_dim, self.k)    # train.buffer_size
        self.global_step = 0
        self.reseed(seed)

    def reseed(self, seed: int) -> None:
        """Gumbel noise, random actions and minibatch sampling restart from `seed`."""
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)

    # -- acting

    def _state(self, s: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(s, np.float32)).reshape(1, -1)

    @torch.no_grad()
    def select(self, s: np.ndarray, tau: float, *, explore: bool, random: bool = False) -> Choice:
        """a_t in {0, 1} (action.space.eq6), via the relaxed sample (Alg. 1 lines 6-7)."""
        logits = self.actor(self._state(s))
        if random:  # algo.warmup: uniform random action; its relaxed form is its one-hot
            a = int(self.rng.integers(self.k))
            relaxed = one_hot(torch.tensor([a]), self.k)
        elif explore:
            relaxed = relaxed_sample(logits, tau, self.gen, self.cfg.gs_composition)
            if self.cfg.discretize == "argmax":                 # action.discretize
                a = int(relaxed.argmax(-1))
            else:
                a = int(torch.multinomial(relaxed, 1, generator=self.gen))
        else:  # action.eval_mode = greedy
            relaxed = F.softmax(logits, -1)
            a = int(logits.argmax(-1))
        return Choice(a, relaxed[0].numpy(), logits[0].numpy())

    def _repr(self, kind: str, a: torch.Tensor, relaxed: torch.Tensor, logits: torch.Tensor):
        return {"executed_onehot": lambda: one_hot(a, self.k), "relaxed": lambda: relaxed,
                "logits": lambda: logits}[kind]()

    @torch.no_grad()
    def predict_reward(self, s: np.ndarray, c: Choice) -> float:
        """r̂_t = f_theta(s_t, a_t) at collection time (algo.pred_model.eq8, Alg. 1 line 9)."""
        a = self._repr(self.cfg.pred_action, torch.tensor([c.action]),
                       torch.as_tensor(c.relaxed).reshape(1, -1), torch.as_tensor(c.logits).reshape(1, -1))
        return float(self.pred(self._state(s), a))

    # -- learning

    def _actor_action(self, logits: torch.Tensor, tau: float) -> torch.Tensor:
        """pi_theta(s) as the critic sees it in the actor loss (action.critic_input)."""
        kind = self.cfg.actor_action
        if kind == "softmax":
            return F.softmax(logits, -1)
        if kind == "logits":
            return logits
        y = relaxed_sample(logits, tau, self.gen, self.cfg.gs_composition)
        if kind == "relaxed":
            return y
        hard = one_hot(y.argmax(-1), self.k)  # straight-through
        return hard - y.detach() + y

    def _target_action(self, logits: torch.Tensor, tau: float) -> torch.Tensor:
        """pi_theta'(s_{t+1}) as the critic's input in the target (algo.target_action)."""
        kind = self.cfg.target_action
        if kind == "softmax":
            return F.softmax(logits, -1)
        if kind == "argmax_onehot":
            return one_hot(logits.argmax(-1), self.k)
        if kind == "gumbel_relaxed":
            return relaxed_sample(logits, tau, self.gen, self.cfg.gs_composition)
        return logits

    def ready(self) -> bool:
        """algo.warmup: updates start once the buffer holds max(update_after, batch_size)."""
        return self.buffer.n >= max(self.cfg.update_after, self.cfg.batch_size)

    def losses(self, b: dict[str, torch.Tensor], tau: float) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        a_q = self._repr(cfg.critic_action, b["a"], b["relaxed"], b["logits"])  # action.critic_input
        a_f = self._repr(cfg.pred_action, b["a"], b["relaxed"], b["logits"])    # arch.pred_model
        with torch.no_grad():
            a2 = self._target_action(self.actor_targ(b["s2"]), tau)
            q2 = self.critic_targ(b["s2"], a2).squeeze(-1)
            # algo.rhat_source: the r̂_t stored at collection (reading 1) or a fresh f_theta(s, a)
            rhat = b["rhat"] if cfg.rhat_source == "stored" else self.pred(b["s"], a_f).squeeze(-1)
            live = 1.0 - b["done"] if cfg.terminal == "mask" else torch.ones_like(b["done"])  # algo.terminal
            # Q_target = r_t + r̂_t + gamma Q_phi'(s_{t+1}, pi_theta'(s_{t+1}))  (algo.q_target.eq9; train.gamma)
            y = b["r"] + rhat + cfg.gamma * live * q2
        q = self.critic(b["s"], a_q).squeeze(-1)
        return {
            "critic": F.mse_loss(q, y),                                        # algo.critic_loss.eq2
            "pred": F.mse_loss(self.pred(b["s"], a_f).squeeze(-1), b["r"]),    # algo.pred_loss.eq10
        }

    def actor_loss(self, b: dict[str, torch.Tensor], tau: float) -> torch.Tensor:
        """L_actor = -E_s[Q_phi(s, pi_theta(s))]  (algo.actor_loss)."""
        return -self.critic(b["s"], self._actor_action(self.actor(b["s"]), tau)).mean()

    @staticmethod
    def _grads(loss, module):
        params = [p for p in module.parameters()]
        return params, torch.autograd.grad(loss, params)

    @staticmethod
    def _apply(opt, params, grads):
        opt.zero_grad(set_to_none=True)
        for p, g in zip(params, grads):
            p.grad = g
        opt.step()

    def update(self, tau: float) -> dict[str, float] | None:
        """One Alg. 1 update (lines 11-19; algo.update_schedule: one per env step).

        update_order 'sequential': critic step, then the actor loss on the updated critic, then
        the predictive model. 'simultaneous': all three losses at the same parameters, then all
        three steps. The paper lists the losses (lines 14-16) without an order.
        """
        if not self.ready():
            return None
        b = self.buffer.sample(self.cfg.batch_size, self.rng)                 # train.batch_size
        ls = self.losses(b, tau)
        if self.cfg.update_order == "sequential":
            self._apply(self.opt_critic, *self._grads(ls["critic"], self.critic))
            la = self.actor_loss(b, tau)
            self._apply(self.opt_actor, *self._grads(la, self.actor))
            self._apply(self.opt_pred, *self._grads(ls["pred"], self.pred))
        else:
            la = self.actor_loss(b, tau)
            steps = [(self.opt_critic, *self._grads(ls["critic"], self.critic)),
                     (self.opt_actor, *self._grads(la, self.actor)),
                     (self.opt_pred, *self._grads(ls["pred"], self.pred))]
            for s in steps:
                self._apply(*s)
        # theta' <- tau theta + (1 - tau) theta'; phi' likewise  (algo.soft_update; train.soft_update_rate)
        soft_update(self.actor_targ, self.actor, self.cfg.soft_update_rate)
        soft_update(self.critic_targ, self.critic, self.cfg.soft_update_rate)
        return {"critic": ls["critic"].item(), "actor": la.item(), "pred": ls["pred"].item()}


@torch.no_grad()
def soft_update(target: torch.nn.Module, online: torch.nn.Module, rate: float) -> None:
    """target <- rate * online + (1 - rate) * target  (algo.soft_update)."""
    for t, o in zip(target.parameters(), online.parameters()):
        t.mul_(1.0 - rate).add_(o, alpha=rate)
