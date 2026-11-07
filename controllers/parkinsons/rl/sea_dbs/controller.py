"""SEA-DBS as a testbed controller (needs the `rl` extra: torch).

Per env step (Alg. 1 lines 4-19): read P_beta(i) from the plant signal, push it into the
window s_t, finish the previous transition (reward, store, one update), anneal tau, pick a_t
by Gumbel-Softmax, predict r̂_t, and return a_t. The adapter turns a_t into a command through
`SeaDbsActionMap`, and calls `end(observation)` after a run so the last transition is stored
with its done flag.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimParam

from .agent import Choice, SeaDbsAgent
from .config import SeaDbsConfig
from .equations import anneal_tau, mean_beta, reward


@dataclass
class _Pending:
    s: np.ndarray
    choice: Choice
    rhat: float
    r_now: float | None


class SeaDbsController:
    """SEA-DBS on the shared interfaces. `train=False` acts per `eval_mode` and doesn't learn."""

    def __init__(self, cfg: SeaDbsConfig, *, train: bool = True):
        self.cfg, self.train = cfg, train
        self.needs = ControllerNeeds(
            # one P_beta(i) per 2 ms env step (obs.state.eq4, train.episode_length)
            signals=(SignalNeed(cfg.beta_signal, cfg.beta_units, min_rate_hz=1.0 / cfg.step_s),),
            stim_params=frozenset({StimParam.ON}),   # a_t in {0, 1}: stimulate or not (action.space.eq6)
            control_period_s=cfg.step_s,
            emits="action",
        )
        self.agent: SeaDbsAgent | None = None
        self.losses: list[dict] = []
        self.rewards: list[float] = []

    # -- episode state

    def reset(self, seed: int) -> None:
        """New episode (Alg. 1 line 3). The networks persist across episodes; they're built on
        the first reset, from its seed."""
        if self.agent is None:
            self.agent = SeaDbsAgent(self.cfg, seed)
        else:
            self.agent.reseed(seed)
        self.window: deque[float] = deque(maxlen=self.cfg.n_obs)
        self.episode_step = 0
        self.pending: _Pending | None = None

    def _push(self, obs: Observation) -> None:
        name = self.cfg.beta_signal
        v = obs.latest(name) if self.cfg.per_step_value == "last" else obs.mean(name)
        if v is None:
            raise RuntimeError(f"no {name!r} sample this step; SEA-DBS needs one P_beta per step")
        p = v / self.cfg.obs_scale                              # obs.scale
        if not self.window and self.cfg.window_init == "repeat_first":
            self.window.extend([p] * self.cfg.n_obs)            # obs.n_obs (start of episode)
        elif not self.window:
            self.window.extend([0.0] * self.cfg.n_obs)
            self.window.append(p)
        else:
            self.window.append(p)                               # obs.state.eq4: last n_obs P_beta

    def state(self) -> np.ndarray:
        """The network input: P̄_beta (Eq. 5) or the whole window (obs.network_input)."""
        w = np.asarray(self.window, np.float32)
        return np.array([mean_beta(w)], np.float32) if self.cfg.network_input == "mean" else w

    def _reward_now(self) -> float:
        return reward(mean_beta(self.window), self.cfg.beta_threshold)  # reward.eq7, reward.threshold

    def _tau(self) -> float:
        c = self.cfg  # explore.anneal.eq14, every step (Alg. 1 line 5); explore.anneal_clock
        t = self.episode_step if c.anneal_clock == "episode_step" else self.agent.global_step
        return anneal_tau(t, c.tau_0, c.tau_min, c.lambda_tau)

    def _finish(self, s2: np.ndarray, done: bool, tau: float) -> None:
        p = self.pending
        # reward.timing: from the window after a_t (next_window) or the one it was chosen on
        r = p.r_now if p.r_now is not None else self._reward_now()
        self.rewards.append(r)
        if self.train:
            # Alg. 1 line 10: store (s_t, a_t, r_t, s_{t+1}, r̂_t, a_logits)
            self.agent.buffer.add(p.s, p.choice.action, p.choice.relaxed, p.choice.logits, r,
                                  p.rhat, s2, done)
            out = self.agent.update(tau)                         # algo.update_schedule
            if out is not None:
                self.losses.append(out)
        self.pending = None

    # -- Controller protocol

    def act(self, observation: Observation) -> int:
        self._push(observation)
        s = self.state()
        self.episode_step += 1          # Alg. 1: t = 1..T
        self.agent.global_step += 1
        tau = self._tau()
        if self.pending is not None:
            self._finish(s, done=False, tau=tau)
        explore = self.train or self.cfg.eval_mode == "sample"           # action.eval_mode
        random = self.train and self.agent.global_step <= self.cfg.random_action_steps  # algo.warmup
        c = self.agent.select(s, tau, explore=explore, random=random)
        rhat = self.agent.predict_reward(s, c)                           # Alg. 1 line 9
        r_now = self._reward_now() if self.cfg.reward_from == "current_window" else None
        self.pending = _Pending(s, c, rhat, r_now)
        self.last_tau = tau
        return c.action

    def end(self, observation: Observation) -> None:
        """Store the episode's last transition, done = True (algo.terminal decides its use)."""
        if self.pending is None:
            return
        self._push(observation)
        self._finish(self.state(), done=True, tau=self._tau())
