"""SEA-DBS configuration, from .pawtrace/papers/ravivarapu/spec.yaml only.

Fields with a default carry a value the spec states (the comment names the item). Every field
without a default is a `missing` or `ambiguous` spec item: you have to pass it, so nothing is
filled in silently. A reading we can't build without making something up raises
`NotImplementedError` naming the item. Gap values belong in
.pawtrace/papers/ravivarapu/ledger.yaml once decided; this skeleton takes them as arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal, get_args, get_origin, get_type_hints


def not_built(item: str, why: str) -> NotImplementedError:
    return NotImplementedError(f"[{item}] {why} (.pawtrace/papers/ravivarapu/spec.yaml; ask through the ledger)")


@dataclass(frozen=True, kw_only=True)
class SeaDbsConfig:
    # ---------------------------------------------------------------- stated in the spec
    actor_lr: float = 0.0005        # train.actor_lr (Table I)
    critic_lr: float = 0.001        # train.critic_lr (Table I)
    gamma: float = 0.99             # train.gamma (Table I)
    buffer_size: int = 8192         # train.buffer_size (Table I)
    batch_size: int = 32            # train.batch_size (Table I)
    beta_threshold: float = 0.35    # reward.threshold (beta_t, §IV-A)
    step_s: float = 0.002           # train.episode_length (2 ms env steps, §V-A)
    episode_steps: int = 30         # train.episode_length (30 steps = 60 ms, §V-A)
    episodes: int = 150             # train.episodes (§V-A); no training loop here yet

    # ---------------------------------------------------------------- observation (missing / ambiguous)
    beta_signal: str                                  # obs.psd_method: the plant signal holding P_beta(i)
    beta_units: str                                   # obs.scale: units of that signal
    per_step_value: Literal["last", "mean"]           # obs.psd_method: one P_beta(i) from a step's samples
    obs_scale: float                                  # obs.scale: P_beta used in Eq. (7) = signal / obs_scale
    n_obs: int                                        # obs.n_obs
    window_init: Literal["repeat_first", "zeros"]     # obs.n_obs: how the window starts an episode
    network_input: Literal["mean", "window"]          # obs.network_input (reading 1 / 2)

    # ---------------------------------------------------------------- action
    n_classes: int                                    # explore.n_classes (k in Eq. 11)
    discretize: Literal["argmax", "categorical"]      # action.discretize: a_t from the relaxed sample
    critic_action: Literal["executed_onehot", "relaxed", "logits"]  # action.critic_input (critic loss)
    actor_action: Literal["relaxed", "straight_through", "softmax", "logits"]  # action.critic_input (actor loss)
    eval_mode: Literal["sample", "greedy"]            # action.eval_mode

    # ---------------------------------------------------------------- reward
    reward_from: Literal["next_window", "current_window"]  # reward.timing
    energy_term: Literal["none", "unstated_cost"]          # reward.energy_term (reading 1 / 2)

    # ---------------------------------------------------------------- algorithm
    rhat_source: Literal["stored", "recomputed"]           # algo.rhat_source (reading 1 / 2)
    target_action: Literal["softmax", "argmax_onehot", "gumbel_relaxed", "logits"]  # algo.target_action
    terminal: Literal["mask", "bootstrap"]                 # algo.terminal
    pred_params: Literal["separate", "shared"]             # algo.pred_params (reading 1 / 2)
    update_after: int                                      # algo.warmup: buffer size before updates start
    random_action_steps: int                               # algo.warmup: uniform random actions first
    target_update: Literal["soft", "other"]                # algo.predictive_target_updates (reading 1 / 2)
    update_order: Literal["sequential", "simultaneous"]    # not a spec item yet: see README § Gaps found

    # ---------------------------------------------------------------- exploration
    gs_composition: Literal["once", "literal_twice"]  # explore.gs_composition (reading 1 / 2)
    gs_order: Literal["caption", "boxes"]             # panel.fig3 (reading 1 / 2)
    tau_0: float                                      # explore.anneal_params
    tau_min: float                                    # explore.anneal_params
    lambda_tau: float                                 # explore.anneal_params
    anneal_clock: Literal["episode_step", "global_step"]  # explore.anneal_clock (reading 1 / 2)

    # ---------------------------------------------------------------- architecture
    actor_hidden: tuple[int, ...]                     # arch.actor
    critic_hidden: tuple[int, ...]                    # arch.critic
    pred_hidden: tuple[int, ...]                      # arch.pred_model
    activation: Literal["relu", "tanh"]               # arch.actor, arch.critic, arch.pred_model
    critic_action_at: Literal["input"]                # arch.critic: where the action enters
    pred_action: Literal["executed_onehot", "relaxed", "logits"]  # arch.pred_model: a_t's form in f_theta

    # ---------------------------------------------------------------- training
    pred_lr: float                                    # train.pred_lr
    soft_update_rate: float                           # train.soft_update_rate
    optimizer: Literal["adam", "sgd"]                 # train.optimizer
    init: Literal["torch_default", "xavier_uniform"]  # train.init

    def __post_init__(self):
        hints = get_type_hints(type(self))
        for f in fields(self):
            if get_origin(hints[f.name]) is Literal:
                allowed = get_args(hints[f.name])
                if getattr(self, f.name) not in allowed:
                    raise ValueError(f"{f.name}={getattr(self, f.name)!r}; expected one of {list(allowed)}")
        # readings we can't build without inventing something
        if self.energy_term == "unstated_cost":
            raise not_built("reward.energy_term", "reading 2 needs a stimulation cost the paper never states")
        if self.pred_params == "shared":
            raise not_built("algo.pred_params", "reading 2: how f_theta would share the actor's parameters is not stated")
        if self.target_update == "other":
            raise not_built("algo.predictive_target_updates", "reading 2: no other target-update rule is stated")
        if self.gs_order == "boxes":
            raise not_built("panel.fig3", "reading 2 (best action, then noise) has no equation behind it")
        if self.n_classes != 2:
            raise not_built("explore.n_classes", f"k={self.n_classes}: with one logit Eq. (11) is "
                            "constant; only two logits for A = {0, 1} (Eq. 6) are built")
        uses_logits = [self.critic_action == "logits", self.actor_action == "logits",
                       self.target_action == "logits"]
        if any(uses_logits) and not all(uses_logits):
            raise ValueError("critic_action, actor_action and target_action must all be 'logits' or none")
        for n in ("n_obs", "obs_scale", "tau_0", "tau_min", "pred_lr", "soft_update_rate"):
            if getattr(self, n) <= 0:
                raise ValueError(f"{n} must be positive")
        if not 0 < self.soft_update_rate <= 1:
            raise ValueError("soft_update_rate must be in (0, 1]")
        if self.update_after < 0 or self.random_action_steps < 0 or self.lambda_tau < 0:
            raise ValueError("update_after, random_action_steps and lambda_tau must be >= 0")

    @property
    def obs_dim(self) -> int:
        return 1 if self.network_input == "mean" else self.n_obs  # obs.network_input
