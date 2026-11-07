"""SEA-DBS equations that need no autograd (plain Python / NumPy)."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def mean_beta(window: Sequence[float]) -> float:
    """P̄_beta = (1/n_obs) Σ P_beta(i)  (obs.mean.eq5)."""
    return float(np.mean(window))


def reward(p_bar: float, beta_t: float) -> float:
    """Eq. (7) (reward.eq7), with beta_t from reward.threshold (0.35 in the paper):

        r_t = ((P̄ - beta_t) * 10)^2      if P̄ < beta_t
        r_t = -((P̄ - beta_t) * 10)^2     otherwise
    """
    d = (p_bar - beta_t) * 10.0
    return d * d if p_bar < beta_t else -(d * d)


def anneal_tau(t: int, tau_0: float, tau_min: float, lambda_tau: float) -> float:
    """tau_t = max(tau_min, tau_0 * exp(-lambda_tau * t))  (explore.anneal.eq14)."""
    return max(tau_min, tau_0 * math.exp(-lambda_tau * t))
