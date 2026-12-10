"""Model-free control with an intelligent proportional (iP) controller (Fliess & Join), as Join,
Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 (CC BY 4.0) use it to disrupt beta.

Ultra-local model (Eq. 1 / 9, nu = 1):  dy/dt = F + alpha u
iP law (Eq. 3 / 10):                     u = (dy*/dt - F_est + K e) / alpha,  e = y* - y

(Eq. 3 writes the same law with e = y - y* and a minus sign; Eq. 10's sign is used here.)
With a constant setpoint dy*/dt = 0. F_est is the online estimate of F from the measured y and
the applied u. The paper's simulations compute it "using a first-order filter implementation of
the integral shown in Equation (2) with the time constant tau = 800 ms"; how is not printed
(ledger gap.f_estimator), so `estimator` selects:

- "lowpass" (adopted): F_est = H(s) [s y - alpha u] with H(s) = 1 / (tau s + 1), i.e. the
  derivative of the low-passed y minus alpha times the low-passed u. Exact for a constant F,
  causal, one state per signal.
- "algebraic": Eq. 2 itself, the windowed integral over the last tau with sigma measured from
  the window's start, F_est = -6/tau^3 int_0^tau [(tau - 2 s) y(t - tau + s) + alpha s (tau - s)
  u(t - tau + s)] ds, as a Riemann sum on the sample grid.
- "difference": the sampled estimate of §2.3, F = (y(t) - y(t - h))/h - alpha u(t - h), h = one
  sample; with it the iP is the sampled PI of Eq. 6-7.

Time unit for alpha, K and the derivative: seconds (ledger gap.time_unit); `time_unit="ms"` is
the other reading. No output limits are printed (ledger gap.u_limits): `u_min`, `u_max` default
to none. `t_on_s`: the law is applied only after this time (0.2 s, spec item proto.control_on);
before it u = 0 and the estimator still runs on the applied (zero) input.

numpy only. licenses.yaml: `controller.join2026`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class IPConfig:
    alpha: float = 50.0          # par.alpha
    K: float = 5.0               # par.K
    y_ref: float = 0.1           # par.setpoint (scenarios 1-2; 5 in scenario 3)
    tau_s: float = 0.8           # par.f_tau (800 ms)
    estimator: str = "lowpass"   # ledger gap.f_estimator
    time_unit: str = "s"         # ledger gap.time_unit
    t_on_s: float = 0.2          # proto.control_on
    u_min: float | None = None   # ledger gap.u_limits
    u_max: float | None = None


class ModelFreeIP:
    """One iP controller per lane, called every sample: `step(y, t_s) -> u` (applied input)."""

    def __init__(self, cfg: IPConfig, dt_s: float, lanes: int = 1):
        self.cfg = cfg
        self.lanes = lanes
        scale = {"s": 1.0, "ms": 1000.0}[cfg.time_unit]
        self.h = dt_s * scale            # the sample interval in the controller's time unit
        self.tau = cfg.tau_s * scale
        self.zy = np.zeros(lanes)        # low-passed y (lowpass estimator)
        self.zu = np.zeros(lanes)        # low-passed applied u
        self.y_prev = np.zeros(lanes)
        self.u_prev = np.zeros(lanes)
        self.first = True
        if cfg.estimator == "algebraic":
            n = max(2, int(round(self.tau / self.h)))
            s = (np.arange(n) + 0.5) * self.h  # midpoints, oldest first
            T = n * self.h
            self._wy = -6.0 / T**3 * (T - 2 * s) * self.h
            self._wu = -6.0 / T**3 * cfg.alpha * s * (T - s) * self.h
            self._Y = np.zeros((2 * n, lanes))
            self._U = np.zeros((2 * n, lanes))
            self._i = 0
            self._n = n
        elif cfg.estimator not in ("lowpass", "difference"):
            raise ValueError(f"unknown estimator {cfg.estimator!r}")
        self.F_est = np.zeros(lanes)
        self.u = np.zeros(lanes)

    def _estimate(self, y: np.ndarray) -> np.ndarray:
        c = self.cfg
        if c.estimator == "lowpass":
            return (y - self.zy) / self.tau - c.alpha * self.zu
        if c.estimator == "difference":
            if self.first:
                return np.zeros(self.lanes)
            return (y - self.y_prev) / self.h - c.alpha * self.u_prev
        raise AssertionError("the algebraic estimator is computed in step()")

    def _update(self, y: np.ndarray, u: np.ndarray) -> None:
        c = self.cfg
        a = self.h / self.tau
        if c.estimator == "lowpass":
            self.zy = self.zy + a * (y - self.zy)
            self.zu = self.zu + a * (u - self.zu)
        self.y_prev = y
        self.u_prev = u
        self.first = False

    def step(self, y, t_s: float) -> np.ndarray:
        c = self.cfg
        y = np.broadcast_to(np.asarray(y, dtype=float), (self.lanes,)).copy()
        if c.estimator == "algebraic":
            # the window ends at the current sample; the input paired with y(t) is the one that
            # acted over the step before it (u held), so u enters the window one sample behind
            n, i = self._n, self._i
            self._Y[i] = self._Y[i + n] = y
            self._U[i] = self._U[i + n] = self.u_prev
            F = self._wy @ self._Y[i + 1:i + 1 + n] + self._wu @ self._U[i + 1:i + 1 + n]
            self._i = (i + 1) % n
        else:
            F = self._estimate(y)
        self.F_est = F
        if t_s > c.t_on_s:
            u = (-F + c.K * (c.y_ref - y)) / c.alpha
            if c.u_min is not None or c.u_max is not None:
                u = np.clip(u, c.u_min, c.u_max)
        else:
            u = np.zeros(self.lanes)
        if c.estimator == "algebraic":
            self.y_prev, self.u_prev, self.first = y, u, False
        else:
            self._update(y, u)
        self.u = u
        return u


def pi_gains(alpha: float, K: float, h: float) -> tuple[float, float]:
    """Eq. 7: the sampled PI equivalent to the iP with the difference estimator, kp = -1/(alpha h),
    ki = K/(alpha h), for e = y - y* (Eq. 3's convention)."""
    return -1.0 / (alpha * h), K / (alpha * h)
