"""Proportional closed-loop stimulation of a neural field (Detorakis, Chaillet, Palfi & Senova 2015).

Our implementation, written from the paper (CC BY 4.0). Item ids refer to
.pawtrace/papers/detorakis2015/.

    spatial (Eq. 2, 6):  u(r, t) = -k_c (z1(r, t - T) - z_ref(r))
    single  (Eq. 5):     u(t)    = -k_c int_{Omega1} (z1(r, t - T) - z_ref(r)) dr

The plant multiplies u by its light gain alpha(r) (eq.closed_loop). For the single light source the
integral is a Riemann sum with dr = `dr` (normalized space, 1/m; ledger gap.single_source);
`single_norm="mean"` uses the spatial mean instead (the "spatial average" reading).
T = `delay_steps` steps of the plant's dt (Eq. 6); before T steps have been measured the delayed
measurement is zero.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class FieldProportional:
    def __init__(self, kc: float | np.ndarray, zref: float | np.ndarray = 0.0, mode: str = "spatial",
                 delay_steps: int = 0, dr: float = 1.0 / 60, single_norm: str = "integral"):
        kc = np.asarray(kc, dtype=float)   # a scalar, or (lanes, 1) for one gain per lane
        if np.any(kc < 0):
            raise ValueError("k_c must be >= 0 (eq.control: a positive gain)")
        if mode not in ("spatial", "single"):
            raise ValueError("mode: spatial | single")
        if single_norm not in ("integral", "mean"):
            raise ValueError("single_norm: integral | mean")
        self.kc, self.zref, self.mode = kc, zref, mode
        self.delay_steps, self.dr, self.single_norm = int(delay_steps), float(dr), single_norm
        self.reset()

    def reset(self) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)

    def observe(self, z1: np.ndarray) -> None:
        """Record the STN activity of the current step, shape (lanes, n)."""
        self._buf.append(np.array(z1, dtype=float))

    def delayed(self) -> np.ndarray:
        if len(self._buf) <= self.delay_steps:
            return np.zeros_like(self._buf[-1])
        return self._buf[0]

    def __call__(self, z1: np.ndarray) -> np.ndarray:
        """Observe z1(t) and return u(t): (lanes, n) for spatial, (lanes, 1) for single."""
        self.observe(z1)
        e = self.delayed() - self.zref
        if self.mode == "spatial":
            return -self.kc * e
        s = e.sum(-1, keepdims=True) * self.dr if self.single_norm == "integral" else e.mean(-1, keepdims=True)
        return -self.kc * s
