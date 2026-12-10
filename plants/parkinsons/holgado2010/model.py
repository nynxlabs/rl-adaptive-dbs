"""Delayed STN-GPe firing-rate model (Nevado-Holgado et al. 2010), as Join et al. 2026 Eq. 8 prints it:

    tau1 x1'(t) = -x1 + S1( c11 x1(t - d11) - c12 x2(t - d12) + g1 (p(t) + u1(t)) )
    tau2 x2'(t) = -x2 + S2( c21 x1(t - d21) - c22 x2(t - d22) + s g2 u2(t) )

x1 = STN rate, x2 = GPe rate (spk/s); p = cortical input, u1 = stimulation (STN only), u2 =
striatal input; s = +1 as printed (ledger gap.u2_sign). Join 2026 integrates Eq. 8 with MATLAB's
ode45 at a 0.1 ms step without saying how the delays were handled (spec item sim.solver); we take
a fixed-step RK4 at that step with the delayed states read from a history buffer (ledger
gap.solver). Every delay is a whole number of steps at dt = 0.1 ms, so the delayed state at a
step's start and end are stored samples; at the RK midpoint it's their mean ("linear") or the
start value ("hold").

Vectorized over `lanes` independent copies (same parameters, own inputs).
"""
from __future__ import annotations

import numpy as np

from .params import Params


def sigmoid(x: np.ndarray, M: float, B: float) -> np.ndarray:
    """eq.sigmoid: S(x) = M B / (B + exp(-4x/M) (M - B)); S(0) = B, S(+inf) = M, max slope 1."""
    e = np.exp(np.clip(-4.0 * np.asarray(x, dtype=float) / M, -700.0, 700.0))
    return M * B / (B + e * (M - B))


def _bisect(f, lo: float, hi: float, n: int = 80) -> float:
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fixed_point(p: Params, I1: float, I2: float) -> tuple[float, float]:
    """Equilibrium (x1, x2) for constant sigmoid inputs I1 = g1 (p + u1), I2 = s g2 u2.

    For fixed x1 the GPe equation x2 = S2(c21 x1 - c22 x2 + I2) has one root (the right side
    falls as x2 grows); the STN equation is then a scalar root in x1 on [0, M1].
    """
    def x2_of(x1: float) -> float:
        return _bisect(lambda x2: x2 - float(sigmoid(p.c21 * x1 - p.c22 * x2 + I2, p.M2, p.B2)), 0.0, p.M2)

    x1 = _bisect(lambda x1: x1 - float(sigmoid(p.c11 * x1 - p.c12 * x2_of(x1) + I1, p.M1, p.B1)), 0.0, p.M1)
    return x1, x2_of(x1)


class STNGPeRate:
    """The two delay ODEs, stepped at p.dt with RK4; `step` advances every lane by one step."""

    def __init__(self, p: Params | None = None, lanes: int = 1, p0: float = 0.0, u2_0: float = 0.0):
        self.p = p = p or Params()
        self.lanes = lanes
        self.n = {k: _steps(getattr(p, k), p.dt) for k in ("d11", "d12", "d21", "d22")}
        self.hist_len = max(self.n.values()) + 2
        if p.history == "zero":
            x0 = (0.0, 0.0)
        elif p.history == "fixed_point":
            x0 = fixed_point(p, p.g1 * p0, p.u2_sign * p.g2 * u2_0)
        else:
            raise ValueError(f"history must be 'zero' or 'fixed_point', not {p.history!r}")
        # ring buffers: h[k % L] holds the state k steps after t = 0 (negative k = history)
        self.h1 = np.full((self.hist_len, lanes), x0[0])
        self.h2 = np.full((self.hist_len, lanes), x0[1])
        self.k = 0
        self.x1 = np.full(lanes, x0[0])
        self.x2 = np.full(lanes, x0[1])

    @property
    def t_ms(self) -> float:
        return self.k * self.p.dt

    def _past(self, h: np.ndarray, nd: int) -> tuple[np.ndarray, np.ndarray]:
        """The state nd steps before the current step's start and end (both stored samples)."""
        L = self.hist_len
        return h[(self.k - nd) % L], h[(self.k - nd + 1) % L]

    def _rhs(self, x1, x2, d, p_in, u1, u2):
        p = self.p
        a1 = p.c11 * d["11"] - p.c12 * d["12"] + p.g1 * (p_in + u1)
        a2 = p.c21 * d["21"] - p.c22 * d["22"] + p.u2_sign * p.g2 * u2
        return (-x1 + sigmoid(a1, p.M1, p.B1)) / p.tau1, (-x2 + sigmoid(a2, p.M2, p.B2)) / p.tau2

    def step(self, u1, p_in, u2) -> tuple[np.ndarray, np.ndarray]:
        """Advance one step. u1 is held over the step; p_in and u2 are either held values
        (scalar or (lanes,)) or (3, lanes) values at the step's start, midpoint and end."""
        p = self.p
        dt = p.dt
        p3 = _stages(p_in, self.lanes)
        v3 = _stages(u2, self.lanes)
        u1 = np.broadcast_to(np.asarray(u1, dtype=float), (self.lanes,))
        d0, dm, d1 = {}, {}, {}
        for key, h, nd in (("11", self.h1, self.n["d11"]), ("12", self.h2, self.n["d12"]),
                           ("21", self.h1, self.n["d21"]), ("22", self.h2, self.n["d22"])):
            a, b = self._past(h, nd)
            d0[key] = a
            if p.delay_interp == "linear":
                dm[key], d1[key] = 0.5 * (a + b), b
            elif p.delay_interp == "hold":
                dm[key], d1[key] = a, a
            else:
                raise ValueError(f"delay_interp must be 'linear' or 'hold', not {p.delay_interp!r}")
        x1, x2 = self.x1, self.x2
        k1a, k1b = self._rhs(x1, x2, d0, p3[0], u1, v3[0])
        k2a, k2b = self._rhs(x1 + 0.5 * dt * k1a, x2 + 0.5 * dt * k1b, dm, p3[1], u1, v3[1])
        k3a, k3b = self._rhs(x1 + 0.5 * dt * k2a, x2 + 0.5 * dt * k2b, dm, p3[1], u1, v3[1])
        k4a, k4b = self._rhs(x1 + dt * k3a, x2 + dt * k3b, d1, p3[2], u1, v3[2])
        self.x1 = x1 + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
        self.x2 = x2 + dt / 6.0 * (k1b + 2 * k2b + 2 * k3b + k4b)
        self.k += 1
        L = self.hist_len
        self.h1[self.k % L] = self.x1
        self.h2[self.k % L] = self.x2
        return self.x1, self.x2


def _steps(d_ms: float, dt: float) -> int:
    n = d_ms / dt
    if abs(n - round(n)) > 1e-9 or round(n) < 1:
        raise ValueError(f"delay {d_ms} ms is not a whole number (>= 1) of {dt} ms steps")
    return int(round(n))


def _stages(v, lanes: int) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim == 2 and a.shape[0] == 3:
        return np.broadcast_to(a, (3, lanes))
    a = np.broadcast_to(a, (lanes,))
    return np.stack([a, a, a])
