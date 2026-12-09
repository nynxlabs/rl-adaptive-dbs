"""Delayed neural field model of the STN-GPe network (Detorakis et al. 2015, Eq. 1 and 3).

Our implementation, written from the paper (CC BY 4.0). Item ids refer to
.pawtrace/papers/detorakis2015/ (spec.yaml, ledger.yaml). The defaults are the paper-only reading.
Options marked `code` reproduce facts read from the authors' code (BSD-3-Clause, commit 178b784;
none of it is copied here) so a code-informed configuration can be run beside the paper-only one.

The 1-D domain [0, 1] (15 mm) holds m nodes; the first m/6 are the STN, the last m/6 the GPe, the
rest are the "silent" gap between them (sim.space). Silent nodes carry no activity and no weights,
so only the STN and GPe nodes are integrated; their positions set the delays and the kernels.

Many lanes run at once (independent noise, optionally their own K12/K21/K22 and alpha), so a
parameter sweep is one vectorized loop. Delays depend on c1/c2, so one model has one c1/c2.
"""
from __future__ import annotations

import numpy as np

from .params import L_MM, POP_MM, Params


def sigmoid(x, m: float, b: float):
    """eq.sigmoid: S(x) = m b / (b + (m - b) exp(-4 x / m)); S(0) = b, range (0, m), max slope 1."""
    e = np.exp(np.clip(-4.0 * np.asarray(x, dtype=float) / m, -700.0, 700.0))
    return m * b / (b + (m - b) * e)


def node_positions(m: int, grid: str = "centers") -> np.ndarray:
    """ledger gap.grid: node k at the centre of cell k on [0, 1]; code.grid: linspace(0, 1, m)."""
    if grid == "linspace":
        return np.linspace(0.0, 1.0, m)
    return (np.arange(m) + 0.5) / m


def kernel_scale(p: Params) -> float:
    """Length of one normalized unit in the kernel's distance units (ledger gap.sigma_units):
    1 on the normalized interval, 15 in mm, 6 on one population's own [0, 1] (2.5 mm)."""
    return {"normalized": 1.0, "mm": L_MM, "population": L_MM / POP_MM}[p.sigma_units]


def _gauss(d_norm: np.ndarray, s: float, p: Params) -> np.ndarray:
    """eq.gaussian without its amplitude: exp(-x^2 / (2 sigma)) (sigma a variance, the paper), or
    exp(-x^2 / (2 sigma^2)) (sigma a standard deviation, code.sigma); x in the units of
    ledger gap.sigma_units."""
    d = d_norm * kernel_scale(p)
    return np.exp(-(d**2) / (2.0 * (s if p.sigma_form == "variance" else s * s)))


def unit_kernels(p: Params) -> dict[str, np.ndarray]:
    """Kernels with K = 1 (sign included), rows = postsynaptic node, cols = presynaptic node.

    eq.kernels, read through ledger gap.kernel_form: w12 and w21 are topographic, centred on the
    point of the other population shifted by mu2 - mu1 (12.5 mm with the default mu2: the
    block-diagonal bands of Fig. 2):
        w12(r, r') = -g12(|r' - r - (mu2 - mu1)|),  r in STN, r' in GPe
        w21(r, r') = +g21(|r - r' - (mu2 - mu1)|),  r in GPe, r' in STN
        w22(r, r') = -|r - r'| g22(|r - r'|)        r, r' in GPe (zero on the diagonal)
    kernel_shift "index" (code.kernels): STN node a faces GPe node a (shift = the block offset).
    w22_form "code" (code.w22): -g22 of GPe distances measured on linspace(0.83, 1, m), no
    |r - r'| factor, zero diagonal; "off": no GPe-GPe coupling.
    """
    x = node_positions(p.m, p.grid)
    n = p.m // 6
    xs, xg = x[:n], x[-n:]
    shift = (p.mu2_mm - p.mu1_mm) / L_MM if p.kernel_shift == "centers" else xg[0] - xs[0]
    w12 = -_gauss(np.abs(xg[None, :] - xs[:, None] - shift), p.sigma12, p)
    w21 = _gauss(np.abs(xg[:, None] - xs[None, :] - shift), p.sigma21, p)
    if p.w22_form == "paper":
        dg = np.abs(xg[:, None] - xg[None, :])
        w22 = -(dg * kernel_scale(p)) * _gauss(dg, p.sigma22, p)
    elif p.w22_form == "code":
        y = np.linspace(0.83, 1.0, p.m)[-n:]
        w22 = -_gauss(np.abs(y[:, None] - y[None, :]), p.sigma22, p)
        np.fill_diagonal(w22, 0.0)
    else:
        w22 = np.zeros((n, n))
    q = 1.0 / p.m if p.quadrature == "riemann" else 1.0
    return {"w12": w12 * q, "w21": w21 * q, "w22": w22 * q}


def delay_steps(p: Params) -> dict[str, np.ndarray]:
    """eq.delay on the dt grid (ledger gap.delay_steps): d_j(r, r') = |r - r'| / c_j, j presynaptic.
    `delay_offset` (code.delay_index) is added to every delay, floored at 0."""
    x = node_positions(p.m, p.grid)
    n = p.m // 6
    xs, xg = x[:n], x[-n:]
    rnd = {"round": np.rint, "floor": np.floor, "ceil": np.ceil}[p.delay_rounding]

    if p.delay_index not in ("exact", "to_next"):
        raise ValueError("delay_index: exact | to_next")
    lag = 1 if p.delay_index == "to_next" else 0   # ledger gap.delay_index

    def steps(d, c):
        k = rnd(d / c / p.dt + 1e-9 * (p.delay_rounding == "round")).astype(int) + p.delay_offset
        return np.maximum(k - lag, 0)

    return {
        "d12": steps(np.abs(xs[:, None] - xg[None, :]), p.c2),   # STN <- GPe, GPe axons
        "d21": steps(np.abs(xg[:, None] - xs[None, :]), p.c1),   # GPe <- STN, STN axons
        "d22": steps(np.abs(xg[:, None] - xg[None, :]), p.c2),   # GPe <- GPe
    }


def alpha_profile(p: Params) -> np.ndarray:
    """par.alpha on the STN nodes: amplitude 1, centre 1.25 mm, variance 1.25 mm^2 (same Gaussian form
    as g_ij, ledger gap.alpha_form). alpha_mode "code" (code.alpha): exp(-(x - 0.5)^2 / (2 x 0.09^2))
    at the 10 central nodes of linspace(0, 1, m)."""
    n = p.m // 6
    if p.alpha_mode == "code":
        x = np.linspace(0.0, 1.0, p.m)[(p.m - n) // 2:(p.m + n) // 2]
        return p.alpha_amp * np.exp(-0.5 * ((x - 0.5) / 0.09) ** 2)
    xs_mm = node_positions(p.m)[:n] * L_MM
    return p.alpha_amp * np.exp(-((xs_mm - p.alpha_center_mm) ** 2) / (2.0 * p.alpha_var_mm2))


def silence(alpha: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """proto.C: set a random `fraction` of the STN nodes' alpha to zero (ledger gap.silencing:
    round(fraction * n) nodes, half up, drawn without replacement)."""
    a = np.array(alpha, dtype=float)
    k = int(np.floor(fraction * a.size + 0.5))
    if k:
        a[rng.choice(a.size, size=k, replace=False)] = 0.0
    return a


def w22_l2_norm(p: Params) -> float:
    """claim.w22_norm, read through ledger gap.w22_norm: "matrix" is the Frobenius norm of the
    K22-scaled kernel array (no quadrature weight); "integral" is sqrt(int int w22^2 dr' dr) with
    dr = 1/m (normalized units)."""
    w = unit_kernels(p.with_(quadrature="sum"))["w22"] * p.K22
    if p.w22_norm == "matrix":
        return float(np.sqrt((w**2).sum()))
    q = (1.0 / p.m) if p.quadrature == "riemann" else 1.0
    return float(np.sqrt((w**2).sum() * q * q))


class STNGPeField:
    """Forward-Euler integration of Eq. 3 (sim.integrator) on `lanes` independent copies.

    `K` (optional): dict of per-lane arrays for K12/K21/K22 (protocol A). `alpha` (optional):
    (lanes, n) STN light gain; default par.alpha on every lane.
    step(u) takes the stimulation u(r, t) on the STN nodes, shape (lanes, n), (lanes, 1) or None,
    and adds alpha(r) * u inside S1 (eq.closed_loop). History before t = 0 is zero
    (ledger gap.initial).
    """

    def __init__(self, p: Params | None = None, lanes: int = 1, seed: int = 0,
                 K: dict[str, np.ndarray] | None = None, alpha: np.ndarray | None = None):
        self.p = p or Params()
        if self.p.m % 6:
            raise ValueError("m must be a multiple of 6 (sim.space)")
        self.n = self.p.m // 6
        self.lanes = lanes
        uk = unit_kernels(self.p)
        self._w = uk
        K = K or {}
        self.K = {k: np.broadcast_to(np.asarray(K.get(k, getattr(self.p, k)), float), (lanes,)).copy()
                  for k in ("K12", "K21", "K22")}
        self.d = delay_steps(self.p)
        self.H = int(max(v.max() for v in self.d.values())) + 1
        self.alpha = (np.broadcast_to(alpha_profile(self.p), (lanes, self.n)).copy()
                      if alpha is None else np.broadcast_to(np.asarray(alpha, float), (lanes, self.n)).copy())
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        shape = (self.H, self.lanes, self.n)
        if self.p.init == "uniform":      # code.initial
            self.h1 = self.rng.uniform(0.0, self.p.init_rate, shape)
            self.h2 = self.rng.uniform(0.0, self.p.init_rate, shape)
        else:                             # ledger gap.initial (zero) or code.initial (const)
            v = self.p.init_rate if self.p.init == "const" else 0.0
            self.h1 = np.full(shape, v)
            self.h2 = np.full(shape, v)
        self.ptr = 0
        self.steps = 0

    @property
    def t_ms(self) -> float:
        return self.steps * self.p.dt

    @property
    def z1(self) -> np.ndarray:
        return self.h1[self.ptr]

    @property
    def z2(self) -> np.ndarray:
        return self.h2[self.ptr]

    def _delayed(self, h: np.ndarray, d: np.ndarray) -> np.ndarray:
        """h[t - d[i, j], lane, j] as (n_post, n_pre, lanes)."""
        idx = (self.ptr - d) % self.H
        return h[idx, :, np.arange(self.n)[None, :]]

    def inputs(self) -> tuple[np.ndarray, np.ndarray]:
        """par.inputs, ledger gap.noise: N(mean, 0.05) per lane, node and step, times the weight
        (or code.noise with noise_std_abs)."""
        p = self.p
        shape = (self.lanes, self.n)
        if not p.noise:
            return np.full(shape, p.w_cortex * p.cortex_mean), np.full(shape, -p.w_striatum * p.striatum_mean)
        if p.noise_std_abs is None:
            var = p.input_variance / (p.dt / 1000.0) if p.noise_units == "second" else p.input_variance
            sd1 = sd2 = np.sqrt(var)
            i1 = p.w_cortex * (p.cortex_mean + sd1 * self.rng.standard_normal(shape))
            i2 = -p.w_striatum * (p.striatum_mean + sd2 * self.rng.standard_normal(shape))
            return i1, i2
        # code.noise: N(0, std) added after the weights, in spk/s
        i1 = p.w_cortex * p.cortex_mean + p.noise_std_abs * self.rng.standard_normal(shape)
        i2 = -(p.w_striatum * p.striatum_mean + p.noise_std_abs * self.rng.standard_normal(shape))
        return i1, i2

    def step(self, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        p = self.p
        z1, z2 = self.h1[self.ptr], self.h2[self.ptr]
        a12 = self.K["K12"][:, None] * np.einsum("ij,ijb->bi", self._w["w12"], self._delayed(self.h2, self.d["d12"]))
        a21 = self.K["K21"][:, None] * np.einsum("ij,ijb->bi", self._w["w21"], self._delayed(self.h1, self.d["d21"]))
        a22 = self.K["K22"][:, None] * np.einsum("ij,ijb->bi", self._w["w22"], self._delayed(self.h2, self.d["d22"]))
        i1, i2 = self.inputs()
        x1 = a12 + i1
        if u is not None:
            x1 = x1 + self.alpha * u
        x2 = a21 + a22 + i2
        n1 = z1 + (p.dt / p.tau1) * (-z1 + sigmoid(x1, p.m1, p.b1))
        n2 = z2 + (p.dt / p.tau2) * (-z2 + sigmoid(x2, p.m2, p.b2))
        self.ptr = (self.ptr + 1) % self.H
        self.h1[self.ptr] = n1
        self.h2[self.ptr] = n2
        self.steps += 1
        return n1, n2
