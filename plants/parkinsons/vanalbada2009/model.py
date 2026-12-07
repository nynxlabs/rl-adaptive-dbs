"""Time integration of the BGTCS, batched over independent copies ("lanes").

Equations (a:eq.dendritic, a:eq.wave, b:eq.dynamics), spatially uniform:
    V_a'' = alpha beta (U_a - V_a) - (alpha + beta) V_a',   U_a = sum_b nu_ab phi_b(t - tau_ab)
    phi_a = S_a(V_a) for every population except e;
    phi_e'' = gamma_e^2 (S_e(V_e) - phi_e) - 2 gamma_e phi_e'   (damped wave, no Laplacian).
Brainstem input phi_n(t) = phi_n + noise_sd * N(0, 1) each step (b:proto.noise_spectra).
Step dt (grado2018 plant.dt = 1 ms). Integrator (ledger b:gap.integrator): "exact" (default)
integrates each linear second-order filter exactly over the step with its input held constant
(zero-order hold), so the filters keep their poles at any dt; "euler" is forward Euler, kept for
comparison (at 1 ms it shifts this model's resonances and can destabilize stable states).
DBS (grado2018 plant.stimulus): a pulse adds Delta V straight to V_STN after the step.
Every lane starts at the low fixed point, its delay history filled with the fixed-point rates.
"""
from __future__ import annotations

import numpy as np

from .fixed_point import fixed_point, potentials
from .params import CONNECTIONS, IDX, POPS, Params


def _zoh(l1: float, l2: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact one-step map of x'' - (l1 + l2) x' + l1 l2 x = l1 l2 u (poles l1, l2 < 0, unit DC
    gain) for (x, x') with u held constant over dt: returns A (2x2) and B (2,)."""
    M = np.array([[0.0, 1.0], [-l1 * l2, l1 + l2]])
    # matrix exponential of a 2x2 via its (possibly repeated) eigenvalues
    if abs(l1 - l2) < 1e-12:
        e = np.exp(l1 * dt)
        A = e * (np.eye(2) + dt * (M - l1 * np.eye(2)))
    else:
        e1, e2 = np.exp(l1 * dt), np.exp(l2 * dt)
        A = (e1 * (M - l2 * np.eye(2)) - e2 * (M - l1 * np.eye(2))) / (l1 - l2)
    # x_{k+1} = A x_k + (I - A) x_ss with x_ss = (u, 0)
    B = (np.eye(2) - A)[:, 0]
    return A, B


class BGTCS:
    def __init__(self, params: Params, n: int = 1, dt: float = 1e-3, noise_sd: float = 2.0,
                 rng: np.random.Generator | None = None, phi_n: float | None = None,
                 method: str = "exact"):
        if method not in ("exact", "euler"):
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.p, self.n, self.dt = params, int(n), float(dt)
        self._Ad, self._Bd = _zoh(-params.alpha, -params.beta, self.dt)
        self._Aw, self._Bw = _zoh(-params.gamma_e, -params.gamma_e, self.dt)
        self.noise_sd = float(noise_sd)
        self.phi_n = params.phi_n if phi_n is None else float(phi_n)
        self.rng = rng if rng is not None else np.random.default_rng()
        P = len(POPS)
        # delay groups: steps -> weight matrix (a <- b)
        groups: dict[int, np.ndarray] = {}
        for a, b in CONNECTIONS:
            key = a + b
            steps = params.tau[key] / self.dt
            if abs(steps - round(steps)) > 1e-9:
                raise ValueError(f"delay tau_{key} = {params.tau[key]} s is not a multiple of dt = {dt}")
            W = groups.setdefault(int(round(steps)), np.zeros((P, P)))
            W[IDX[a], IDX[b]] = params.nu[key]
        self._groups = sorted(groups.items())
        self.L = max(groups) + 1
        self.qmax = np.array([params.qmax[a] for a in POPS])[:, None]
        self.theta = np.array([params.theta[a] for a in POPS])[:, None]
        self._is = IDX["s"]
        self._ie = IDX["e"]
        self._iz = IDX["z"]
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        r = fixed_point(self.p, self.phi_n)
        v = potentials(self.p, r, self.phi_n)
        P = len(POPS)
        self.V = np.repeat(np.array([v[a] for a in POPS])[:, None], self.n, axis=1)
        self.dV = np.zeros((P, self.n))
        self.pe = np.full(self.n, r["e"])
        self.dpe = np.zeros(self.n)
        rates = np.array([r[a] for a in POPS])[:, None]
        self.H = np.repeat(np.repeat(rates[None], self.L, axis=0), self.n, axis=2)  # (L, P, n)
        self.t = 0
        self.fixed_rates = r

    def rates(self) -> np.ndarray:
        """Current firing-rate fields phi (P, n): S(V) except the cortical wave field."""
        q = self.qmax / (1.0 + np.exp(-(self.V - self.theta) / self.p.sigma))
        q[self._ie] = self.pe
        return q

    # ------------------------------------------------------------ one step
    def step(self, stim_dv: np.ndarray | float | None = None) -> None:
        p, dt = self.p, self.dt
        phi = self.rates()
        self.H[self.t % self.L] = phi
        U = np.zeros_like(self.V)
        for d, W in self._groups:
            U += W @ self.H[(self.t - d) % self.L]
        noise = self.noise_sd * self.rng.standard_normal(self.n) if self.noise_sd else 0.0
        U[self._is] += p.nu["sn"] * (self.phi_n + noise)
        Qe = p.qmax["e"] / (1.0 + np.exp(-(self.V[self._ie] - p.theta["e"]) / p.sigma))
        if self.method == "exact":
            A, B = self._Ad, self._Bd
            V, dV = self.V, self.dV
            self.V = A[0, 0] * V + A[0, 1] * dV + B[0] * U
            self.dV = A[1, 0] * V + A[1, 1] * dV + B[1] * U
            A, B = self._Aw, self._Bw
            pe, dpe = self.pe, self.dpe
            self.pe = A[0, 0] * pe + A[0, 1] * dpe + B[0] * Qe
            self.dpe = A[1, 0] * pe + A[1, 1] * dpe + B[1] * Qe
        else:
            ab, apb = p.alpha * p.beta, p.alpha + p.beta
            V_new = self.V + dt * self.dV
            self.dV = self.dV + dt * (ab * (U - self.V) - apb * self.dV)
            self.V = V_new
            g = p.gamma_e
            pe_new = self.pe + dt * self.dpe
            self.dpe = self.dpe + dt * (g * g * (Qe - self.pe) - 2.0 * g * self.dpe)
            self.pe = pe_new
        if stim_dv is not None:
            self.V[self._iz] += stim_dv
        self.t += 1

    # ------------------------------------------------------------ helpers
    def lfp(self) -> np.ndarray:
        """GPi voltage (mV) per lane: the signal Grado et al. record (grado2018 plant.lfp)."""
        return self.V[IDX["p1"]].copy()

    def run(self, steps: int, record: tuple[str, ...] = ("p1",), what: str = "V",
            stim_dv=None) -> dict[str, np.ndarray]:
        """Run `steps` steps without control; return {pop: (steps, n)} of V (or rates)."""
        out = {a: np.empty((steps, self.n)) for a in record}
        for k in range(steps):
            self.step(stim_dv)
            src = self.V if what == "V" else self.rates()
            for a in record:
                out[a][k] = src[IDX[a]]
        return out
