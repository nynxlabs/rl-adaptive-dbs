"""Parameters of the delayed neural field STN-GPe model (Detorakis, Chaillet, Palfi & Senova 2015).

Each value cites its pawtrace item in .pawtrace/papers/detorakis2015/: a bare id is a spec item
(what the paper prints), `ledger gap.<id>` is a gap-fill or interpretation in that paper's ledger.
Units: rates spk/s, times ms, space on the normalized interval [0, 1] (physical [0, 15] mm) unless
a name says `_mm`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

L_MM = 15.0  # geom.domain: Omega = [0, 15] mm, normalized to [0, 1] (sim.space)
POP_MM = 2.5  # geom.domain: Omega1 = [0, 2.5] mm, Omega2 = [12.5, 15] mm, one population's length


@dataclass(frozen=True)
class Params:
    # eq.sigmoid
    m1: float = 300.0
    b1: float = 17.0
    m2: float = 400.0
    b2: float = 75.0
    # par.tau (ms)
    tau1: float = 6.0
    tau2: float = 14.0
    # par.K (signs from par.K: w12, w22 inhibitory, w21 excitatory; par.w11 = 0)
    K12: float = 30.0
    K21: float = 38.0
    K22: float = 2.55
    # par.sigma: variances; ledger gap.sigma_units reads them on one population's own [0, 1]
    # ("population"), from the printed l2 ||w22|| = 0.95 (claim.w22_norm)
    sigma12: float = 0.03
    sigma21: float = 0.03
    sigma22: float = 0.015
    # par.velocity, normalized (Table 2), per ms; delays d_j = |r - r'| / c_j (eq.delay)
    c1: float = 0.166
    c2: float = 0.09
    # geom.domain / geom.centers (mm); mu2 = 13.75, the centre of the printed Omega2 (ledger gap.mu2),
    # so the STN-GPe bands lie on the block diagonal as Fig. 2 (left) draws them
    omega1_mm: tuple[float, float] = (0.0, 2.5)
    omega2_mm: tuple[float, float] = (12.5, 15.0)
    mu1_mm: float = 1.25
    mu2_mm: float = 13.75
    # par.inputs: white noise, variance 0.05, around 27 (cortex) and 2 (striatum) spk/s,
    # times uniform weights 12.5 and 110; the striatal input enters with a minus sign
    cortex_mean: float = 27.0
    striatum_mean: float = 2.0
    input_variance: float = 0.05
    w_cortex: float = 12.5
    w_striatum: float = 110.0
    noise: bool = True               # par.inputs (False only for the theorem check: constant inputs)
    # ledger gap.noise: 0.05 is the variance of each 1 ms sample ("step"), or the intensity of a
    # continuous white noise per second, so each dt sample has variance 0.05 / (dt in s) ("second")
    noise_units: str = "step"
    # par.alpha: Gaussian, amplitude 1, centre 1.25 mm, variance 1.25 mm^2, zero outside Omega1
    alpha_amp: float = 1.0
    alpha_center_mm: float = 1.25
    alpha_var_mm2: float = 1.25
    # sim.space / sim.integrator
    m: int = 60
    dt: float = 1.0
    # ledger gap.grid: node k at the centre of cell k, (k + 0.5) / m; integrals weighted by 1/m
    quadrature: str = "riemann"      # "riemann" (dr' = 1/m) | "sum" (no weight; alternative reading)
    sigma_units: str = "population"  # "population" | "normalized" | "mm" (ledger gap.sigma_units)
    delay_rounding: str = "round"    # ledger gap.delay_steps: "round" | "floor" | "ceil"
    # ledger gap.delay_index: the Euler step from t to t + dt reads z_j(t - d) ("exact") or
    # z_j(t + dt - d) ("to_next", every delay one step shorter)
    delay_index: str = "exact"
    # ledger gap.w22_norm: how claim.w22_norm's 0.95 is computed: "matrix" = Frobenius norm of the
    # K22-scaled kernel array (no quadrature weight); "integral" = Eq. 4 with dr = 1/m
    w22_norm: str = "matrix"
    # Options below default to the paper-only reading. The other values are facts from the
    # authors' code (github gdetor/neuralfieldDBSmodel, commit 178b784), used only by the
    # code-informed / code-as-run configs and cited in the ledger as code.* entries.
    grid: str = "centers"            # "centers" (k + 0.5)/m | "linspace" linspace(0, 1, m) (code.grid)
    delay_offset: int = 0            # added to every delay step (code.delay_index: -1)
    kernel_shift: str = "centers"    # "centers" (mu2 - mu1) | "index" STN node a <-> GPe node a (code.kernels)
    sigma_form: str = "variance"     # "variance" exp(-x^2/(2 s)) | "std" exp(-x^2/(2 s^2)) (code.sigma)
    w22_form: str = "paper"          # "paper" -|r-r'| g22 | "code" -g22 on the code's GPe grid | "off" (code.w22)
    noise_std_abs: float | None = None   # None: weight x sqrt(variance); else std (spk/s) after weighting (code.noise)
    alpha_mode: str = "paper"        # "paper" | "code" (code.alpha)
    init: str = "zero"               # "zero" | "const" | "uniform" history (code.initial)
    init_rate: float = 0.0           # spk/s: the constant, or the uniform's upper end

    def with_(self, **kw) -> Params:
        return replace(self, **kw)


def nominal(**kw) -> Params:
    """Table 1/2 nominal values (protocols B-E)."""
    return Params(**kw)


SCALED = ("K12", "K21", "K22", "c1", "c2")  # proto.A: the five parameters varied +-35%


@dataclass(frozen=True)
class Sweep:
    """proto.A: ten values in +-35% of nominal for each of SCALED (ledger gap.sweep_values)."""

    rel: float = 0.35
    n: int = 10
    names: tuple[str, ...] = field(default=SCALED)

    def factors(self):
        import numpy as np

        return np.linspace(1.0 - self.rel, 1.0 + self.rel, self.n)
