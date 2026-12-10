"""Parameters of the delayed STN-GPe firing-rate model (Nevado-Holgado, Terry & Bogacz 2010), with
the values Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 print for it (Eq. 8, §3).

Each value cites its pawtrace item in .pawtrace/papers/join2026/: a bare id is a spec item (what
Join 2026 prints), `ledger gap.<id>` is a gap-fill or interpretation in that paper's ledger.
Units: rates spk/s, times ms.

Join 2026 uses the names b1, b2 twice: for the input gains of Eq. 8 and for the sigmoid
parameters (spec item par.names_reused). Here the input gains are `g1`, `g2` and the sigmoid
parameters `B1`, `B2`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # par.coupling (c_ij >= 0, signs in eq.model: c12, c22 inhibitory)
    c11: float = 0.0
    c12: float = 3.0
    c21: float = 10.0
    c22: float = 0.9
    # par.input_gains (printed as b1, b2)
    g1: float = 5.0
    g2: float = 139.4
    # par.tau (ms)
    tau1: float = 6.0
    tau2: float = 14.0
    # par.delays (ms)
    d11: float = 4.0
    d12: float = 6.0
    d21: float = 6.0
    d22: float = 4.0
    # eq.sigmoid (printed as m1, b1, m2, b2)
    M1: float = 300.0
    B1: float = 17.0
    M2: float = 400.0
    B2: float = 75.0
    # sim.dt: 0.1 ms
    dt: float = 0.1
    # Sign of the striatal term g2 u2 in the GPe sigmoid: +1 as Join 2026 Eq. 8b prints it
    # (ledger gap.u2_sign)
    u2_sign: float = 1.0
    # How delayed states enter one integration step (ledger gap.solver):
    #   "linear": RK4 with the delayed states interpolated linearly at each stage
    #   "hold":   RK4 with the delayed states held at their value at the step's start
    delay_interp: str = "linear"
    # Initial history for t <= 0 (ledger gap.history): "zero" (x1 = x2 = 0) or "fixed_point"
    # (the equilibrium for the inputs at t = 0)
    history: str = "zero"

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)
