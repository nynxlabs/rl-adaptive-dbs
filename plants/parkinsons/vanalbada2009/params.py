"""Parameters of the BGTCS model.

Each value cites its pawtrace item: `a:<id>` is .pawtrace/papers/vanalbada2009a (Paper I),
`b:<id>` is vanalbada2009b (Paper II), `ledger a:<id>` a gap-fill in vanalbada2009a's ledger.
Units: rates s^-1, potentials mV, connection strengths mV s, delays s.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# Population order used everywhere (a:arch.populations). "z" is the STN (varsigma in the paper).
POPS = ("e", "i", "d1", "d2", "p1", "p2", "z", "s", "r")
IDX = {p: k for k, p in enumerate(POPS)}

# Connections a <- b (a:arch.connections, a:arch.random_connectivity). Brainstem input n -> s is
# handled separately (nu_sn).
CONNECTIONS = (
    ("e", "e"), ("e", "i"), ("e", "s"),
    ("i", "e"), ("i", "i"), ("i", "s"),
    ("d1", "e"), ("d1", "d1"), ("d1", "s"),
    ("d2", "e"), ("d2", "d2"), ("d2", "s"),
    ("p1", "d1"), ("p1", "p2"), ("p1", "z"),
    ("p2", "d2"), ("p2", "p2"), ("p2", "z"),
    ("z", "e"), ("z", "p2"),
    ("s", "e"), ("s", "p1"), ("s", "r"),
    ("r", "e"), ("r", "s"),
)


def _healthy_nu() -> dict[str, float]:
    return {
        # a:par.nu_text (stated in § 3.2)
        "es": 0.4, "is": 0.4, "se": 0.8, "sr": -0.4, "re": 0.15, "d1e": 1.0, "d2e": 0.7,
        "sp1": -0.03, "d1s": 0.1, "d2s": 0.05,
        # ledger a:gap.nu_missing (derived from Table 3 and Paper II § 4.1; the maintainers asked, q.table2_rows)
        "ee": 1.6, "ie": 1.6, "ei": -1.9, "ii": -1.9, "sn": 0.5, "rs": 0.03,
        "d1d1": -0.3, "d2d2": -0.3, "p1d1": -0.1, "p1p2": -0.03, "p1z": 0.3,
        "p2d2": -0.3, "p2p2": -0.1, "p2z": 0.3, "ze": 0.1, "zp2": -0.04,
    }


def _delays() -> dict[str, float]:
    ms = 1e-3
    d = {  # a:par.delays (Table 2)
        "es": 35, "is": 35, "d1e": 2, "d2e": 2, "d1s": 2, "d2s": 2, "p1d1": 1, "p1p2": 1,
        "p1z": 1, "p2d2": 1, "p2z": 1, "ze": 1, "zp2": 1, "se": 50, "re": 50, "sp1": 3,
        "sr": 2, "rs": 2,
        # ledger a:gap.delays_local
        "ee": 0, "ei": 0, "ie": 0, "ii": 0, "d1d1": 0, "d2d2": 0, "p2p2": 0,
    }
    return {k: v * ms for k, v in d.items()}


@dataclass(frozen=True)
class Params:
    qmax: dict[str, float] = field(default_factory=lambda: {  # a:par.qmax
        "e": 300.0, "i": 300.0, "d1": 65.0, "d2": 65.0, "p1": 250.0, "p2": 300.0, "z": 500.0,
        "s": 300.0, "r": 500.0})
    theta: dict[str, float] = field(default_factory=lambda: {  # a:par.theta
        "e": 14.0, "i": 14.0, "d1": 19.0, "d2": 19.0, "p1": 10.0, "p2": 9.0, "z": 10.0,
        "s": 13.0, "r": 13.0})
    sigma: float = 3.8            # ledger a:gap.sigma
    nu: dict[str, float] = field(default_factory=_healthy_nu)
    tau: dict[str, float] = field(default_factory=_delays)
    alpha: float = 160.0          # a:par.alpha
    beta: float = 640.0           # a:par.beta
    gamma_e: float = 125.0        # a:par.gamma_e
    phi_n: float = 10.0           # a:par.phi_n (mean brainstem input)

    def with_changes(self, nu: dict[str, float] | None = None, theta: dict[str, float] | None = None,
                     **kw) -> "Params":
        return replace(self, nu={**self.nu, **(nu or {})}, theta={**self.theta, **(theta or {})}, **kw)


def healthy() -> Params:
    """The healthy (alert, eyes-open) state, Paper I Table 2 + ledger gap-fills."""
    return Params()


def full_parkinsonian() -> Params:
    """The 'full parkinsonian state' (a:pd.full_state, b:pd.full_state)."""
    return healthy().with_changes(
        nu={"d1e": 0.5, "d2e": 1.4, "p2p2": -0.07, "ee": 1.4, "ie": 1.4, "ei": -1.6, "ii": -1.6,
            "p2d2": -0.5},
        theta={"p2": 8.0, "z": 9.0})
