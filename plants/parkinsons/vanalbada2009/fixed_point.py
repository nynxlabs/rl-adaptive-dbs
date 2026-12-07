"""Fixed points of the BGTCS (Paper I § 3.3, Eq. 4-5 and F1-F5) and linear loop gains (Paper II
Eq. 6). The low-firing-rate fixed point is the physiological one (a:eq.fixed_point)."""
from __future__ import annotations

import math

from .params import Params


def _sig(p: Params, a: str, v: float) -> float:
    return p.qmax[a] / (1.0 + math.exp(-(v - p.theta[a]) / p.sigma))


def _root(f, lo: float, hi: float, n: int = 80) -> float:
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _chain(p: Params, ps: float) -> dict[str, float]:
    nu, r = p.nu, {"s": ps}
    r["e"] = _root(lambda x: x - _sig(p, "e", (nu["ee"] + nu["ei"]) * x + nu["es"] * ps), 0.0, p.qmax["e"])
    r["i"] = r["e"]  # identical equations under a:arch.random_connectivity with equal Qmax, theta
    r["d1"] = _root(lambda x: x - _sig(p, "d1", nu["d1e"] * r["e"] + nu["d1d1"] * x + nu["d1s"] * ps), 0.0, p.qmax["d1"])
    r["d2"] = _root(lambda x: x - _sig(p, "d2", nu["d2e"] * r["e"] + nu["d2d2"] * x + nu["d2s"] * ps), 0.0, p.qmax["d2"])
    stn = lambda x: _sig(p, "z", nu["ze"] * r["e"] + nu["zp2"] * x)
    r["p2"] = _root(lambda x: x - _sig(p, "p2", nu["p2d2"] * r["d2"] + nu["p2p2"] * x + nu["p2z"] * stn(x)), 0.0, p.qmax["p2"])
    r["z"] = stn(r["p2"])
    r["p1"] = _sig(p, "p1", nu["p1d1"] * r["d1"] + nu["p1p2"] * r["p2"] + nu["p1z"] * r["z"])
    r["r"] = _sig(p, "r", nu["re"] * r["e"] + nu["rs"] * ps)
    return r


def potentials(p: Params, r: dict[str, float], phi_n: float | None = None) -> dict[str, float]:
    """V_a = sum_b nu_ab phi_b for steady rates r."""
    nu, n = p.nu, p.phi_n if phi_n is None else phi_n
    return {
        "e": nu["ee"] * r["e"] + nu["ei"] * r["i"] + nu["es"] * r["s"],
        "i": nu["ie"] * r["e"] + nu["ii"] * r["i"] + nu["is"] * r["s"],
        "d1": nu["d1e"] * r["e"] + nu["d1d1"] * r["d1"] + nu["d1s"] * r["s"],
        "d2": nu["d2e"] * r["e"] + nu["d2d2"] * r["d2"] + nu["d2s"] * r["s"],
        "p1": nu["p1d1"] * r["d1"] + nu["p1p2"] * r["p2"] + nu["p1z"] * r["z"],
        "p2": nu["p2d2"] * r["d2"] + nu["p2p2"] * r["p2"] + nu["p2z"] * r["z"],
        "z": nu["ze"] * r["e"] + nu["zp2"] * r["p2"],
        "s": nu["se"] * r["e"] + nu["sp1"] * r["p1"] + nu["sr"] * r["r"] + nu["sn"] * n,
        "r": nu["re"] * r["e"] + nu["rs"] * r["s"],
    }


def fixed_point(p: Params, phi_n: float | None = None, which: str = "low") -> dict[str, float]:
    """Steady-state rates (s^-1). Scans F5(phi_s) for sign changes and returns the lowest
    (`which="low"`) or all roots' rates (`which="all"` returns a list)."""
    n = p.phi_n if phi_n is None else phi_n
    f5 = lambda ps: ps - _sig(p, "s", potentials(p, _chain(p, ps), n)["s"])
    grid = [1e-6 + k * (p.qmax["s"] - 2e-6) / 3000 for k in range(3001)]
    roots, prev = [], f5(grid[0])
    for a, b in zip(grid, grid[1:]):
        fb = f5(b)
        if (prev < 0) != (fb < 0):
            roots.append(_root(f5, a, b))
            if which == "low":
                break
        prev = fb
    if not roots:
        raise RuntimeError("no fixed point found")
    rates = [_chain(p, ps) for ps in roots]
    return rates[0] if which == "low" else rates


def loop_gains(p: Params, phi_n: float | None = None) -> dict[str, float]:
    """Paper II loop gains at the low fixed point (b:eq.gain; b:claim.gains_healthy_pd)."""
    r = fixed_point(p, phi_n)
    rho = {a: r[a] / p.sigma * (1 - r[a] / p.qmax[a]) for a in r}
    G = lambda a, b: rho[a] * p.nu[a + b]
    return {
        "gee_plus_gei": G("e", "e") + G("e", "i"),
        "direct": G("e", "s") * G("s", "p1") * G("p1", "d1") * G("d1", "e"),
        "indirect": G("e", "s") * G("s", "p1") * G("p1", "z") * G("z", "p2") * G("p2", "d2") * G("d2", "e"),
        "hyperdirect": G("e", "s") * G("s", "p1") * G("p1", "z") * G("z", "e"),
        "stn_gpe": G("p2", "z") * G("z", "p2"),
    }
