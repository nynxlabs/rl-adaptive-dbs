"""pawtrace panel entries for Detorakis, Chaillet, Palfi & Senova 2015 (`fn(config, seed) -> series`).

detorakis-nominal   protocol A at nominal values: main harmonic, amplitude, onset checks, ||w22||
detorakis-sweep     protocol A: 10^5 runs over +-35% of K12, K21, K22, c1, c2 (Fig. 3)
detorakis-protB     Eq. 2, k_c = 2 from t = 0.5 s (Fig. 5) + the theorem check (constant inputs)
detorakis-protC     50% of alpha silenced, k_c = 2 (Fig. 6); degeneracy x gain grid (Fig. 7)
detorakis-protD     single light source, Eq. 5, k_c = 6.5 (Fig. 8)
detorakis-protE     acquisition delay T, Eq. 6 (Fig. 9, Fig. 10 grid)

Item ids refer to .pawtrace/papers/detorakis2015/. Our measurement rules (ledger gap.measure):
- the signal is the spatial mean of the STN (or GPe) nodes;
- the main harmonic is the arg-max of |FFT| of that mean minus its own mean over [500, 1000) ms
  (zero-padded to 8192 points); a run whose half peak-to-peak there is below `zero_amp` (5 spk/s)
  scores 0 Hz;
- the oscillation amplitude is half the peak-to-peak of the STN mean over [600, 1000) ms (100 ms
  after the 0.5 s onset); the open-loop amplitude is the same window of a k_c = 0 lane with the
  same noise; "disrupted" means closed / open <= 0.5.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from controllers.parkinsons.baselines.field_proportional import FieldProportional
from plants.parkinsons.detorakis2015 import (
    Params,
    STNGPeField,
    Sweep,
    alpha_profile,
    sigmoid,
    silence,
    w22_l2_norm,
)

PARAM_KEYS = ("quadrature", "sigma_units", "delay_rounding", "mu2_mm", "m", "dt", "delay_index", "w22_norm", "noise_units",
              # code.* options (authors' code, commit 178b784); defaults = paper-only reading
              "grid", "delay_offset", "kernel_shift", "sigma_form", "w22_form", "noise_std_abs",
              "alpha_mode", "init", "init_rate", "noise", "cortex_mean", "striatum_mean", "K22")


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _params(config: dict, **kw) -> Params:
    p = Params(**{k: config[k] for k in PARAM_KEYS if k in config}, **kw)
    s = float(config.get("delay_scale", 1.0))   # ledger dev.delay_scale (a deviation; 1 = as printed)
    return p.with_(c1=p.c1 / s, c2=p.c2 / s) if s != 1.0 else p


def _win(config: dict, key: str, default: tuple[float, float]) -> tuple[int, int]:
    lo, hi = config.get(key, default)
    dt = float(config.get("dt", 1.0))
    return round(lo / dt), round(hi / dt)


def main_harmonic(x: np.ndarray, dt_ms: float, nfft: int = 8192) -> np.ndarray:
    """Arg-max frequency (Hz) of |FFT| along axis 0 after removing the mean."""
    s = x - x.mean(0, keepdims=True)
    F = np.abs(np.fft.rfft(s, n=max(nfft, len(s)), axis=0))
    f = np.fft.rfftfreq(max(nfft, len(s)), dt_ms / 1000.0)
    return f[np.argmax(F, axis=0)]


def half_pp(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x.max(0) - x.min(0))


def amplitude(x: np.ndarray, config: dict) -> np.ndarray:
    """ledger gap.measure (half peak-to-peak) or code.amplitude (`amp_def: pp`, peak-to-peak)."""
    return 2.0 * half_pp(x) if config.get("amp_def", "half_pp") == "pp" else half_pp(x)


def _blackmanharris(n: int) -> np.ndarray:
    k = 2.0 * np.pi * np.arange(n) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)


def harmonic(z: np.ndarray, config: dict, dt_ms: float) -> np.ndarray:
    """Main harmonic (Hz) per lane of a (steps, lanes) record.

    paper rule (ledger gap.harmonic): arg-max |FFT| over `freq_window_ms` after removing the mean,
    zero-padded; 0 Hz when the half peak-to-peak there is under `zero_amp`.
    code rule (code.harmonic): remove a linear trend from the whole record, Blackman-Harris window,
    arg-max |rfft| bin (no padding); the bin may be 0 ('was zero')."""
    if config.get("harmonic", "paper") == "code":
        t = np.arange(len(z), dtype=float)[:, None]
        tc = t - t.mean()
        slope = (tc * (z - z.mean(0))).sum(0) / (tc**2).sum()
        d = z - z.mean(0) - slope * tc
        F = np.abs(np.fft.rfft(d * _blackmanharris(len(z))[:, None], axis=0))
        return np.argmax(F, axis=0) * (1000.0 / (len(z) * dt_ms))
    a0, a1 = _win(config, "freq_window_ms", (500.0, 1000.0))
    x = z[a0:a1]
    return np.where(half_pp(x) >= float(config.get("zero_amp", 5.0)), main_harmonic(x, dt_ms), 0.0)


def _open_amp(op: dict, config: dict) -> np.ndarray:
    """Open-loop amplitude: the k_c = 0 run over `open_window_ms` (ledger gap.measure: the same
    window as the closed loop; code.amplitude: [100, 400) ms, before the onset)."""
    o0, o1 = _win(config, "open_window_ms", tuple(config.get("amp_window_ms", (600.0, 1000.0))))
    return amplitude(op["z1"][o0:o1], config)


def simulate(p: Params, lanes: int, seed: int, tf_ms: float, ctrl: FieldProportional | None = None,
             t_on_ms: float = 500.0, K: dict | None = None, alpha: np.ndarray | None = None):
    """Run `lanes` copies; returns STN/GPe spatial means (steps, lanes) and |u| max per step."""
    m = STNGPeField(p, lanes=lanes, seed=seed, K=K, alpha=alpha)
    steps = round(tf_ms / p.dt)
    on = round(t_on_ms / p.dt)
    z1m = np.empty((steps, lanes))
    z2m = np.empty((steps, lanes))
    umax = np.zeros((steps, lanes))
    umean = np.zeros((steps, lanes))
    for k in range(steps):
        u = None
        if ctrl is not None:
            u_k = ctrl(m.z1)                      # observed every step, applied from t_on
            if k >= on:
                u = u_k
                umax[k] = np.abs(np.broadcast_to(u_k, m.z1.shape)).max(-1)
                umean[k] = np.broadcast_to(u_k, m.z1.shape).mean(-1)
        z1, z2 = m.step(u)
        z1m[k], z2m[k] = z1.mean(-1), z2.mean(-1)
    return {"z1": z1m, "z2": z2m, "umax": umax, "umean": umean}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


# ---------------------------------------------------------------- detorakis-nominal
def nominal(config: dict, seed: int) -> dict:
    p = _params(config)
    tf = float(config.get("tf_ms", 1000.0))
    a0, a1 = _win(config, "freq_window_ms", (500.0, 1000.0))
    lanes = int(config.get("lanes", 8))
    r = simulate(p, lanes, seed, tf)
    feats = {}
    for pop in ("z1", "z2"):
        x = r[pop][a0:a1]
        name = "stn" if pop == "z1" else "gpe"
        feats[f"f_{name}_hz"] = float(np.median(harmonic(r[pop], config, p.dt)))
        feats[f"amp_{name}"] = float(np.median(amplitude(x, config)))
        feats[f"mean_{name}"] = float(x.mean())
    # claim.A_onset: weak STN-GPe weights or fast axons stop the oscillation (factors are ours)
    for label, kw in (("onset_lowK", {"K12": 0.1 * p.K12, "K21": 0.1 * p.K21}),
                      ("onset_fastc", {"c1": 10 * p.c1, "c2": 10 * p.c2})):
        q = p.with_(**{k: v for k, v in kw.items() if k in ("c1", "c2")})
        K = {k: v for k, v in kw.items() if k.startswith("K")}
        rr = simulate(q, lanes, seed, tf, K=K or None)
        feats[f"amp_stn_{label}"] = float(np.median(amplitude(rr["z1"][a0:a1], config)))
    # sensitivity, not a gate (q.nominal_freq): main harmonic with all delays scaled by s
    for s in config.get("delay_scales", []):
        rr = simulate(p.with_(c1=p.c1 / s, c2=p.c2 / s), lanes, seed, tf)
        feats[f"f_stn_delay_x{s:g}"] = float(np.median(harmonic(rr["z1"], config, p.dt)))
    feats["w22_l2_norm"] = w22_l2_norm(p)
    xs = np.linspace(-2000, 2000, 400001)
    feats["max_slope_S1"] = float(np.max(np.gradient(sigmoid(xs, p.m1, p.b1), xs)))
    feats["max_slope_S2"] = float(np.max(np.gradient(sigmoid(xs, p.m2, p.b2), xs)))
    t = np.arange(r["z1"].shape[0]) * p.dt
    return {"stn_mean": _curve(t, r["z1"][:, 0]), "gpe_mean": _curve(t, r["z2"][:, 0]), "features": _table(feats)}


# ---------------------------------------------------------------- detorakis-sweep
def sweep(config: dict, seed: int) -> dict:
    """proto.A: every combination of ten factors for K12, K21, K22, c1, c2 (10^5 runs)."""
    p = _params(config)
    sw = Sweep(n=int(config.get("values_per_param", 10)))
    fac = sw.factors()
    tf = float(config.get("tf_ms", 1000.0))
    a0, a1 = _win(config, "freq_window_ms", (500.0, 1000.0))
    zero_amp = float(config.get("zero_amp", 5.0))
    lo, hi = config.get("band_hz", (13.0, 25.0))
    code_f = config.get("harmonic", "paper") == "code"
    gK = np.stack(np.meshgrid(fac, fac, fac, indexing="ij"), -1).reshape(-1, 3)
    res = {k: [] for k in ("f_stn", "f_gpe", "a_stn", "a_gpe")}
    t0 = time.time()
    combos = [(f1, f2) for f1 in fac for f2 in fac]
    for i, (f1, f2) in enumerate(combos):
        q = p.with_(c1=p.c1 * f1, c2=p.c2 * f2)
        K = {"K12": p.K12 * gK[:, 0], "K21": p.K21 * gK[:, 1], "K22": p.K22 * gK[:, 2]}
        r = simulate(q, len(gK), seed + 7919 * i, tf, K=K)
        for pop, nm in (("z1", "stn"), ("z2", "gpe")):
            x = r[pop][a0:a1]
            if code_f:   # code.harmonic: whole record, detrended, Blackman-Harris; bin 0 = 'zero'
                f = harmonic(r[pop], config, q.dt)
                res[f"f_{nm}"].append(f)
                res[f"a_{nm}"].append(np.where(f > 0, np.inf, 0.0))
            else:
                res[f"f_{nm}"].append(main_harmonic(x, q.dt))
                res[f"a_{nm}"].append(half_pp(x))
        if i % 10 == 9:
            _log(f"sweep {i + 1}/{len(combos)} c-combos ({time.time() - t0:.0f} s)")
    out, feats = {}, {"n_runs": float(len(combos) * len(gK))}
    for nm in ("stn", "gpe"):
        f = np.concatenate(res[f"f_{nm}"])
        a = np.concatenate(res[f"a_{nm}"])
        osc = a >= zero_amp
        fs = np.where(osc, f, 0.0)
        feats[f"n_osc_{nm}"] = float(osc.sum())
        feats[f"n_zero_{nm}"] = float((~osc).sum())
        feats[f"n_osc_outside_band_{nm}"] = float((osc & ((f < lo) | (f > hi))).sum())
        feats[f"f_min_osc_{nm}"] = float(f[osc].min()) if osc.any() else float("nan")
        feats[f"f_max_osc_{nm}"] = float(f[osc].max()) if osc.any() else float("nan")
        # without the amplitude rule (every run's arg-max, noise-driven ones too)
        feats[f"n_any_outside_band_{nm}"] = float(((f < lo) | (f > hi)).sum())
        edges = np.arange(0.0, 41.0, 1.0)
        h, _ = np.histogram(fs, bins=edges)
        out[f"hist_{nm}"] = _curve(edges[:-1], h)
    out["features"] = _table(feats)
    return out


# ---------------------------------------------------------------- detorakis-protB
def prot_b(config: dict, seed: int) -> dict:
    p = _params(config)
    tf = float(config.get("tf_ms", 1000.0))
    t_on = float(config.get("t_on_ms", 500.0))
    b0, b1 = _win(config, "amp_window_ms", (600.0, 1000.0))
    R = int(config.get("realizations", 10))
    kc = float(config.get("kc", 2.0))
    # open and closed loop run separately with the same seed and lane count, so lane i gets the
    # same noise in both (the plant draws its noise independently of the stimulation)
    op = simulate(p, R, seed, tf)
    cl = simulate(p, R, seed, tf, ctrl=FieldProportional(kc, config.get("zref", 0.0)), t_on_ms=t_on)
    a_op, a_cl = _open_amp(op, config), amplitude(cl["z1"][b0:b1], config)
    feats = {"amp_open": float(np.median(a_op)), "amp_closed": float(np.median(a_cl)),
             "ratio": float(np.median(a_cl / a_op)),
             "umax_closed": float(np.median(cl["umax"][b0:b1].max(0)))}
    # claim.theorem: constant inputs (no noise), k_c in {2, 6, 12}, 2 s; amplitude over the last 0.5 s
    q = p.with_(noise=False)
    tf_th = float(config.get("theorem_tf_ms", 2000.0))
    c0 = round((tf_th - 500.0) / p.dt)
    for k in config.get("theorem_kc", [2.0, 6.0, 12.0]):
        r = simulate(q, 1, seed, tf_th, ctrl=FieldProportional(k, 0.0), t_on_ms=0.0)
        feats[f"theorem_amp_kc{k:g}"] = float(amplitude(r["z1"][c0:], config)[0])
    r = simulate(q, 1, seed, tf_th)
    feats["theorem_amp_open"] = float(amplitude(r["z1"][c0:], config)[0])
    t = np.arange(cl["z1"].shape[0]) * p.dt
    return {"stn_mean": _curve(t, cl["z1"][:, 0]), "gpe_mean": _curve(t, cl["z2"][:, 0]),
            "u_mean": _curve(t, cl["umean"][:, 0]), "features": _table(feats)}


# ---------------------------------------------------------------- detorakis-protC
def prot_c(config: dict, seed: int) -> dict:
    p = _params(config)
    tf = float(config.get("tf_ms", 1000.0))
    t_on = float(config.get("t_on_ms", 500.0))
    b0, b1 = _win(config, "amp_window_ms", (600.0, 1000.0))
    R = int(config.get("realizations", 10))
    degs = [float(d) for d in config.get("degeneracy_pct", [0, 25, 50, 75, 100])]
    kcs = [float(k) for k in config.get("kc_list", [2, 6, 12])]
    base = alpha_profile(p)
    zref = float(config.get("zref", 0.0))
    # code.silencing: node counts per degeneracy level (keys stay the printed percentages)
    counts = config.get("silence_counts")
    frac = {d: (float(c) / base.size if counts else d / 100.0) for d, c in zip(degs, counts or degs)}
    op = simulate(p, R, seed, tf)
    a_op = _open_amp(op, config)
    feats = {"amp_open": float(np.median(a_op))}
    out = {}
    for kc in kcs:
        ys = []
        for d in degs:
            rng = np.random.default_rng([seed, int(d)])          # one draw per realization lane
            alpha = np.stack([silence(base, frac[d], rng) for _ in range(R)])
            r = simulate(p, R, seed, tf, ctrl=FieldProportional(kc, zref), t_on_ms=t_on, alpha=alpha)
            a = amplitude(r["z1"][b0:b1], config)
            feats[f"amp_d{d:g}_kc{kc:g}"] = float(np.median(a))
            feats[f"pp_d{d:g}_kc{kc:g}"] = float(np.median(2 * half_pp(r["z1"][b0:b1])))
            ys.append(float(np.median(a)))
            if d == 50 and kc == kcs[0]:
                t = np.arange(r["z1"].shape[0]) * p.dt
                out["stn_mean_d50"] = _curve(t, r["z1"][:, 0])
                out["gpe_mean_d50"] = _curve(t, r["z2"][:, 0])
        out[f"amp_vs_degeneracy_kc{kc:g}"] = _curve(degs, ys)
    out["features"] = _table(feats)
    return out


# ---------------------------------------------------------------- detorakis-protD
def prot_d(config: dict, seed: int) -> dict:
    p = _params(config)
    tf = float(config.get("tf_ms", 1000.0))
    t_on = float(config.get("t_on_ms", 500.0))
    b0, b1 = _win(config, "amp_window_ms", (600.0, 1000.0))
    R = int(config.get("realizations", 10))
    op = simulate(p, R, seed, tf)
    d = simulate(p, R, seed, tf, t_on_ms=t_on,
                 ctrl=FieldProportional(float(config.get("kc", 6.5)), float(config.get("zref", 0.0)), mode="single", dr=1.0 / p.m,
                                        single_norm=config.get("single_norm", "integral")))
    b = simulate(p, R, seed, tf, t_on_ms=t_on,
                 ctrl=FieldProportional(float(config.get("kc_b", 2.0)), float(config.get("zref", 0.0))))
    a_op, a_d = _open_amp(op, config), amplitude(d["z1"][b0:b1], config)
    feats = {"amp_open": float(np.median(a_op)), "amp_closed": float(np.median(a_d)),
             "ratio": float(np.median(a_d / a_op)),
             "umax_single": float(np.median(d["umax"][b0:b1].max(0))),
             "umax_protB": float(np.median(b["umax"][b0:b1].max(0)))}
    t = np.arange(d["z1"].shape[0]) * p.dt
    return {"stn_mean": _curve(t, d["z1"][:, 0]), "gpe_mean": _curve(t, d["z2"][:, 0]),
            "u": _curve(t, d["umean"][:, 0]), "features": _table(feats)}


# ---------------------------------------------------------------- detorakis-protE
def prot_e(config: dict, seed: int) -> dict:
    p = _params(config)
    tf = float(config.get("tf_ms", 1000.0))
    t_on = float(config.get("t_on_ms", 500.0))
    b0, b1 = _win(config, "amp_window_ms", (600.0, 1000.0))
    R = int(config.get("realizations", 10))
    Ts = [float(T) for T in config.get("T_ms", [1, 3, 5, 7, 8, 9, 10, 13, 15, 20])]
    kcs = [float(k) for k in config.get("kc_list", [2, 6, 12])]
    thr = float(config.get("disrupted_ratio", 0.5))
    zref = float(config.get("zref", 0.0))
    # code.control_delay: the code reads X1[i - T] while stepping from X1[i - 1], i.e. T - 1 steps
    # older than the undelayed controller (-1); the paper's T reading is offset 0
    off = int(config.get("control_delay_offset", 0))
    op = simulate(p, R, seed, tf)
    a_op = _open_amp(op, config)
    feats = {"amp_open": float(np.median(a_op))}
    out = {}
    ratios = {}
    for kc in kcs:
        ys = []
        for T in Ts:
            ctrl = FieldProportional(kc, zref, delay_steps=max(0, round(T / p.dt) + off))
            r = simulate(p, R, seed, tf, ctrl=ctrl, t_on_ms=t_on)
            a = amplitude(r["z1"][b0:b1], config)
            q = float(np.median(a / a_op))
            ratios[(kc, T)] = q
            feats[f"ratio_T{T:g}_kc{kc:g}"] = q
            ys.append(float(np.median(a)))
        out[f"amp_vs_T_kc{kc:g}"] = _curve(Ts, ys)
        bad = [T for T in Ts if ratios[(kc, T)] > thr]
        feats[f"first_undisrupted_T_kc{kc:g}"] = float(min(bad)) if bad else 1e9   # 1e9: none in the list
        ok_below = [ratios[(kc, T)] for T in Ts if T <= 9]
        feats[f"max_ratio_T_le9_kc{kc:g}"] = float(max(ok_below)) if ok_below else float("nan")
    feats["max_ratio_grid"] = float(max(ratios.values()))
    out["features"] = _table(feats)
    return out
