"""pawtrace panel entries for Grado, Johnson & Netoff 2018 (`fn(config, seed) -> series`).

grado-baseline  the plant's GPi spectra (healthy, DD, DD + cDBS) and beta power off / cDBS
grado-fig7      the 64^3 sweep over phase x threshold x amplitude (Fig. 7)
grado-table1    1000 trials x 100 evaluations of BO, DIRect and Nelder-Mead in 3D; regret fit

Long stages cache their arrays as .npz under config["cache_dir"] (keyed by the config), so a
rerun picks up where a stopped one left off. Run them through `heavy`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from adapters.grado2018 import PARAMS, ADCConfig, baselines, regret_fit, run_trials, sweep
from controllers.parkinsons.adc.inner import ContinuousStimulator, power_db
from plants.parkinsons.vanalbada2009 import BGTCS, full_parkinsonian, healthy


def _cfg(config: dict) -> ADCConfig:
    keys = ADCConfig().__dict__.keys()
    c = ADCConfig(**{k: v for k, v in config.items() if k in keys and k != "bounds"})
    if "bounds" in config:
        c.bounds = {k: tuple(v) for k, v in config["bounds"].items()}
    return c


def _cache(config: dict, stage: str, extra: dict) -> Path:
    d = Path(config.get("cache_dir", ".pawtrace/runs/cache/grado2018"))
    d.mkdir(parents=True, exist_ok=True)
    key = json.dumps({"cfg": _cfg(config).to_dict(), **extra}, sort_keys=True, default=str)
    return d / f"{stage}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _psd(x: np.ndarray, fs: float, seg: int = 2000):
    X = x[: (len(x) // seg) * seg].reshape(-1, seg, x.shape[1])
    X = X - X.mean(1, keepdims=True)
    S = (np.abs(np.fft.rfft(X * np.hanning(seg)[None, :, None], axis=1)) ** 2).mean((0, 2))
    return np.fft.rfftfreq(seg, 1.0 / fs), S


def _peak(f, S, lo=12.0, hi=35.0):
    b = (f >= lo) & (f <= hi)
    k = int(np.argmax(S[b]))
    fp, sp = float(f[b][k]), float(S[b][k])
    above = f[b][S[b] >= sp / 4.0]           # -6 dB in power
    # contiguous span around the peak
    fb = f[b]
    i0 = k
    while i0 > 0 and S[b][i0 - 1] >= sp / 4.0:
        i0 -= 1
    i1 = k
    while i1 < len(fb) - 1 and S[b][i1 + 1] >= sp / 4.0:
        i1 += 1
    return fp, sp, float(fb[i1] - fb[i0]) / 2.0


# ---------------------------------------------------------------- grado-baseline
def baseline(config: dict, seed: int) -> dict:
    """GPi voltage spectra (healthy, DD, DD + 130 Hz cDBS at `cdbs_ma`) and the 10 s-mean
    alpha-SWIFT beta power with DBS off and with cDBS."""
    cfg = _cfg(config)
    n, secs = int(config.get("lanes", 16)), float(config.get("psd_s", 122.0))
    cd_ma = float(config.get("cdbs_ma", 2.37))
    fs = 1.0 / cfg.dt
    out, feats = {}, {}
    for label, P, amp in (("healthy", healthy(), 0.0), ("dd", cfg.plant_params(), 0.0),
                          ("dd_cdbs", cfg.plant_params(), cd_ma)):
        m = BGTCS(P, n=n, dt=cfg.dt, noise_sd=cfg.noise_sd, rng=np.random.default_rng([seed, len(label)]),
                  method=cfg.method)
        cd = ContinuousStimulator(n, 130.0, fs, cfg.mv_per_ma)
        steps = int(round(secs * fs))
        x = np.empty((steps, n))
        for k in range(steps):
            m.step(cd.step(amp) if amp > 0 else None)
            x[k] = m.lfp()
        f, S = _psd(x[int(2 * fs):], fs)
        keep = f <= 60
        out[f"psd_{label}"] = {"x": f[keep].tolist(), "y": (10 * np.log10(S[keep])).tolist(), "kind": "curve"}
        fp, sp, hw = _peak(f, S)
        feats[f"peak_hz_{label}"] = fp
        feats[f"peak_db_{label}"] = 10 * np.log10(sp)
        feats[f"half_width_hz_{label}"] = hw
        b29 = (f >= 27) & (f <= 31)
        feats[f"p29_db_{label}"] = float(10 * np.log10(S[b29].mean()))
    b = baselines(cfg, n=int(config.get("baseline_lanes", 32)), seed=seed, cdbs_amplitudes=(cd_ma,))
    feats["beta_off_db"] = b["off"]["mean_db"]
    feats["beta_cdbs_db"] = b[f"cdbs_{cd_ma:g}ma"]["mean_db"]
    feats["beta_off_sd10_db"] = b["off"]["sd_db_10s"]
    out["features"] = {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}
    return out


# ---------------------------------------------------------------- grado-fig7
def grid_points(cfg: ADCConfig, g: int) -> tuple[list[np.ndarray], np.ndarray]:
    lo, hi = cfg.bounds_array().T
    axes = [np.linspace(-np.pi, np.pi, g, endpoint=False)] + [np.linspace(lo[j], hi[j], g) for j in (1, 2)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return axes, P


def run_sweep(config: dict, seed: int) -> dict:
    cfg = _cfg(config)
    g = int(config.get("grid", 64))
    path = _cache(config, "sweep", {"grid": g, "seed": seed, "sim_s": config.get("sim_s", 100.0)})
    axes, P = grid_points(cfg, g)
    if path.exists():
        z = np.load(path)
        if z["done"] == len(P):
            return {"axes": [a for a in (z["a0"], z["a1"], z["a2"])], "beta_db": z["beta"].reshape(g, g, g), "path": path}
        beta, done = z["beta"].copy(), int(z["done"])
    else:
        beta, done = np.full(len(P), np.nan), 0
    batch = int(config.get("batch", 4096))
    t0 = time.time()
    for b0 in range(done, len(P), batch):
        beta[b0:b0 + batch] = sweep(cfg, P[b0:b0 + batch], sim_s=float(config.get("sim_s", 100.0)),
                                    avg_s=float(config.get("avg_s", 50.0)), seed=seed + 1000 * (b0 // batch), batch=batch)
        np.savez(path, beta=beta, done=min(b0 + batch, len(P)), a0=axes[0], a1=axes[1], a2=axes[2])
        _log(f"sweep {min(b0 + batch, len(P))}/{len(P)} ({time.time() - t0:.0f} s)")
    return {"axes": axes, "beta_db": beta.reshape(g, g, g), "path": path}


def f_star(config: dict, seed: int, sw: dict) -> dict:
    """Re-run the lowest sweep points to estimate f(theta*) without the min-of-noise bias
    (grado2018 ledger gap.regret)."""
    cfg = _cfg(config)
    k, reps = int(config.get("fstar_candidates", 32)), int(config.get("fstar_repeats", 32))
    path = _cache(config, "fstar", {"grid": int(config.get("grid", 64)), "seed": seed, "k": k, "reps": reps})
    if path.exists():
        z = np.load(path)
        return {"theta": z["theta"], "f": float(z["f"]), "means": z["means"], "cands": z["cands"]}
    axes, beta = sw["axes"], sw["beta_db"]
    flat = np.argsort(beta.ravel())[:k]
    idx = np.array(np.unravel_index(flat, beta.shape)).T
    cands = np.array([[axes[0][i], axes[1][j], axes[2][l]] for i, j, l in idx])
    vals = sweep(cfg, np.repeat(cands, reps, axis=0), seed=seed + 77, batch=4096).reshape(k, reps)
    lin = 10 ** (vals / 10)
    means = 10 * np.log10(lin.mean(1))
    b = int(np.argmin(means))
    np.savez(path, theta=cands[b], f=means[b], means=means, cands=cands)
    _log(f"f* = {means[b]:.3f} dB at {cands[b]}")
    return {"theta": cands[b], "f": float(means[b]), "means": means, "cands": cands}


def _thermostat(thr: np.ndarray, beta: np.ndarray, f_star: float, off: float) -> dict:
    """claim.thermostat on the threshold slice at the optimal phase and amplitude: for thresholds
    between the floor (f* + 1 dB) and DBS off (- 1 dB), how far the achieved beta power sits from
    the threshold (max |beta - threshold|), and the slope of beta against threshold there."""
    band = (thr >= f_star + 1.0) & (thr <= off - 1.0) & np.isfinite(beta)
    n = int(band.sum())
    if n < 3:
        return {"thermostat_band_n": n, "thermostat_max_gap_db": float("nan"), "thermostat_slope": float("nan")}
    gap = np.abs(beta[band] - thr[band])
    return {"thermostat_band_n": n, "thermostat_max_gap_db": float(gap.max()),
            "thermostat_slope": float(np.polyfit(thr[band], beta[band], 1)[0])}


def fig7(config: dict, seed: int) -> dict:
    sw = run_sweep(config, seed)
    fs_ = f_star(config, seed, sw)
    axes, beta = sw["axes"], sw["beta_db"]
    i = int(np.argmin(np.abs(axes[0] - fs_["theta"][0])))
    j = int(np.argmin(np.abs(axes[1] - fs_["theta"][1])))
    l = int(np.argmin(np.abs(axes[2] - fs_["theta"][2])))
    cfg = _cfg(config)
    off = baselines(cfg, n=32, seed=seed, cdbs_amplitudes=(2.37,))
    thr_slice = beta[i, :, l]
    feats = {
        "phase_star": float(fs_["theta"][0]), "threshold_star_db": float(fs_["theta"][1]),
        "amplitude_star_ma": float(fs_["theta"][2]), "f_star_db": fs_["f"], "sweep_min_db": float(np.nanmin(beta)),
        "beta_off_db": off["off"]["mean_db"], "beta_cdbs_db": off["cdbs_2.37ma"]["mean_db"],
        "threshold_flat_fraction": float(np.mean(thr_slice <= np.nanmin(thr_slice) + 1.0)),
        "sweep_sd_db": float(np.nanstd(beta)),
        **_thermostat(axes[1], thr_slice, fs_["f"], off["off"]["mean_db"]),
    }
    return {
        "phase_slice": {"x": axes[0].tolist(), "y": beta[:, j, l].tolist(), "kind": "curve"},
        "threshold_slice": {"x": axes[1].tolist(), "y": thr_slice.tolist(), "kind": "curve"},
        "amplitude_slice": {"x": axes[2].tolist(), "y": beta[i, j, :].tolist(), "kind": "curve"},
        "features": {"x": list(feats), "y": list(feats.values()), "kind": "table"},
    }


# ---------------------------------------------------------------- grado-table1
def _factories(config: dict):
    from controllers.parkinsons.adc.optimizers import Direct, GPLCB, NelderMead
    return {
        "bo": lambda b, p, r: GPLCB(b, periodic=p, rng=r),
        "direct": lambda b, p, r: Direct(b, periodic=p, rng=r),
        "nm": lambda b, p, r: NelderMead(b, periodic=p, rng=r),
    }


def table1(config: dict, seed: int) -> dict:
    sw = run_sweep(config, seed)
    fs_ = f_star(config, seed, sw)
    cfg = _cfg(config)
    n_trials, n_evals = int(config.get("trials", 1000)), int(config.get("evals", 100))
    noise_db = float(config.get("noise_db", 0.0))
    out, feats = {}, {}
    for name, make in _factories(config).items():
        if name not in config.get("algorithms", ["bo", "direct", "nm"]):
            continue
        path = _cache(config, f"trials-{name}", {"seed": seed, "n": n_trials, "e": n_evals, "noise": noise_db})
        if path.exists():
            z = np.load(path)
            y = z["y"]
        else:
            t0 = time.time()
            res = run_trials(cfg, make, n_trials, n_evals, seed=seed, noise_db=noise_db,
                             progress=lambda t, T: _log(f"{name} eval {t}/{T} ({time.time() - t0:.0f} s)") if t % 10 == 0 else None)
            np.savez(path, **res)
            y = res["y"]
        fit = regret_fit(y, fs_["f"])
        feats[f"alpha_{name}"], feats[f"alpha_se_{name}"] = fit["alpha"], fit["alpha_se"]
        feats[f"tau_{name}"], feats[f"tau_se_{name}"] = fit["tau"], fit["tau_se"]
        feats[f"final_min_gap_{name}"] = float(np.mean(np.minimum.accumulate(y, axis=1)[:, -1] - fs_["f"]))
        out[f"regret_{name}"] = {"x": list(range(1, n_evals + 1)), "y": fit["mean_avg_regret"], "kind": "curve"}
    feats["f_star_db"] = fs_["f"]
    out["features"] = {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}
    return out
