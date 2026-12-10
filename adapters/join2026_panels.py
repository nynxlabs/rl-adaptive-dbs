"""pawtrace panel entries for Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 (`fn(config, seed) -> series`).

join-s1      Scenario 1: cortical input 27 -> 42 at 0.5 s, constant striatal input (Fig. 2)
join-s2      Scenario 2: cortical input 27 -> 80, a 50 Hz (gamma) striatal input (Fig. 3)
join-s3      Scenario 3: Scenario 2 plus N(0, 1) samples on both inputs every step, setpoint 5;
             a second closed-loop lane with Scenario 1-2's setpoint 0.1 (Fig. 4, §4 text)
join-ip-pi   §2: the iP on an ultra-local toy system (e -> 0) and the sampled iP = PI identity (Eq. 7)

Each scenario runs an open-loop lane (u1 = 0) and a closed-loop lane with the same inputs (and
the same noise in Scenario 3). Item ids refer to .pawtrace/papers/join2026/. Our measurement
rules (ledger gap.measure), all on the last second [tf - 1, tf] s unless named:
- beta amplitude = the mean of the biomarker ycc (the paper's own readout) over the window;
- beta frequency = arg-max of the x1 spectrum (mean removed, zero-padded) inside 5-45 Hz;
- gamma amplitude = the 50 Hz Fourier amplitude of x1 over the window (whole cycles);
- STN activity = mean of x1 over the window.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from adapters.beta_p2p import BetaP2P
from controllers.parkinsons.baselines.model_free_ip import IPConfig, ModelFreeIP, pi_gains
from plants.parkinsons.holgado2010 import Params, STNGPeRate

PLANT_KEYS = ("u2_sign", "delay_interp", "history")


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _params(config: dict) -> Params:
    return Params(**{k: config[k] for k in PLANT_KEYS if k in config})


def cortical(t_ms: np.ndarray, p_high: float, t_step_ms: float = 500.0) -> np.ndarray:
    """proto.scenarios: p = 27 for t in [0, 500] ms, then p_high."""
    return np.where(t_ms <= t_step_ms, 27.0, p_high)


def striatal(t_ms: np.ndarray, gamma: bool) -> np.ndarray:
    """proto.scenarios: u2 = 60/139.4 (+ 2 sin(2 pi 50 t), t in s, in Scenarios 2-3)."""
    u = np.full_like(t_ms, 60.0 / 139.4, dtype=float)
    return u + 2.0 * np.sin(2 * np.pi * 50.0 * t_ms / 1000.0) if gamma else u


def simulate(config: dict, seed: int, p_high: float, gamma: bool, noise: bool,
             y_refs: list[float]) -> dict:
    """Lane 0 open loop, lanes 1.. closed loop with setpoints y_refs. Returns full-rate arrays."""
    p = _params(config)
    lanes = 1 + len(y_refs)
    tf_ms = float(config.get("tf_s", 5.0)) * 1000.0
    steps = int(round(tf_ms / p.dt))
    t0 = 0.0
    plant = STNGPeRate(p, lanes=lanes, p0=27.0, u2_0=float(striatal(np.array([t0]), gamma)[0]))
    bio = BetaP2P(p.dt, lanes=lanes, taps=int(config.get("fir_taps", 2001)),
                  window=config.get("fir_window", "hamming"), gain_comp=config.get("gain_comp", "band_peak"),
                  window_s=float(config.get("p2p_window_s", 1.0 / 13.0)))
    ip = IPConfig(
        alpha=float(config.get("alpha", 50.0)), K=float(config.get("K", 5.0)),
        y_ref=np.array(list(y_refs)), tau_s=float(config.get("f_tau_s", 0.8)),
        estimator=config.get("estimator", "lowpass"), time_unit=config.get("time_unit", "s"),
        t_on_s=float(config.get("t_on_s", 0.2)),
        u_min=config.get("u_min"), u_max=config.get("u_max"),
    )
    # one controller per closed-loop lane; lane 0 (open loop) has none, so no state builds up there
    ctl = ModelFreeIP(ip, dt_s=p.dt / 1000.0, lanes=lanes - 1)
    rng = np.random.default_rng(seed)
    x1 = np.empty((steps, lanes))
    x2 = np.empty((steps, lanes))
    ycc = np.empty((steps, lanes))
    yf = np.empty((steps, lanes))
    u = np.empty((steps, lanes))
    F = np.empty((steps, lanes))
    for k in range(steps):
        t = k * p.dt
        tt = np.array([t, t + 0.5 * p.dt, t + p.dt])
        pin = cortical(tt, p_high)
        u2 = striatal(tt, gamma)
        if noise:
            # proto.noise: one N(0, 1) sample per input per time step, held over the step, the
            # same draw for every lane (ledger gap.noise)
            n1, n2 = rng.standard_normal(2)
            pin = pin + n1
            u2 = u2 + n2
        f, y = bio.push(plant.x1)
        uk = np.concatenate(([0.0], ctl.step(y[1:], t / 1000.0)))
        x1[k], x2[k], ycc[k], yf[k], u[k] = plant.x1, plant.x2, y, f, uk
        F[k, 0], F[k, 1:] = 0.0, ctl.F_est
        plant.step(uk, pin[:, None], u2[:, None])
    return {"t_ms": np.arange(steps) * p.dt, "x1": x1, "x2": x2, "ycc": ycc, "yf": yf, "u": u, "F": F,
            "dt": p.dt, "comp": bio.comp}


def _win(r: dict, a_s: float, b_s: float) -> slice:
    return slice(int(round(a_s * 1000 / r["dt"])), int(round(b_s * 1000 / r["dt"])))


def beta_freq(x: np.ndarray, dt_ms: float, band=(5.0, 45.0), nfft: int = 1 << 16) -> float:
    s = x - x.mean()
    F = np.abs(np.fft.rfft(s, n=max(nfft, len(s))))
    f = np.fft.rfftfreq(max(nfft, len(s)), dt_ms / 1000.0)
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(F[m])])


def tone_amp(x: np.ndarray, dt_ms: float, f_hz: float) -> float:
    t = np.arange(len(x)) * dt_ms / 1000.0
    s = x - x.mean()
    return float(2.0 * abs(np.mean(s * np.exp(-2j * np.pi * f_hz * t))))


def _curves(r: dict, lane_names: list[str], every_ms: float = 5.0) -> dict:
    step = max(1, int(round(every_ms / r["dt"])))
    t = r["t_ms"][::step] / 1000.0
    out = {}
    for i, name in enumerate(lane_names):
        out[f"x1_{name}"] = _curve(t, r["x1"][::step, i])
        out[f"ycc_{name}"] = _curve(t, r["ycc"][::step, i])
        if name != "open":
            out[f"u_{name}"] = _curve(t, r["u"][::step, i])
    out["x2_open"] = _curve(t, r["x2"][::step, 0])
    out["x2_closed"] = _curve(t, r["x2"][::step, 1])
    out["yf_open"] = _curve(t, r["yf"][::step, 0])
    return out


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _features(r: dict, config: dict, y_ref: float, lane: int = 1, prefix: str = "") -> dict:
    tf = float(config.get("tf_s", 5.0))
    late = _win(r, tf - 1.0, tf)
    prev = _win(r, max(0.0, tf - 2.0), tf - 1.0)   # the second before the last (shorter on runs < 2 s)
    dt = r["dt"]
    o = {}
    ycc_open = r["ycc"][late, 0].mean()
    ycc_cl = r["ycc"][late, lane].mean()
    o[prefix + "ycc_open"] = ycc_open
    o[prefix + "ycc_closed"] = ycc_cl
    o[prefix + "beta_ratio"] = ycc_cl / ycc_open if ycc_open > 0 else np.inf
    o[prefix + "track_err"] = abs(ycc_cl - y_ref)
    o[prefix + "track_err_rel"] = abs(ycc_cl - y_ref) / ycc_open if ycc_open > 0 else np.inf
    o[prefix + "x1_open_mean"] = r["x1"][late, 0].mean()
    o[prefix + "x1_closed_mean"] = r["x1"][late, lane].mean()
    o[prefix + "activity_ratio"] = o[prefix + "x1_closed_mean"] / max(o[prefix + "x1_open_mean"], 1e-12)
    g_open = tone_amp(r["x1"][late, 0], dt, 50.0)
    g_cl = tone_amp(r["x1"][late, lane], dt, 50.0)
    o[prefix + "gamma_open"] = g_open
    o[prefix + "gamma_closed"] = g_cl
    o[prefix + "gamma_ratio"] = g_cl / g_open if g_open > 0 else np.inf
    o[prefix + "u_mean_late"] = r["u"][late, lane].mean()
    o[prefix + "u_abs_mean_late"] = np.abs(r["u"][late, lane]).mean()
    o[prefix + "u_absmax_late"] = np.abs(r["u"][late, lane]).max()
    o[prefix + "u_absmax_prev"] = np.abs(r["u"][prev, lane]).max()
    o[prefix + "u_growth"] = o[prefix + "u_absmax_late"] / max(o[prefix + "u_absmax_prev"], 1e-12)
    o[prefix + "all_finite"] = float(all(np.isfinite(r[k][:, lane]).all() for k in ("x1", "x2", "ycc", "u", "F")))
    o[prefix + "F_std_late"] = r["F"][late, lane].std()
    return o


def _open_beta(r: dict, config: dict) -> dict:
    tf = float(config.get("tf_s", 5.0))
    dt = r["dt"]
    x = r["x1"][_win(r, 1.0, tf), 0]
    y_early = r["ycc"][_win(r, 1.0, 2.0), 0].mean()
    y_late = r["ycc"][_win(r, tf - 1.0, tf), 0].mean()
    return {"beta_freq_open": beta_freq(x, dt), "ycc_open_1_2s": y_early,
            "sustained_ratio": y_late / y_early if y_early > 0 else 0.0}


def _scenario(config: dict, seed: int, name: str, p_high: float, gamma: bool, noise: bool,
              y_ref: float, extra_refs: list[float] = ()) -> dict:
    _log(f"{name}: config stage={config.get('stage')} seed={seed}")
    refs = [y_ref] + list(extra_refs)
    r = simulate(config, seed, p_high, gamma, noise, refs)
    feats = {"gain_comp_factor": r["comp"]}
    feats.update(_open_beta(r, config))
    feats.update(_features(r, config, y_ref, lane=1))
    for j, ref in enumerate(extra_refs):
        feats.update(_features(r, config, ref, lane=2 + j, prefix=f"ref{ref:g}_"))
    if name == "s1":
        pre = _win(r, 0.4, 0.5)
        feats["ycc_open_pre_step"] = r["ycc"][pre, 0].mean()
        feats["pre_over_late"] = feats["ycc_open_pre_step"] / max(feats["ycc_open"], 1e-12)
        tr = _win(r, 0.0, 0.5)
        x_ol = r["x1"][tr, 0]
        feats["transient_change"] = np.abs(r["x1"][tr, 1] - x_ol).max() / max(np.ptp(x_ol), 1e-12)
    # for the held figure-value panels (join-fig2/3/4-values): the closed-loop input between the
    # control onset and the cortical step, and the open-loop readout's early transient peak
    feats["u_mean_02_05"] = r["u"][_win(r, 0.2, 0.5), 1].mean()
    feats["ycc_open_max_0_03"] = r["ycc"][_win(r, 0.0, 0.3), 0].max()
    names = ["open", "closed"] + [f"ref{ref:g}" for ref in extra_refs]
    out = _curves(r, names)
    out["features"] = _table(feats)
    _log(f"{name}: " + ", ".join(f"{k}={v:.4g}" for k, v in feats.items()))
    return out


def s1(config: dict, seed: int) -> dict:
    return _scenario(config, seed, "s1", 42.0, gamma=False, noise=False, y_ref=float(config.get("y_ref", 0.1)))


def s2(config: dict, seed: int) -> dict:
    return _scenario(config, seed, "s2", 80.0, gamma=True, noise=False, y_ref=float(config.get("y_ref", 0.1)))


def s3(config: dict, seed: int) -> dict:
    return _scenario(config, seed, "s3", 80.0, gamma=True, noise=True, y_ref=float(config.get("y_ref", 5.0)),
                     extra_refs=[float(config.get("low_ref", 0.1))])


def ip_pi(config: dict, seed: int) -> dict:
    """§2.2: with F estimated, the iP drives e -> 0 on y' = F + alpha u with an unknown, slowly
    varying F; §2.3 / Eq. 7: the sampled iP (difference estimator) equals the sampled PI."""
    rng = np.random.default_rng(seed)
    alpha, K = float(config.get("alpha", 50.0)), float(config.get("K", 5.0))
    dt = 1e-4
    T = int(round(float(config.get("toy_tf_s", 5.0)) / dt))
    cfg = IPConfig(alpha=alpha, K=K, y_ref=1.0, tau_s=float(config.get("f_tau_s", 0.8)),
                   estimator=config.get("estimator", "lowpass"), time_unit=config.get("time_unit", "s"), t_on_s=0.0)
    ctl = ModelFreeIP(cfg, dt_s=dt, lanes=1)
    # toy plant (ours): y' = F(t) + alpha_true u, F unknown to the controller, alpha_true != alpha
    alpha_true = float(config.get("toy_alpha_true", 30.0))
    y = 0.0
    e = np.empty(T)
    for k in range(T):
        t = k * dt
        Ft = 2.0 + 1.0 * np.sin(2 * np.pi * 0.2 * t)
        u = ctl.step(y, t)[0]
        y = y + dt * (Ft + alpha_true * u)
        e[k] = 1.0 - y
    late = slice(T - int(1.0 / dt), T)
    # Eq. 7: the iP with the one-sample difference estimator against the sampled PI, same error signal
    h = 1e-3
    n = 2000
    ysig = np.cumsum(rng.standard_normal(n)) * 0.1
    ystar = 0.5
    cd = ModelFreeIP(IPConfig(alpha=alpha, K=K, y_ref=ystar, estimator="difference", t_on_s=-1.0), dt_s=h)
    u_ip = np.array([cd.step(v, k * h)[0] for k, v in enumerate(ysig)])
    kp, ki = pi_gains(alpha, K, h)   # Eq. 7 as printed: kp = -1/(alpha h), ki = +K/(alpha h)
    e3 = ysig - ystar                 # Eq. 3's convention, e = y - y*

    def sampled_pi(kp_: float, ki_: float) -> np.ndarray:
        # Eq. 5: u(t) = u(t - h) + kp (e(t) - e(t - h)) + h ki e(t), started from the iP's u(0)
        out = np.zeros(n)
        out[0] = u_ip[0]
        for k in range(1, n):
            out[k] = out[k - 1] + kp_ * (e3[k] - e3[k - 1]) + h * ki_ * e3[k]
        return out

    # Eq. 3 with the difference estimator gives kp and ki the same sign (ledger gap.eq7_sign):
    u_pi_same = sampled_pi(kp, -ki)
    u_pi_printed = sampled_pi(kp, ki)
    feats = {
        "toy_err_late": float(np.abs(e[late]).max()),
        "toy_err_start": float(abs(e[0])),
        "eq7_max_diff": float(np.abs(u_ip[1:] - u_pi_same[1:]).max()),
        "eq7_printed_sign_diff": float(np.abs(u_ip[1:] - u_pi_printed[1:]).max()),
        "eq7_u_scale": float(np.abs(u_ip).max()),
    }
    feats["toy_err_ratio"] = feats["toy_err_late"] / max(feats["toy_err_start"], 1e-12)
    feats["eq7_rel_diff"] = feats["eq7_max_diff"] / max(feats["eq7_u_scale"], 1e-12)
    feats["eq7_printed_rel_diff"] = feats["eq7_printed_sign_diff"] / max(feats["eq7_u_scale"], 1e-12)
    _log("ip_pi: " + ", ".join(f"{k}={v:.4g}" for k, v in feats.items()))
    step = 50
    tt = np.arange(T)[::step] * dt
    return {"toy_error": _curve(tt, e[::step]), "features": _table(feats)}
