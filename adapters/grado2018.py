"""Glue between the adaptive dual controller (controllers/parkinsons/adc) and the van Albada &
Robinson BGTCS plant (plants/parkinsons/vanalbada2009), plus the batched runners for the
Grado, Johnson & Netoff 2018 protocols: parameter sweep (Results § Parameter sweep), optimizer
trials (§ Empirical analyses) and the regret fit (§ Regret).

Everything is batched over "lanes": each lane is an independent copy of the plant with its own
stimulator parameters (a sweep point, or one optimizer trial). Paper facts cite grado2018 spec
items; our choices cite grado2018 ledger entries.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from controllers.parkinsons.adc.inner import ContinuousStimulator, PhasePowerStimulator, power_db
from plants.parkinsons.vanalbada2009 import BGTCS, full_parkinsonian, healthy

PARAMS = ("phase", "threshold_db", "amplitude_ma")   # inner.params order


@dataclass
class ADCConfig:
    state: str = "full_pd"            # plant.dd_state -> ledger gap.dd_state
    dt: float = 1e-3                  # plant.dt
    method: str = "exact"             # ledger b:gap.integrator (vanalbada2009b)
    noise_sd: float = 2.0             # vanalbada2009b proto.noise_spectra; ledger gap.noise
    freq_hz: float = 18.0             # inner.swift_params: "the model's beta peak" (measured: ledger gap.dd_state)
    tau_slow_s: float = 0.240         # inner.swift_params
    tau_fast_ratio: float = 0.2       # inner.swift_params
    dc_tau_s: float = 1.0             # ledger gap.swift_norm
    mv_per_ma: float = 1.0            # ledger gap.mv_per_ma
    settle_s: float = 10.0            # outer.objective
    measure_s: float = 10.0           # outer.objective
    bounds: dict = field(default_factory=lambda: {   # ledger gap.bounds
        "phase": (-np.pi, np.pi), "threshold_db": (-60.0, -20.0), "amplitude_ma": (0.0, 5.0)})

    def plant_params(self):
        if self.state == "full_pd":
            return full_parkinsonian()
        if self.state == "healthy":
            return healthy()
        raise ValueError(self.state)

    def bounds_array(self, dims=PARAMS) -> np.ndarray:
        return np.array([self.bounds[d] for d in dims], float)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bounds"] = {k: list(v) for k, v in self.bounds.items()}
        return d


def make(cfg: ADCConfig, n: int, rng: np.random.Generator):
    plant = BGTCS(cfg.plant_params(), n=n, dt=cfg.dt, noise_sd=cfg.noise_sd, rng=rng, method=cfg.method)
    stim = PhasePowerStimulator(n, cfg.freq_hz, 1.0 / cfg.dt, cfg.mv_per_ma, tau_slow_s=cfg.tau_slow_s,
                                tau_fast_ratio=cfg.tau_fast_ratio, dc_tau_s=cfg.dc_tau_s)
    return plant, stim


def run_block(plant, stim, theta: np.ndarray, settle_steps: int, measure_steps: int) -> np.ndarray:
    """Hold parameters theta (n, 3) for settle + measure steps; return each lane's mean beta power
    over the measure window in dB (outer.objective; mean of linear power, then dB: ledger
    gap.objective)."""
    phase, thr, amp = theta[:, 0], theta[:, 1], theta[:, 2]
    acc = np.zeros(plant.n)
    for k in range(settle_steps + measure_steps):
        dv, p = stim.step(plant.lfp(), phase, thr, amp)
        plant.step(dv)
        if k >= settle_steps:
            acc += p
    return power_db(acc / measure_steps)


def warm_up(plant, stim, steps: int) -> None:
    """Run without stimulation so the SWIFT and the plant noise reach steady state."""
    off = np.full(plant.n, np.inf)
    for _ in range(steps):
        dv, _ = stim.step(plant.lfp(), 0.0, off, 0.0)
        plant.step(dv)


def sweep(cfg: ADCConfig, points: np.ndarray, sim_s: float = 100.0, avg_s: float = 50.0,
          seed: int = 0, batch: int = 4096, warmup_s: float = 2.0, progress: Callable | None = None) -> np.ndarray:
    """Beta power (dB) at each parameter point (m, 3): average over the last avg_s of a sim_s run
    (proto.sweep: 64^3 grid, last 50 s of 100 s)."""
    out = np.empty(len(points))
    steps, avg = int(round(sim_s / cfg.dt)), int(round(avg_s / cfg.dt))
    for b0 in range(0, len(points), batch):
        pts = points[b0:b0 + batch]
        rng = np.random.default_rng([seed, b0])
        plant, stim = make(cfg, len(pts), rng)
        warm_up(plant, stim, int(round(warmup_s / cfg.dt)))
        out[b0:b0 + len(pts)] = run_block(plant, stim, pts, steps - avg, avg)
        if progress:
            progress(b0 + len(pts), len(points))
    return out


def baselines(cfg: ADCConfig, n: int = 64, seed: int = 0, cdbs_amplitudes=(1.0, 2.37, 5.0),
              sim_s: float = 100.0, avg_s: float = 50.0) -> dict:
    """Beta power (dB) with DBS off and with 130 Hz cDBS (claim.beta_peak), mean and SD over n
    lanes; the SD is the repeated-measures noise of a 10 s measurement too (proto.noise_test)."""
    res = {}
    steps, avg = int(round(sim_s / cfg.dt)), int(round(avg_s / cfg.dt))
    for label, amp in [("off", 0.0)] + [(f"cdbs_{a:g}ma", a) for a in cdbs_amplitudes]:
        rng = np.random.default_rng([seed, int(amp * 1000)])
        plant, stim = make(cfg, n, rng)
        warm_up(plant, stim, 2000)
        cd = ContinuousStimulator(n, 130.0, 1.0 / cfg.dt, cfg.mv_per_ma)
        acc, acc10 = np.zeros(n), []
        win = np.zeros(n)
        for k in range(steps):
            _, p = stim.step(plant.lfp(), 0.0, np.full(n, np.inf), 0.0)   # SWIFT only, never fires
            plant.step(cd.step(amp) if amp > 0 else None)
            if k >= steps - avg:
                acc += p
                win += p
                if (k - (steps - avg) + 1) % int(round(cfg.measure_s / cfg.dt)) == 0:
                    acc10.append(power_db(win / round(cfg.measure_s / cfg.dt)))
                    win[:] = 0
        db = power_db(acc / avg)
        a10 = np.array(acc10)
        res[label] = {"mean_db": float(db.mean()), "sd_db_50s": float(db.std(ddof=1)),
                      "sd_db_10s": float(a10.std(ddof=1)) if a10.size > 1 else float("nan")}
    return res


def run_trials(cfg: ADCConfig, make_optimizer: Callable[[np.ndarray, list, np.random.Generator], object],
               n_trials: int, n_evals: int, dims=PARAMS, fixed: dict | None = None, seed: int = 0,
               noise_db: float = 0.0, progress: Callable | None = None) -> dict:
    """Run n_trials independent optimizer trials in parallel lanes for n_evals evaluations each
    (proto.runs). Each evaluation holds the asked parameters for settle_s + measure_s
    (outer.objective). Dimensions not in `dims` are held at `fixed` (proto.runs: at their
    global-minimum values). `noise_db` adds Gaussian noise to what the optimizer is told
    (proto.noise_test). Returns asked points (trials, evals, 3) and observed values."""
    rng = np.random.default_rng([seed, 1])
    plant, stim = make(cfg, n_trials, np.random.default_rng([seed, 2]))
    warm_up(plant, stim, 2000)
    bounds = cfg.bounds_array(dims)
    periodic = [d == "phase" for d in dims]
    opts = [make_optimizer(bounds, periodic, np.random.default_rng([seed, 3, k])) for k in range(n_trials)]
    full = np.zeros((n_trials, 3))
    for j, d in enumerate(PARAMS):
        if d not in dims:
            full[:, j] = (fixed or {})[d]
    idx = [PARAMS.index(d) for d in dims]
    X = np.empty((n_trials, n_evals, 3))
    Y = np.empty((n_trials, n_evals))
    told = np.empty((n_trials, n_evals))
    settle, meas = int(round(cfg.settle_s / cfg.dt)), int(round(cfg.measure_s / cfg.dt))
    for t in range(n_evals):
        for k, o in enumerate(opts):
            full[k, idx] = o.ask()
        y = run_block(plant, stim, full, settle, meas)
        y_told = y + (noise_db * rng.standard_normal(n_trials) if noise_db else 0.0)
        for k, o in enumerate(opts):
            o.tell(full[k, idx].copy(), float(y_told[k]))
        X[:, t], Y[:, t], told[:, t] = full, y, y_told
        if progress:
            progress(t + 1, n_evals)
    return {"x": X, "y": Y, "y_told": told}


def regret_fit(y: np.ndarray, f_star: float) -> dict:
    """Mean over trials of the average regret R_T/T, r_t = f(theta_t) - f(theta*) (proto.regret),
    and the fit R_T/T = alpha + T0 exp(-T/tau) with standard errors from the fit covariance
    (ledger gap.regret)."""
    from scipy.optimize import curve_fit

    r = y - f_star
    T = np.arange(1, y.shape[1] + 1)
    avg = np.cumsum(r, axis=1) / T
    mean = avg.mean(0)
    f = lambda T, a, T0, tau: a + T0 * np.exp(-T / tau)
    p0 = (mean[-1], max(mean[0] - mean[-1], 1e-3), y.shape[1] / 4)
    popt, pcov = curve_fit(f, T, mean, p0=p0, maxfev=20000)
    se = np.sqrt(np.diag(pcov))
    return {"alpha": float(popt[0]), "alpha_se": float(se[0]), "T0": float(popt[1]),
            "tau": float(popt[2]), "tau_se": float(se[2]), "mean_avg_regret": mean.tolist()}
