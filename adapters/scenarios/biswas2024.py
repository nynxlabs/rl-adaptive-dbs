"""The controller comparison of Biswas & An 2024 (arXiv 2407.17756, §IV): DBS off, open-loop
DBS at 2.5 mA, the on-off LIF and the dual LIF controllers, each one 30 s run on a plant that
records a beta ARV and accepts an amplitude, scored by the paper's Eq. (3)-(6).

- **Runs** go through the Fleming 2020 self-tuning runner (`run_scenario`: stepping, per-step
  logs, saving and reuse), with one scenario: target 0.104 uV, cortical drive "high" (the plant's
  default beta level), impedance 0.5 kOhm, 30 s.
- **Measures** (`measures`), each in the readings the paper leaves open (ledger biswas2024):
  - MSE, Eq. (3)-(4): e = (b - b_target) / b_target, mean e^2 over the run, as % of the DBS-off
    run; `signed` (as printed) and `rectified` (half-wave, as Fleming 2020 scores its error).
  - Power, Eq. (5): Z_E mean(I^2), Z_E = 0.5 kOhm, in uW (`envelope`: I = the amplitude;
    `pulse`: times the 130 Hz x 60 us duty cycle) and as % of the open-loop run.
  - Suppression efficiency, Eq. (6): 100 x (1 - mean((b_off - b_c) / b_off)) / P as printed
    (the numerator is the remaining beta), or 100 x mean((b_off - b_c) / b_off) / P (the text's
    "percentage of beta suppression"), each over P in uW (pulse, envelope), in % of open loop,
    or as a fraction of open loop. b_off and b_c are paired by control step (same seed and plant).
- **`run_comparison`** runs or loads each controller of a config and returns the panel series of
  `.pawtrace/papers/biswas2024/panels/{onoff-lif,dual-lif}.yaml`.

Written from the paper's text and tables only; the authors released no code. licenses.yaml:
`controller.biswas2024`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam
from adapters.scenarios.fleming2020_selftuning import (
    REPO_ROOT,
    PlantFactory,
    Scenario,
    ScenarioResult,
    run_scenario,
)
from adapters.scenarios.fleming2020_selftuning import score as _score
from controllers.parkinsons.neuromorphic.lif import LifController

# The paper (spec meas.*, ctrl.*)
DURATION_S = 30.0
TARGET_UV = 0.104
OPEN_LOOP_MA = 2.5
Z_E_KOHM = 0.5
LABELS = ("off", "open_loop", "onoff_lif", "dual_lif")
MSE_VARIANTS = ("signed", "rectified")
POWER_READINGS = ("pulse", "envelope")
SE_NUMERATORS = ("printed", "suppression")
SE_DENOMINATORS = ("uW_pulse", "uW_envelope", "pct_of_open_loop", "fraction_of_open_loop")


def scenario(duration_s: float = DURATION_S, drive: str = "high") -> Scenario:
    """The paper's run: one target, one beta level, nominal impedance (ledger gap.beta_drive)."""
    return Scenario(id=f"biswas{duration_s:g}s-{drive}", title=f"Biswas & An 2024: {duration_s:g} s, drive {drive}",
                    target_uV=((0.0, TARGET_UV),), drive=((0.0, drive),),
                    impedance_kohm=((0.0, Z_E_KOHM),), duration_s=float(duration_s))


class ConstantAmplitude:
    """Open-loop DBS (or DBS off at 0 mA): the same amplitude every call. Reads the ARV only so the
    runner can log it."""

    def __init__(self, amplitude_mA: float, *, label: str, signal: str = "beta_arv", units: str = "uV",
                 to_uV: float = 1.0, control_period_s: float = 0.02, target_uV: float = TARGET_UV):
        if amplitude_mA < 0:
            raise ValueError("amplitude_mA must be >= 0")
        self.amplitude_mA, self.label, self.signal = float(amplitude_mA), label, signal
        self.to_uV, self.target_uV, self.dt = float(to_uV), float(target_uV), float(control_period_s)
        self.needs = ControllerNeeds(signals=(SignalNeed(signal, units, None),),
                                     stim_params=frozenset({StimParam.AMPLITUDE}),
                                     stim_ranges={StimParam.AMPLITUDE: (self.amplitude_mA,) * 2},
                                     amplitude_units="mA", control_period_s=self.dt)

    def describe(self) -> dict:
        return {"class": type(self).__name__, "label": self.label, "amplitude_mA": self.amplitude_mA,
                "signal": self.signal, "to_uV": self.to_uV, "control_period_s": self.dt}

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation: Observation) -> StimCommand:
        return StimCommand(amplitude=self.amplitude_mA)

    def save_checkpoint(self, path) -> dict:     # stateless: only the settings, to refuse a mismatch
        return {"settings": self.describe()}

    def load_checkpoint(self, path, state: dict) -> None:
        if state.get("settings") != self.describe():
            raise ValueError(f"checkpoint of a controller with other settings: {state.get('settings')}")


DEFAULTS: dict[str, Any] = {
    "controllers": list(LABELS),
    "duration_s": DURATION_S,          # meas.tsim
    "drive": "high",                   # gap.beta_drive
    "open_loop_mA": OPEN_LOOP_MA,      # meas.power_normalization
    "target_uV": TARGET_UV,            # ctrl.params_onoff
    "upper_uV": 0.104, "lower_uV": 0.05207,   # ctrl.params_dual
    "tau_m_s": 5.0, "r_ohm": 0.5, "i_mA": 5.0,  # ctrl.params_*; gap.lif_tau_unit
    "law": "rate",                     # gap.lif_law
    "decrease": "ramp",                # gap.lif_decrease
    "amp_start_mA": 0.0,               # gap.lif_initial
    "amplitude_range_mA": [0.0, 3.0],  # ctrl.bounds
    "control_period_s": 0.02,          # gap.control_period
    "signal": "beta_arv", "signal_units": "mV", "to_uV": None, "signal_map": {},
    "mse_variant": "rectified",        # gap.mse_error
    "power_reading": "pulse",          # gap.power_reading
    "se_numerator": "printed",         # gap.se_reading
    "se_denominator": "uW_pulse",      # gap.se_reading
    "variants": {},                    # extra controllers: label -> overrides of the LIF settings
    "run_dir": "runs/biswas2024", "run_missing": False,
    # checkpoints (pawtrace.checkpoint): where a stopped run resumes from. Under `pawtrace run`
    # they go to its store; otherwise to <run_dir>/checkpoints. Every 30 min of wall time by default.
    "checkpoints": True, "checkpoint_every_s": 1800.0, "checkpoint_every_steps": None, "checkpoint_keep": 3,
}

_LIF_KEYS = ("tau_m_s", "r_ohm", "i_mA", "law", "decrease", "amp_start_mA", "amplitude_range_mA")


def make_controller(label: str, config: Mapping[str, Any]):
    """A controller by label: off, open_loop, onoff_lif, dual_lif, or a `variants` entry
    ({"base": "onoff_lif" | "dual_lif", <LIF settings>})."""
    cfg = {**DEFAULTS, **config}
    if cfg["to_uV"] is None:
        raise ValueError("set to_uV: the plant's beta ARV units -> uV (ledger gap.uV_scale)")
    common = dict(signal=cfg["signal"], units=cfg["signal_units"], to_uV=float(cfg["to_uV"]),
                  control_period_s=float(cfg["control_period_s"]))
    if label == "off":
        return ConstantAmplitude(0.0, label="off", target_uV=cfg["target_uV"], **common)
    if label == "open_loop":
        return ConstantAmplitude(float(cfg["open_loop_mA"]), label="open_loop", target_uV=cfg["target_uV"], **common)
    over: dict[str, Any] = {}
    base = label
    if label in (cfg.get("variants") or {}):
        over = dict(cfg["variants"][label])
        base = over.pop("base", None)
        unknown = set(over) - set(_LIF_KEYS)
        if unknown:
            raise ValueError(f"variant {label}: unknown settings {sorted(unknown)}")
    lif = {k: over.get(k, cfg[k]) for k in _LIF_KEYS}
    lif["amplitude_range_mA"] = tuple(lif["amplitude_range_mA"])
    if base == "onoff_lif":
        return LifController.on_off(float(cfg["target_uV"]), label=label, **lif, **common)
    if base == "dual_lif":
        return LifController.dual(float(cfg["upper_uV"]), float(cfg["lower_uV"]), label=label, **lif, **common)
    raise ValueError(f"unknown controller {label!r} (off, open_loop, onoff_lif, dual_lif or a variants entry)")


# ---------------------------------------------------------------- measures


def _beta_uV(r: ScenarioResult) -> np.ndarray:
    return r.column("beta_end_uV")


def suppression_efficiency(beta_c: np.ndarray, beta_off: np.ndarray, power: float, *,
                           numerator: str = "printed") -> float:
    """Eq. (6) with paired per-step ARVs. `printed`: 100 (1 - mean((b_off - b_c)/b_off)) / P;
    `suppression`: 100 mean((b_off - b_c)/b_off) / P. Steps where either ARV is missing, or
    b_off is 0, are left out."""
    n = min(beta_c.size, beta_off.size)
    bc, bo = beta_c[:n], beta_off[:n]
    ok = np.isfinite(bc) & np.isfinite(bo) & (bo != 0)
    if not ok.any() or not math.isfinite(power) or power <= 0:
        return math.nan
    s = float(np.mean((bo[ok] - bc[ok]) / bo[ok]))
    if numerator == "printed":
        return 100.0 * (1.0 - s) / power
    if numerator == "suppression":
        return 100.0 * s / power
    raise ValueError("numerator is 'printed' or 'suppression'")


def measures(results: Mapping[str, ScenarioResult | None]) -> dict:
    """Every measure for every controller: {label: {...}}; NaN where a run or its reference
    (off, open_loop) is missing."""
    off, ol = results.get("off"), results.get("open_loop")
    raw = {lab: (_score(r) if r is not None else None) for lab, r in results.items()}
    off_mse = raw["off"]["mse"] if off is not None else None
    ol_pw = raw["open_loop"]["power_uW"] if ol is not None else None
    out: dict[str, dict] = {}
    for lab, r in results.items():
        m: dict[str, Any] = {"complete": bool(r is not None and r.complete)}
        sc = raw[lab]
        for v, key in (("signed", "relative_signed"), ("rectified", "relative_rectified")):
            m[f"mse_{v}"] = sc["mse"][key] if sc else math.nan
            m[f"mse_pct_{v}"] = (100.0 * sc["mse"][key] / off_mse[key]
                                 if sc and off_mse and off_mse.get(key) else math.nan)
        for p in POWER_READINGS:
            pw = sc["power_uW"][p] if sc else math.nan
            m[f"power_uW_{p}"] = pw
            m[f"power_pct_{p}"] = 100.0 * pw / ol_pw[p] if sc and ol_pw and ol_pw.get(p) else math.nan
        amp = r.column("delivered_mA") if r is not None else np.array([])
        m["amp_min_mA"] = float(amp.min()) if amp.size else math.nan
        m["amp_max_mA"] = float(amp.max()) if amp.size else math.nan
        m["amp_mean_mA"] = float(amp.mean()) if amp.size else math.nan
        m["amp_decreases"] = int(np.sum(np.diff(amp) < -1e-12)) if amp.size else -1
        m["amp_increases"] = int(np.sum(np.diff(amp) > 1e-12)) if amp.size else -1
        b = _beta_uV(r) if r is not None else np.array([])
        m["beta_mean_uV"] = float(np.nanmean(b)) if b.size else math.nan
        dens = {"uW_pulse": m["power_uW_pulse"], "uW_envelope": m["power_uW_envelope"],
                "pct_of_open_loop": m["power_pct_pulse"],
                "fraction_of_open_loop": m["power_pct_pulse"] / 100.0}
        for num in SE_NUMERATORS:
            for den, p in dens.items():
                m[f"se_{num}_{den}"] = (suppression_efficiency(b, _beta_uV(off), p, numerator=num)
                                        if off is not None and r is not None and lab != "off" else math.nan)
        out[lab] = m
    return out


def amplitude_at(r: ScenarioResult | None, t_s: float) -> float:
    """The delivered amplitude in force at time t_s (s from DBS onset)."""
    if r is None:
        return math.nan
    t0, amp = r.column("t_s"), r.column("delivered_mA")
    period = float(np.median(np.diff(t0))) if t0.size > 1 else 0.0
    if t0.size == 0 or t_s > t0[-1] + period + 1e-9:
        return math.nan  # past the run's end (an unfinished run): nothing was delivered
    i = int(np.searchsorted(t0, t_s + 1e-9, side="right")) - 1
    return float(amp[i]) if 0 <= i < amp.size else math.nan


# ---------------------------------------------------------------- panel


def _resolve(run_dir: str) -> str:
    return run_dir if run_dir.startswith("/") else str(REPO_ROOT / run_dir)


def checkpoint_store(config: Mapping[str, Any], plant_factory: PlantFactory | None, *, fresh: bool = False):
    """The checkpoint store a config's runs save into (`pawtrace run`'s, else `<run_dir>/checkpoints`),
    or None when checkpoints are off or nothing will run."""
    cfg = {**DEFAULTS, **config}
    if not (cfg["checkpoints"] and cfg["run_missing"] and plant_factory is not None):
        return None
    from pawtrace.checkpoint import for_run

    return for_run(default_root=f"{_resolve(str(cfg['run_dir']))}/checkpoints", every_s=cfg["checkpoint_every_s"],
                   every_steps=cfg["checkpoint_every_steps"], keep=int(cfg["checkpoint_keep"]), fresh=fresh)


def run_one(label: str, config: Mapping[str, Any], seed: int, plant_factory: PlantFactory | None, *,
            load_only: bool = False, progress=None, checkpoints=None, fresh: bool = False) -> ScenarioResult | None:
    """Run (or load) one controller's 30 s run; saved as `<run_dir>/<scenario>-<label>-s<seed>.json`.
    A stopped run resumes from its newest checkpoint in `checkpoints` (`checkpoint_store`) unless `fresh`."""
    cfg = {**DEFAULTS, **config}
    sc = scenario(float(cfg["duration_s"]), str(cfg["drive"]))
    return run_scenario(plant_factory, make_controller(label, cfg), sc, seed=int(seed),
                        out_dir=_resolve(str(cfg["run_dir"])), run_id=f"{sc.id}-{label}-s{int(seed)}",
                        impedance_mode="current", z0_kohm=Z_E_KOHM, signal_map=dict(cfg["signal_map"]),
                        to_uV=float(cfg["to_uV"]), meta={"paper": "biswas2024", "label": label},
                        load_only=load_only, progress=progress, restart=fresh and not load_only,
                        checkpoints=None if load_only else checkpoints)


def labels_of(config: Mapping[str, Any]) -> list[str]:
    """The config's controllers, with the off and open-loop references first."""
    labels = [lab for lab in ({**DEFAULTS, **config})["controllers"] if lab not in ("off", "open_loop")]
    return ["off", "open_loop", *labels]


def run_comparison(config: Mapping[str, Any], seed: int, plant_factory: PlantFactory | None = None,
                   progress=None, fresh: bool = False) -> dict:
    """Run or load each controller of `config` (one 30 s run each, seed `seed`); return the series."""
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    if cfg["run_missing"] and plant_factory is None:
        raise ValueError("run_missing needs a plant_factory")
    labels = labels_of(cfg)
    store = checkpoint_store(cfg, plant_factory, fresh=fresh)
    results = {lab: run_one(lab, cfg, seed, plant_factory, load_only=not cfg["run_missing"], progress=progress,
                            checkpoints=store, fresh=fresh)
               for lab in labels}
    return panel_series(results, cfg, labels)


def panel_series(results: Mapping[str, ScenarioResult | None], config: Mapping[str, Any], labels) -> dict:
    cfg = {**DEFAULTS, **config}
    ms = measures(results)

    def table(key: str) -> dict:
        return {"kind": "table", "x": list(labels), "y": [ms[lab][key] for lab in labels]}

    mv, pr = cfg["mse_variant"], cfg["power_reading"]
    se_key = f"se_{cfg['se_numerator']}_{cfg['se_denominator']}"
    series = {
        "mse_pct": table(f"mse_pct_{mv}"),
        "power_pct": table(f"power_pct_{pr}"),
        "se": table(se_key),
        "amp_min_mA": table("amp_min_mA"), "amp_max_mA": table("amp_max_mA"),
        "amp_mean_mA": table("amp_mean_mA"),
        "amp_decreases": table("amp_decreases"), "amp_increases": table("amp_increases"),
        "beta_mean_uV": table("beta_mean_uV"),
        "runs": {"kind": "table", "x": list(labels), "y": [1.0 if ms[lab]["complete"] else 0.0 for lab in labels]},
    }
    for v in MSE_VARIANTS:
        series[f"mse_pct_{v}"] = table(f"mse_pct_{v}")
    for p in POWER_READINGS:
        series[f"power_uW_{p}"] = table(f"power_uW_{p}")
        series[f"power_pct_{p}"] = table(f"power_pct_{p}")
    for num in SE_NUMERATORS:
        for den in SE_DENOMINATORS:
            series[f"se_{num}_{den}"] = table(f"se_{num}_{den}")
    for lab in labels:
        r = results.get(lab)
        series[f"amp_at_11_12_{lab}"] = {"kind": "table", "x": ["t11", "t12"],
                                         "y": [amplitude_at(r, 11.0), amplitude_at(r, 12.0)]}
    return series
