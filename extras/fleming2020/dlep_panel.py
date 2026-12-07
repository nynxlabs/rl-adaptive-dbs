# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""pawtrace panel entry: DBS-evoked local potentials (Opri et al. 2025) on the Fleming 2020 circuit.

Panel: ``.pawtrace/papers/opri2025/panels/dlep-lf-vs-hf.yaml`` (our private pawtrace project),
``run.entry: extras.fleming2020.dlep_panel:dlep_lf_vs_hf``.

The protocol and the measures come from Opri et al.'s paper only (spec ``opri2025``); the circuit
is Fleming et al.'s published code, run by ``runner.py pulses`` in the extra's own environment.
This module runs in the core environment: it builds the pulse schedule from the panel config,
calls the runner as a subprocess, and measures the LFP with the core's ``adapters.dlep``.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from adapters import dlep
from extras.fleming2020.panels import RUNNER, VENV_PY, ROOT, _stop

# The paper's protocol (Methods § Experimental stimulation paradigm; Fig. 1B). Item ids from the
# opri2025 spec. A config may shorten the counts (smoke runs); anything else stays as stated.
PROTOCOL = {
    "amplitude_mA": 1.0,          # stim.amplitude
    "phase1_ms": 0.06,            # stim.waveform: 60 us first (cathodic) phase
    "interphase_ms": 0.07,        # stim.waveform: 70 us interphase
    "phase2_ms": 0.48,            # stim.waveform: 480 us second phase
    "charge_balanced": True,      # stim.waveform: "asymmetric, charge-balanced": phase 2 at 60/480 of phase 1
    "lf_rate_hz": 10.0,           # stim.lf: single pulses at 10 Hz
    "lf_pulses": 120,             # stim.lf: 12 s
    "hf_rate_hz": 130.0,          # stim.hf: 130 Hz within a burst
    "hf_pulses_per_burst": 11,    # stim.hf
    "hf_gap_ms": 100.0,           # stim.hf: 100 ms without stimulation between bursts
    "hf_bursts": 30,              # stim.hf
    "pause_ms": 3000.0,           # stim.pause: 3 s between settings
}
# Ours: not in the paper (see the ledger)
DEFAULTS = {
    "baseline_ms": 3000.0,        # no-stimulation stretch first (the paper records rest separately)
    "sham_spacing_ms": 100.0,     # sham events in the baseline, at the LF spacing
    "tail_ms": 200.0,             # after the last burst, so its epoch fits
    "rec_interval_ms": 0.1,       # LFP sampled at 10 kHz (the scripts' 2 kHz is too coarse for 250-530 Hz)
    "seed_steady_state": None,    # None: one steady state per seed
    "beta_drive": "constant",
    "timeout_s": 9000.0,          # per simulation; the paper's protocol is about 23 s of simulation (~1.5 h)
    "out": None,
    "reuse": True,
    "dlep": {},                   # overrides for adapters.dlep.DlepSettings
}


def schedule(config: dict) -> dict:
    """The pulse onsets (ms after the steady state) and the event times each measure averages over."""
    unknown = set(config or {}) - set(PROTOCOL) - set(DEFAULTS)
    if unknown:  # a misspelt key would otherwise run the default (the full protocol)
        raise ValueError(f"unknown panel config keys: {sorted(unknown)}")
    p = {**PROTOCOL, **{k: v for k, v in (config or {}).items() if k in PROTOCOL}}
    c = {**DEFAULTS, **{k: v for k, v in (config or {}).items() if k in DEFAULTS}}
    t = float(c["baseline_ms"])
    sham = list(np.arange(c["sham_spacing_ms"], t - c["sham_spacing_ms"] + 1e-9, c["sham_spacing_ms"]))
    lf = [t + i * 1000.0 / p["lf_rate_hz"] for i in range(int(p["lf_pulses"]))]
    t = lf[-1] + 1000.0 / p["lf_rate_hz"] + p["pause_ms"]
    period = 1000.0 / p["hf_rate_hz"]
    onsets, burst_last = list(lf), []
    for _ in range(int(p["hf_bursts"])):
        burst = [t + i * period for i in range(int(p["hf_pulses_per_burst"]))]
        onsets += burst
        burst_last.append(burst[-1])
        t = burst[-1] + p["hf_gap_ms"]
    runtime = burst_last[-1] + c["tail_ms"]
    # whole controller periods (20 ms), so the scripts' chunked LFP ends on a boundary
    runtime = float(np.ceil(runtime / 20.0) * 20.0)
    ratio = p["phase1_ms"] / p["phase2_ms"] if p["charge_balanced"] else 0.0
    sched = {"onsets_ms": [round(x, 2) for x in onsets], "amplitude_mA": float(p["amplitude_mA"]),
             "phase1_ms": p["phase1_ms"], "interphase_ms": p["interphase_ms"], "phase2_ms": p["phase2_ms"],
             "phase2_ratio": ratio}
    return {"schedule": sched, "runtime_ms": runtime, "protocol": p, "settings": c,
            "events": {"sham": [round(x, 2) for x in sham], "lf": [round(x, 2) for x in lf],
                       "hf": [round(x, 2) for x in burst_last]}}


def run_pulses(config: dict, seed: int) -> tuple[dict, dict, np.ndarray, float]:
    plan = schedule(config)
    c = plan["settings"]
    ss_seed = int(seed) if c["seed_steady_state"] is None else int(c["seed_steady_state"])
    base = ROOT / "runs" / "fleming2020" / "opri2025-dlep"
    p = plan["protocol"]
    key = (f"seed{int(seed)}-ss{ss_seed}-lf{int(p['lf_pulses'])}-hf{int(p['hf_bursts'])}x{int(p['hf_pulses_per_burst'])}"
           f"-{p['amplitude_mA']:g}mA")
    out = Path(c["out"]) if c["out"] else base / key
    out.mkdir(parents=True, exist_ok=True)
    if not VENV_PY.exists():
        raise RuntimeError("Fleming 2020 module not installed: run `bash extras/fleming2020/install.sh`")
    (out / "schedule.json").write_text(json.dumps(plan["schedule"]))
    cmd = [str(VENV_PY), "-I", str(RUNNER), "pulses", "--out", str(out), "--schedule", str(out / "schedule.json"),
           "--seed", str(int(seed)), "--ss-seed", str(ss_seed), "--ss-dir", str(base / f"steady-state-ss{ss_seed}"),
           "--runtime-ms", repr(plan["runtime_ms"]), "--rec-interval-ms", repr(float(c["rec_interval_ms"])),
           "--beta-drive", c["beta_drive"], "--timeout-s", repr(float(c["timeout_s"]))]
    if c["reuse"]:
        cmd.append("--reuse")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    proc = subprocess.Popen(cmd, env=env)
    try:
        code = proc.wait(timeout=2 * float(c["timeout_s"]) + 600)
    except BaseException:
        _stop(proc)
        raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    result = json.loads((out / "result.json").read_text())
    data = np.load(out / "lfp.npz")
    return plan, result, data["lfp_mV"] * 1e3, float(data["fs_hz"])  # uV


def dlep_lf_vs_hf(config: dict, seed: int) -> dict:
    """Evoked STN LFP after single low-frequency pulses and after high-frequency bursts.

    Series:
      lf_dlep, hf_dlep, sham_dlep   curves: the averaged, drift-removed STN LFP (uV) vs ms after the
                                    event (each LF pulse; the last pulse of each HF burst; sham events
                                    in the no-stimulation baseline), x from -5 to 95 ms
      lf_evoked, hf_evoked          the same averages before drift removal
      features                      table: lf_rms, hf_rms, sham_rms (uV, 4-20 ms), lf_freq, hf_freq
                                    (Hz, first two peaks; NaN without two), lf_late_rms (uV, 60-95 ms
                                    after an LF pulse, before the next), n_* event counts
    """
    plan, result, lfp_uV, fs = run_pulses(config, seed)
    settings = dlep.DlepSettings(**{k: (tuple(v) if isinstance(v, list) else v)
                                    for k, v in plan["settings"]["dlep"].items()})
    res = {name: dlep.measure(lfp_uV, fs, plan["events"][name], settings) for name in ("sham", "lf", "hf")}
    late = dlep.rms(res["lf"]["t_ms"], res["lf"]["dlep"], (60.0, 95.0))
    meta = {"seed": result["seed"], "ss_seed": result["ss_seed"], "fs_hz": fs, "runtime_ms": result["runtime_ms"],
            "upstream": result["commit"][:12], "patches": result["patches"], "gpe_entrained": result["gpe_entrained"],
            "amplitude_mA": plan["schedule"]["amplitude_mA"], "dlep": {**settings.__dict__}}
    feats = {"lf_rms": res["lf"]["rms"], "hf_rms": res["hf"]["rms"], "sham_rms": res["sham"]["rms"],
             "lf_freq": res["lf"]["frequency_hz"], "hf_freq": res["hf"]["frequency_hz"], "lf_late_rms": late,
             "n_lf": res["lf"]["n_events"], "n_hf": res["hf"]["n_events"], "n_sham": res["sham"]["n_events"],
             "lf_peaks": res["lf"]["n_peaks"], "hf_peaks": res["hf"]["n_peaks"]}
    out = {}
    for name, r in res.items():
        out[f"{name}_dlep"] = {"x": r["t_ms"].tolist(), "y": r["dlep"].tolist(), "meta": meta}
        out[f"{name}_evoked"] = {"x": r["t_ms"].tolist(), "y": r["evoked"].tolist(), "meta": meta}
    out["features"] = {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table", "meta": meta}
    return out
