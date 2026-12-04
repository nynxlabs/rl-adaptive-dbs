# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""pawtrace panel entries for the Fleming 2020 module (panel contract: ``fn(config, seed) -> series``).

This module runs in the core environment (stdlib only) and never imports NEURON, PyNN or the
authors' code: it calls ``runner.py`` in the extra's own environment (``.venv``, made by
install.sh) as a subprocess and reads back the JSON it writes.

Panel: ``.pawtrace/papers/fleming2020/panels/beta-healthy-pd.yaml`` (our private pawtrace project),
``run.entry: extras.fleming2020.panels:beta_healthy_pd``.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENV_PY = HERE / ".venv" / "bin" / "python"
RUNNER = HERE / "runner.py"

# The authors' scripts fix these; a panel config that asks for something else is an error, not
# a silent mismatch.
FIXED = {"dt_ms": 0.01, "warmup_s": 6.0, "dbs_frequency_Hz": 130.0, "dbs_pulse_width_us": 60.0}
# Same limits as runner.check_settings (repeated here: this module stays stdlib-only and never
# imports the runner), so a bad config fails before the ~23 min steady state.
MAX_DBS_MA = 3.0
BETA_DRIVES = ("constant",) + tuple(f"bursts:{k}" for k in range(1, 11))

# Our run settings (a panel's run.configs may override them under these names)
DEFAULTS = {
    # The authors' DBS script runs 32 s from the steady state. On our workstation the model runs at about
    # 0.23 s of wall time per simulated ms (the 6 s steady state took 1371 s), so 32 s would take
    # over 2 h per run. Two runs side by side go at about 0.29 s/ms each, so we run 4.8 s to keep a
    # DBS off + on pair under a 30 min job (DBS starts at 2.02 s; the PSD uses 2.1 s to the end).
    "runtime_ms": 4800.0,
    # None: one steady state per seed (seeded with it). A shared steady state makes seeds moot: the
    # post-warm-up noise has no effect on the DBS runs (seed 1 from ss0 was bit-identical to seed 0).
    "ss_seed": None,
    "psd": {},               # overrides for runner.PSD (Welch, 1 s Hann segments, 50% overlap)
    "timeout_s": 1800.0,     # per simulation process
    "out": None,             # run folder; default runs/fleming2020/beta-healthy-pd/<key>
    "reuse": True,           # reuse a finished run with the same settings (runner.identity)
}
STOP_GRACE_S = 15.0          # after SIGTERM, before SIGKILL


def _settings(config: dict) -> dict:
    cfg = {**DEFAULTS, **(config or {})}
    if cfg.get("network", "parkinsonian") != "parkinsonian":
        raise ValueError("the authors' code has only the parkinsonian network")
    if cfg.get("healthy"):
        raise ValueError("no healthy network: the authors' code doesn't define one (README § Healthy condition)")
    drive = cfg.get("beta_drive", "constant")
    dbs = cfg.get("dbs_on") or {"amplitude_mA": 2.5, "frequency_Hz": 130, "pulse_width_us": 60}
    checks = {"dt_ms": cfg.get("dt_ms", FIXED["dt_ms"]), "warmup_s": cfg.get("warmup_s", FIXED["warmup_s"]),
              "dbs_frequency_Hz": dbs.get("frequency_Hz", 130), "dbs_pulse_width_us": dbs.get("pulse_width_us", 60)}
    for k, v in checks.items():
        if float(v) != FIXED[k]:
            raise ValueError(f"{k}={v}: the authors' scripts fix it at {FIXED[k]}")
    amp = float(dbs["amplitude_mA"])
    if not 0.0 <= amp <= MAX_DBS_MA:
        raise ValueError(f"amplitude_mA={amp}: the script's constant controller runs 0..{MAX_DBS_MA} mA")
    if drive not in BETA_DRIVES:
        raise ValueError(f"beta_drive must be 'constant' or 'bursts:1'..'bursts:10', got {drive!r}")
    return {**cfg, "beta_drive": drive, "dbs_mA": amp}


def _stop(proc: subprocess.Popen) -> None:
    """Stop the runner: SIGTERM (it kills its simulations' process groups as it exits), then
    SIGKILL after a grace period."""
    for sig, wait in ((signal.SIGTERM, STOP_GRACE_S), (signal.SIGKILL, None)):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_pair(config: dict, seed: int) -> dict:
    """Run (or reuse) steady state + DBS off + DBS on for one seed; returns the runner's result.json."""
    cfg = _settings(config)
    ss_seed = int(seed) if cfg["ss_seed"] is None else int(cfg["ss_seed"])
    key = (f"seed{int(seed)}-ss{ss_seed}-{int(cfg['runtime_ms'])}ms-{cfg['beta_drive'].replace(':', '')}"
           f"-{cfg['dbs_mA']:g}mA")
    base = ROOT / "runs" / "fleming2020" / "beta-healthy-pd"
    out = Path(cfg["out"]) if cfg["out"] else base / key
    ss_dir = base / f"steady-state-ss{ss_seed}"
    res = out / "result.json"
    if not VENV_PY.exists():
        raise RuntimeError("Fleming 2020 module not installed: run `bash extras/fleming2020/install.sh`")
    cmd = [str(VENV_PY), "-I", str(RUNNER), "pair", "--out", str(out), "--seed", str(int(seed)),
           "--runtime-ms", repr(float(cfg["runtime_ms"])), "--dbs-mA", repr(cfg["dbs_mA"]),
           "--beta-drive", cfg["beta_drive"], "--psd", json.dumps(cfg["psd"]),
           "--ss-seed", str(ss_seed), "--ss-dir", str(ss_dir), "--timeout-s", repr(float(cfg["timeout_s"]))]
    if cfg["reuse"]:
        cmd.append("--reuse")  # the runner checks the saved pair's identity (code, patches, settings)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    # steady state, then the two runs side by side, each capped at timeout_s by the runner. The
    # runner stays in our process group, so signals sent to the group (a closed terminal, `timeout`
    # around pawtrace) reach it too, and it stops its simulations on the way out.
    proc = subprocess.Popen(cmd, env=env)
    try:
        code = proc.wait(timeout=2 * float(cfg["timeout_s"]) + 600)
    except BaseException:
        _stop(proc)
        raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    return json.loads(res.read_text())


def beta_healthy_pd(config: dict, seed: int) -> dict:
    """STN LFP PSDs of the published (parkinsonian) network: DBS off vs open-loop DBS.

    Series (one shared grid; x = Hz, 0..200 in 1 Hz steps; y = one-sided PSD, V^2/Hz):
      psd_pd    DBS off, constant beta drive (Fig. 2H gray)
      psd_dbs   open-loop DBS at config.dbs_on, same seed and steady state (Fig. 2H black)
    psd_healthy is left out: the authors' code has no healthy network.
    """
    r = run_pair(config, seed)
    off, on = r["conditions"]["dbs_off"], r["conditions"]["dbs_on"]
    if off["freq_hz"] != on["freq_hz"]:
        raise RuntimeError("DBS-off and DBS-on spectra are on different grids")
    meta = {"seed": r["seed"], "ss_seed": r["ss_seed"], "runtime_ms": r["runtime_ms"], "beta_drive": r["beta_drive"],
            "psd": r["psd"], "upstream": r["commit"][:12], "patches": r["patches"]}
    return {
        "psd_pd": {"x": off["freq_hz"], "y": off["psd_V2_per_hz"], "meta": {**meta, "dbs_mA": 0.0}},
        "psd_dbs": {"x": on["freq_hz"], "y": on["psd_V2_per_hz"], "meta": {**meta, **r["dbs_on"]}},
    }
