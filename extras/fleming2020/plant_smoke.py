# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Drive ``FlemingPlant`` through a fixed amplitude/drive plan and save what came back.

A wiring check and calibration tool, not a controller: each plan row holds an amplitude and a
drive level from its start time until the next row (a number instead of "high"/"low" is a
cortical bias in nA: calibration only). Runs in the core environment:

    uv run python extras/fleming2020/plant_smoke.py --out runs/fleming2020/plant-smoke/s0 \\
        --plan '[[0, 2.5, "high"], [0.4, 0, "high"], [0.7, 0, "low"]]' --duration 1.0

Writes ``summary.json`` (per-call beta ARV, cortical rate, commanded and delivered amplitude, pulse
counts, model memory, wall time) and ``signals.npz`` (LFP before and after DBS onset, beta ARV).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.interface import StimCommand  # noqa: E402
from extras.fleming2020.plant import PERIOD_S, FlemingPlant, check_drive_schedule  # noqa: E402


def run(out: Path, plan: list, duration_s: float, seed: int = 0, steady_state: Path | None = None,
        max_duration_s: float = 130.0, bounded: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = [(float(t), float(a), d) for t, a, d in plan]
    drives = []
    for t, _, d in rows:  # the drive schedule: the plan's drive changes
        if not drives or drives[-1][1] != d:
            drives.append((t, d))
    named = all(d in ("high", "low") for _, d in drives)
    plant = FlemingPlant(seed, check_drive_schedule(drives if named else [(t, "high") for t, _ in drives]),
                         max_duration_s=max_duration_s, steady_state=steady_state, out=out / "model", bounded=bounded)
    if not named:  # calibration: a bias in nA instead of a level (the model process accepts both)
        plant.drive_schedule = tuple(drives)
    t_start = time.monotonic()
    mem = []
    try:
        obs0 = plant.reset()
        t_reset = time.monotonic() - t_start
        mem.append({"t_s": 0.0, **plant.model_memory()})
        lfp, n = [], int(round(duration_s / PERIOD_S))
        for k in range(n):
            t = k * PERIOD_S
            amp = [a for t0, a, _ in rows if t0 <= t + 1e-9][-1]
            res = plant.step(PERIOD_S, StimCommand(amplitude=amp))
            lfp.append(res.observation.values["lfp"])
            if (k + 1) % 10 == 0:
                mem.append({"t_s": round((k + 1) * PERIOD_S, 6), **plant.model_memory()})
        wall = time.monotonic() - t_start
    finally:
        plant.close()
    hist = plant.history
    summary = {"seed": seed, "plan": rows, "drive_schedule": drives, "duration_s": duration_s,
               "max_duration_s": max_duration_s, "bounded": bounded,
               "steady_state": str(steady_state) if steady_state else None, "hello": plant.hello,
               "wall_s": round(wall, 1), "reset_wall_s": round(t_reset, 1),
               "step_wall_s_per_sim_ms": round((wall - t_reset) / (duration_s * 1000.0), 4),
               "reset_wall_s_per_sim_ms": round(t_reset / 2020.0, 4), "memory_MB": mem,
               "beta_arv_k0": obs0.latest("beta_arv"), "calls": hist}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "signals.npz", pre_dbs_lfp_mV=plant.pre_dbs_lfp,
                        lfp_mV=np.concatenate(lfp) if lfp else np.zeros(0),
                        beta_arv=np.array([h["beta_arv"] for h in hist]))
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", type=json.loads, required=True,
                    help='JSON [[t_start_s, amplitude_mA, "high"|"low"|bias_nA], ...]')
    ap.add_argument("--duration", type=float, required=True, help="seconds after DBS onset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steady-state", type=Path, default=None, help="use this file as is (default: per-seed, by key)")
    ap.add_argument("--max-duration", type=float, default=130.0, help="the plant's max_duration_s (sets the script's runtime)")
    ap.add_argument("--unbounded", action="store_true")
    a = ap.parse_args(argv)
    s = run(a.out, a.plan, a.duration, a.seed, a.steady_state, a.max_duration, bounded=not a.unbounded)
    print(json.dumps({k: s[k] for k in ("wall_s", "reset_wall_s", "step_wall_s_per_sim_ms", "beta_arv_k0")}))
    print(json.dumps(s["memory_MB"][-1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
