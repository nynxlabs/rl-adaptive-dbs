# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2's scenario 2 (self-tuning paper) on the twin, for several low-drive biases at once.

    twin/.venv/bin/python twin/studies/selftuning_s2.py --root <repo checkout with the selftuning
        controllers> --out DIR [--low 0.212 0.2195 0.218] [--controllers off self_tuning p10 p40]
        [--seeds 4] [--dtype f32] [--duration-s 130]

Mirrors ``adapters.scenarios.fleming2020_selftuning.run_scenario`` with ``FlemingPlant`` (the
controllers and the scenario come from ``--root``, unchanged): a 6 s steady state at the script's
bias (0.245 nA), the low drive set from the steady state on, 2.02 s DBS off to the first call, then
one call per 20 ms: the controller sees the script's beta ARV (mV, x1000 for uV), commands mu (mA,
0..3), the drive for [t_k, t_k+1) follows the scenario's schedule (high = 0.245 nA, low = --low),
Z = 0.5 kOhm throughout. Scores as ``score()``: relative signed MSE of the end-of-step ARV against
the 0.1 uV target, as % of the same seed's and drive's DBS-off run; pulse power Z I^2 f PW (uW).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SS_MS = 6000.0
HIGH_NA = 0.245
PERIOD_S = 0.02
FREQ_HZ, PW_MS = 130.0, 0.06


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="repo checkout holding controllers/ and adapters/ (the selftuning branch)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--low", type=float, nargs="*", default=[0.212, 0.2195, 0.218])
    ap.add_argument("--controllers", nargs="*", default=["off", "self_tuning", "p10", "p40"])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f64"])
    ap.add_argument("--duration-s", type=float, default=130.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.root))
    from adapters.interface import Observation
    from adapters.scenarios import fleming2020_selftuning as fs
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network
    sc = fs.S2
    dtype = jnp.float64 if a.dtype == "f64" else jnp.float32
    t0 = time.time()
    ss = batch.Twin(batch.seed_keys([1000 + s for s in range(a.seeds)]), dtype)
    ss.advance_to(int(round(SS_MS / network.DT)))
    print("steady states: %d, %.0f s wall" % (ss.B, time.time() - t0), flush=True)
    labels, idx, keys = [], [], []
    for low in a.low:
        for c in a.controllers:
            for s in range(a.seeds):
                labels.append((low, c, s))
                idx.append(s)
                keys.append(jax.random.fold_in(jax.random.PRNGKey(s), 10))  # same noise for every controller and drive
    tw = batch.copies(ss, idx, jnp.stack(keys))
    del ss
    B = tw.B
    low_of = np.array([l for l, _, _ in labels])
    ctrls = [fs.make_controller(c, sc, {"to_uV": 1000.0}) for _, c, _ in labels]
    for c in ctrls:
        c.reset(0)

    def drive_bias(t):
        level = [v for t0_, v in sc.drive if t0_ <= t + 1e-9][-1]
        return np.full(B, HIGH_NA) if level == "high" else low_of

    tw.bias = jnp.asarray(drive_bias(0.0), dtype)  # drive0 holds from the steady state through t = 0
    loop = batch.ClosedLoop(tw, SS_MS)
    obs = loop.start()
    n = int(round(a.duration_s / PERIOD_S))
    rec = {k: np.zeros((B, n)) for k in ("x1_in", "mu", "theta", "amp", "beta_end", "bias")}
    for k in range(n):
        t = k * PERIOD_S
        mus = np.zeros(B)
        for i, c in enumerate(ctrls):
            o = Observation(t_start_s=t - PERIOD_S, t_end_s=t, values={"beta_arv": np.array([obs["beta"][i]])}, specs={})
            cmd = c.act(o)
            mus[i] = float(cmd.amplitude)
            rec["theta"][i, k] = c.last.theta
        z = sc.impedance_at(t)
        amp = np.clip(mus * fs.Z0_KOHM / z, 0.0, 3.0)
        b = drive_bias(t)
        tw.bias = jnp.asarray(b, dtype)
        rec["x1_in"][:, k] = obs["beta"]
        obs = loop.step(amp)
        rec["mu"][:, k], rec["amp"][:, k], rec["beta_end"][:, k], rec["bias"][:, k] = mus, amp, obs["beta"], b
        if k % 500 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0), flush=True)
    wall = time.time() - t0
    t_end = (np.arange(n) + 1) * PERIOD_S
    tgt = np.array([sc.target_at(t) for t in t_end])
    rel = (rec["beta_end"] * 1000.0 - tgt) / tgt
    mse = np.mean(rel ** 2, axis=1)
    power = np.mean(np.where(rec["amp"] > 0, fs.Z0_KOHM * rec["amp"] ** 2 * 1e3 * FREQ_HZ * PW_MS * 1e-3, 0.0), axis=1)
    summary = []
    for i, (low, c, s) in enumerate(labels):
        off = [j for j, (l2, c2, s2) in enumerate(labels) if l2 == low and c2 == "off" and s2 == s]
        pct = 100.0 * mse[i] / mse[off[0]] if off else float("nan")
        summary.append(dict(low_nA=low, controller=c, seed=s, mse_rel_signed=float(mse[i]), mse_pct=float(pct),
                            power_uW=float(power[i])))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "s2.npz"), labels=np.array(["%g/%s/%d" % l for l in labels]), **rec)
    with open(os.path.join(a.out, "s2.json"), "w") as fh:
        json.dump(dict(dtype=a.dtype, seeds=a.seeds, duration_s=a.duration_s, wall_s=wall, rows=summary), fh, indent=1)
    print("low nA   controller    MSE %% of off (mean, sd over %d seeds)   power uW (mean)" % a.seeds)
    for low in a.low:
        for c in a.controllers:
            r = [x for x in summary if x["low_nA"] == low and x["controller"] == c]
            p = np.array([x["mse_pct"] for x in r])
            print("%.4f   %-12s  %7.1f  %6.1f      %6.2f" % (low, c, p.mean(), p.std(ddof=1) if len(p) > 1 else 0.0,
                                                          np.mean([x["power_uW"] for x in r])))
    print("wall %.0f s" % wall)


if __name__ == "__main__":
    main()
