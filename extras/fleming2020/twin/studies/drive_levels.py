# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Cortical drive levels on the twin: LFP peak and cortical rate against the soma bias, DBS off.

    twin/.venv/bin/python twin/studies/drive_levels.py --out DIR [--dtype f64+cableds] [--seeds 8] [--secs 5]
        [--bias 0.213 0.215 ...]

The plant side's protocol (extras/fleming2020/README.md § Drive levels, on NEURON, seed 0, 2.02 s
per level): a 6 s steady state at the script's bias (0.245 nA), the new bias from the steady state
on, DBS off; the LFP spectrum (Welch, 1 s Hann segments, 50 % overlap) peak in 5-40 Hz and the mean
cortical rate. Here every bias runs on ``--seeds`` steady states, for ``--secs`` seconds, so we report
the peak over the first 2.02 s (the plant side's window) and over the whole run, per seed.

Our rate counts cortical soma spikes at the network's NetCon threshold (10 mV); the plant side
counts upward crossings of -20 mV in the 2 kHz soma samples, which can count a beta-cycle doublet
twice, so the two counts needn't agree exactly.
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
FS = 2000.0
PLANT_WINDOW_S = 2.02


def peak_hz(x):
    from scipy import signal
    f, p = signal.welch(x, fs=FS, nperseg=int(FS), noverlap=int(FS / 2), window="hann")
    sel = (f >= 5) & (f <= 40)
    return float(f[sel][np.argmax(p[sel])]), f, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    # default: the double-single cable (the maintainers, dec 17 2026; PARITY.md § Double-single cable);
    # --dtype f64 is the float64 spot check
    ap.add_argument("--dtype", default="f64+cableds", choices=["f64+cableds", "f64", "f32"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--secs", type=float, default=5.0)
    ap.add_argument("--bias", type=float, nargs="*", default=[0.213, 0.215, 0.216, 0.217, 0.218, 0.220, 0.225, 0.245])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network, precision
    prec = precision.parse(a.dtype)
    dtype = prec["input"]  # (the bias; float64 in f64+cableds)
    if prec.cable_ds and jax.default_backend() != "gpu":
        print("note: no GPU, so the double-single cable kernel runs in Pallas' interpret mode (slow); "
              "--dtype f64 runs plain JAX", file=sys.stderr, flush=True)
    t0 = time.time()
    ss = batch.Twin(batch.seed_keys([1000 + s for s in range(a.seeds)]), prec)
    n_ss = int(round(SS_MS / network.DT))
    ss.advance_to(n_ss)
    print("steady states: %d, %.0f s wall" % (ss.B, time.time() - t0), flush=True)
    idx, keys, labels = [], [], []
    for b in a.bias:
        for s in range(a.seeds):
            idx.append(s)
            keys.append(jax.random.fold_in(jax.random.PRNGKey(s), 9))
            labels.append((b, s))
    tw = batch.copies(ss, idx, jnp.stack(keys))
    del ss
    tw.bias = jnp.asarray([b for b, _ in labels], dtype)
    j0 = n_ss // batch.LFP_EVERY
    tw.forget_before(j0)
    n_end = n_ss + int(round(a.secs * 1000.0 / network.DT))
    tw.advance_to(n_end)
    wall = time.time() - t0
    lfp = tw.lfp_series(j0 + 1, n_end // batch.LFP_EVERY + 1)  # (B, samples), sample i at 0.5 i ms after the ss
    n_plant = int(round(PLANT_WINDOW_S * FS))
    b_plant = tw.spike_counts(j0, j0 + n_plant)[:, 0] / 100.0 / PLANT_WINDOW_S
    b_all = tw.spike_counts(j0, n_end // batch.LFP_EVERY)[:, 0] / 100.0 / a.secs
    rows = []
    for i, (b, s) in enumerate(labels):
        pk2, _, _ = peak_hz(lfp[i, :n_plant])
        pk, f, p = peak_hz(lfp[i])
        rows.append(dict(bias_nA=b, seed=s, peak_hz_2s=pk2, peak_hz_all=pk, rate_2s=float(b_plant[i]), rate_all=float(b_all[i]),
                         psd_f=f[(f >= 5) & (f <= 40)].tolist(), psd=p[(f >= 5) & (f <= 40)].tolist()))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "drive_levels_%s.json" % a.dtype), "w") as fh:
        json.dump(dict(dtype=a.dtype, seeds=a.seeds, secs=a.secs, wall_s=wall, rows=rows), fh)
    print("bias   peak 2.02 s (median, range)   peak %g s (median, range)   rate 2.02 s   rate %g s   [%s, %d seeds]"
          % (a.secs, a.secs, a.dtype, a.seeds))
    for b in a.bias:
        r = [x for x in rows if x["bias_nA"] == b]
        p2 = [x["peak_hz_2s"] for x in r]; pa = [x["peak_hz_all"] for x in r]
        print("%.4f  %5.1f Hz (%g-%g)   %5.1f Hz (%g-%g)   %5.1f   %5.1f" % (
            b, np.median(p2), min(p2), max(p2), np.median(pa), min(pa), max(pa),
            np.mean([x["rate_2s"] for x in r]), np.mean([x["rate_all"] for x in r])))
    print("wall %.0f s" % wall)


if __name__ == "__main__":
    main()
