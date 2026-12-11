# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Scenario 2 on the twin against NEURON's Table 2 run logs (one seed, read-only), over the window
every NEURON log covers.

    twin/.venv/bin/python twin/studies/compare_table2.py --logs <runs/fleming2020selftuning> --twin DIR

For each controller (off, self_tuning, p10, p40): the relative signed MSE of the end-of-step ARV
against 0.1 uV as % of the DBS-off run, pulse power (uW), and per drive segment the mean ARV (uV) and
mean delivered amplitude (mA). NEURON gives one value (seed 0); the twin gives one per seed, so we
report where NEURON's value falls in the twin's seed spread. Not a pre-registered test: a check that
the closed loop behaves alike over a minute of simulated time.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

CTRLS = ("off", "self_tuning", "p10", "p40")
TARGET_UV = 0.1
FREQ_HZ, PW_MS, Z_KOHM = 130.0, 0.06, 0.5


def load_log(path):
    beta, amp = [], []
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("kind") != "step":
                continue
            r = d["row"]
            beta.append(r["beta_end_uV"] if r["beta_end_uV"] is not None else np.nan)
            amp.append(r["delivered_mA"])
    return np.array(beta, float), np.array(amp, float)


def measures(beta_uV, amp, off_mse, segs):
    rel = (beta_uV - TARGET_UV) / TARGET_UV
    mse = float(np.nanmean(rel ** 2))
    out = dict(mse=mse, mse_pct=100.0 * mse / off_mse if off_mse else np.nan,
               power_uW=float(np.mean(np.where(amp > 0, Z_KOHM * amp ** 2 * 1e3 * FREQ_HZ * PW_MS * 1e-3, 0.0))))
    for name, (k0, k1) in segs.items():
        out["beta_" + name] = float(np.nanmean(beta_uV[k0:k1]))
        out["amp_" + name] = float(np.mean(amp[k0:k1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--low", type=float, default=0.218)
    ap.add_argument("--json")
    a = ap.parse_args()
    nr = {c: load_log(os.path.join(a.logs, "s2-%s-s0.jsonl" % c)) for c in CTRLS}
    z = np.load(os.path.join(a.twin, "s2.npz"))
    labels = [l.split("/") for l in z["labels"]]
    n = min(min(len(b) for b, _ in nr.values()), z["beta_end"].shape[1])
    T = n * 0.02
    segs = {"low0_10": (0, 500), "high10_40": (500, 2000), "low40_%g" % T: (2000, n)}
    nm = {}
    off_n = float(np.nanmean(((nr["off"][0][:n] - TARGET_UV) / TARGET_UV) ** 2))
    for c in CTRLS:
        nm[c] = measures(nr[c][0][:n], nr[c][1][:n], off_n, segs)
    tw = {c: [] for c in CTRLS}
    seeds = sorted({int(s) for l, c, s in labels if abs(float(l) - a.low) < 1e-9})
    for s in seeds:
        row = {c: i for i, (l, c, s2) in enumerate(labels) if abs(float(l) - a.low) < 1e-9 and int(s2) == s}
        b_off = z["beta_end"][row["off"], :n] * 1000.0
        off_t = float(np.mean(((b_off - TARGET_UV) / TARGET_UV) ** 2))
        for c in CTRLS:
            tw[c].append(measures(z["beta_end"][row[c], :n] * 1000.0, z["amp"][row[c], :n], off_t, segs))
    print("window 0-%.2f s, low drive %g nA; NEURON seed 0 vs twin %d seeds (mean [min, max]; NEURON's rank among them)"
          % (T, a.low, len(seeds)))
    rows = []
    for c in CTRLS:
        for key in nm[c]:
            if key == "mse" or (c == "off" and key in ("mse_pct", "power_uW") or key.startswith("amp_") and c == "off"):
                continue
            v = np.array([m[key] for m in tw[c]])
            rank = int(np.sum(v < nm[c][key]))
            rows.append(dict(controller=c, measure=key, neuron=nm[c][key], twin_mean=float(v.mean()),
                             twin_min=float(v.min()), twin_max=float(v.max()), rank=rank, n=len(v)))
            print("%-12s %-16s NEURON %9.4g   twin %9.4g [%9.4g, %9.4g]   rank %d/%d" % (
                c, key, nm[c][key], v.mean(), v.min(), v.max(), rank, len(v)))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(window_s=T, low_nA=a.low, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
