# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Step (c) design: how many NEURON seeds the pre-registered bounds need, from the twin's spread alone.

    twin/.venv/bin/python twin/parity/power.py runs/twin-c/f64 [--group shared] [--twin-n 16]

Uses only the twin's runs (no NEURON result): each primary metric's seed-to-seed SD, assumed equal in
NEURON, gives the expected Welch 90 % half-width for n NEURON seeds against the twin's seeds; delta is
taken at the twin's means. Prints, per metric, the half-width as a fraction of delta for each n.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stats import delta, metrics  # noqa: E402


def twin_metrics(twin_dir, group):
    z = np.load(os.path.join(twin_dir, "twin.npz"))
    out = {"OFF": [], "OL": [], "CL": []}
    for i, l in enumerate(z["labels"]):
        g, s, kind = l.split("/")
        if g != group:
            continue
        d = np.concatenate([[0.0], z["lfp"][i]])
        spk = z["spk"][i].astype(np.int64)
        if kind == "ol":
            out["OFF"].append(metrics(d, spk, z["beta"][i], z["amp"][i], "OFF"))
            out["OL"].append(metrics(d, spk, z["beta"][i], z["amp"][i], "OL"))
        else:
            out["CL"].append(metrics(d, spk, z["beta"][i], z["amp"][i], "CL"))
    return out


def main():
    from scipy import stats as st
    ap = argparse.ArgumentParser()
    ap.add_argument("twin")
    ap.add_argument("--group", default="shared")
    ap.add_argument("--ns", type=int, nargs="*", default=[4, 6, 8, 10, 12, 16])
    a = ap.parse_args()
    tw = twin_metrics(a.twin, a.group)
    off_b = np.mean([m["B"] for m in tw["OFF"]])
    print("%-4s %-12s %10s %10s %8s  " % ("cond", "metric", "mean", "sd", "delta") + " ".join("n=%-5d" % n for n in a.ns))
    worst = {n: 0.0 for n in a.ns}
    for cond, ms in tw.items():
        nt = len(ms)
        for metric in ms[0]:
            x = np.array([m[metric] for m in ms])
            dl = delta(metric, x.mean(), off_b)
            if dl is None:
                continue
            sd = x.std(ddof=1)
            fr = []
            for n in a.ns:
                va, vb = sd ** 2 / nt, sd ** 2 / n
                se = np.sqrt(va + vb)
                df = (va + vb) ** 2 / (va ** 2 / (nt - 1) + vb ** 2 / (n - 1)) if se > 0 else 1e9
                f = st.t.ppf(0.95, df) * se / dl
                fr.append(f)
                worst[n] = max(worst[n], f)
            print("%-4s %-12s %10.4g %10.4g %8.3g  " % (cond, metric, x.mean(), sd, dl) + " ".join("%-7.2f" % f for f in fr))
    print("worst half-width / delta: " + "  ".join("n=%d %.2f" % (n, w) for n, w in worst.items()))


if __name__ == "__main__":
    main()
