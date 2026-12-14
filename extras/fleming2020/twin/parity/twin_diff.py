# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Two twin builds on the same step (b) run: how far apart their trajectories are.

    twin/.venv/bin/python -I twin/parity/twin_diff.py new.npz old.npz [--json out]

Takes two ``parity/net.py --save`` files (the same NEURON dump, the same length) and reports, over the
whole run: the largest voltage difference per population (five probed cells each), the LFP's largest
absolute and relative difference, and whether the spike rasters are identical (each population, every
cell, the same steps). ``pass``: identical rasters, and the two builds no further apart than the twin
is from NEURON over the same run (PARITY.md (b): voltages within 3.5e-6 mV, LFP within 7e-10
relative), which is what a change that only moves float64 rounding should give.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

DV_TOL_MV = 3.5e-6     # the float64 twin's largest distance from NEURON in step (b)
LFP_TOL_REL = 7e-10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    x, y = np.load(a.a), np.load(a.b)
    assert x["lfp"].shape == y["lfp"].shape, "runs of different lengths"
    res = {"a": a.a, "b": a.b, "steps": int(x["lfp"].shape[0]), "max_abs_dv_mV": {}, "first_step_dv_over_tol": {},
           "spikes_identical": {}, "spike_counts": {}}
    for k in sorted(f for f in x.files if f.startswith("v_")):
        d = np.abs(np.asarray(x[k], float) - np.asarray(y[k], float))
        res["max_abs_dv_mV"][k[2:]] = float(d.max())
        over = np.flatnonzero(d.max(axis=1) > DV_TOL_MV)
        res["first_step_dv_over_tol"][k[2:]] = int(over[0]) if over.size else None
    dl = np.abs(np.asarray(x["lfp"], float) - np.asarray(y["lfp"], float))
    res["lfp_max_abs_diff"] = float(dl.max())
    res["lfp_max_rel_diff"] = float(dl.max() / max(np.abs(np.asarray(y["lfp"], float)).max(), 1e-300))
    for k in sorted(f for f in x.files if f.startswith("spk_")):
        res["spikes_identical"][k[4:]] = bool(np.array_equal(x[k], y[k]))
        res["spike_counts"][k[4:]] = [int(len(x[k])), int(len(y[k]))]
    res["pass"] = bool(all(res["spikes_identical"].values()) and max(res["max_abs_dv_mV"].values()) <= DV_TOL_MV
                       and res["lfp_max_rel_diff"] <= LFP_TOL_REL)
    res["tolerances"] = {"dv_mV": DV_TOL_MV, "lfp_rel": LFP_TOL_REL}
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
