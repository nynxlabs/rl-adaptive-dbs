# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Double-single gate 4 (PARITY.md § Double-single cable): Table 2 under f64+cableds against the stored
float64 first pass, seeds 0-15, paired by seed. Pass: every one of the 20 numbers (MSE % and pulse
power, 10 cells) has |mean over seeds of (cableds - f64)| <= 1.5 x that number's float64 seed sd
(``gaptests.FIRST_SD``).

    twin/.venv/bin/python -I twin/parity/ds_table2.py --root <paper-only selftuning checkout>
        --ref <stored float64 first pass> --unseal <step (c) verdict> --new twin/runs/ds-gate/table2
        [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "studies"))
import gaptests as gt  # noqa: E402
import rescore as rs  # noqa: E402
import selftuning as st  # noqa: E402

BOUND = 1.5


def per_seed(recs, tgt, m):
    by = {(r["key"][0], r["key"][2], r["key"][3]): r for r in recs if r["key"][1] in (None, 0.218)}
    out = {}
    for c in gt.CELLS:
        sid, ctrl = c
        src = st.OFF_FROM.get(sid, sid)
        for (s2, c2, seed), r in by.items():
            if (s2, c2) != c:
                continue
            off = by[(src, "off", seed)]
            t = tgt[sid][:m]
            mse = 100 * gt.rel_mse(r["beta"][:m], t) / gt.rel_mse(off["beta"][:m], t)
            pw = float(np.where(r["amp"][:m] > 0, r["z"][:m] * r["amp"][:m] ** 2 * gt.UW * gt.FPW, 0).mean())
            out[(c, seed)] = (mse, pw)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--unseal")
    ap.add_argument("--new", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    st.check_unsealed(a.ref, a.unseal)
    fs = rs.load_fs(a.root)
    ref, new = rs.load_copies(a.ref), rs.load_copies(a.new)
    m = min({r["beta"].size for r in ref} | {r["beta"].size for r in new})
    tgt = rs.target_table(fs, m)
    R, N = per_seed(ref, tgt, m), per_seed(new, tgt, m)
    seeds = sorted({s for (_, s) in N})
    rows, ok = [], True
    print("gate 4: f64+cableds (%s) vs stored float64 (%s), seeds %s, %d periods, bound %.1f x seed sd" % (
        a.new, a.ref, seeds, m, BOUND))
    print("%-7s %-6s %9s %9s %8s %8s %6s %s" % ("number", "cell", "f64", "cableds", "diff", "diff sd", "bound", "verdict"))
    for kind, k in (("mse", 0), ("power", 1)):
        for c in gt.CELLS:
            f = np.array([R[(c, s)][k] for s in seeds])
            d = np.array([N[(c, s)][k] for s in seeds])
            diff = d - f
            bound = BOUND * gt.FIRST_SD[kind][c]
            good = bool(abs(diff.mean()) <= bound)
            ok &= good
            rows.append(dict(kind=kind, cell=gt.cell_name(c), f64=float(f.mean()), cableds=float(d.mean()),
                             diff=float(diff.mean()), diff_sd=float(diff.std(ddof=1)), bound=bound, pass_=good))
            print("%-7s %-6s %9.3f %9.3f %+8.3f %8.3f %6.3f %s" % (kind, gt.cell_name(c), f.mean(), d.mean(),
                                                               diff.mean(), diff.std(ddof=1), bound, "ok" if good else "FAIL"))
    print("GATE 4 %s" % ("PASS" if ok else "FAIL"))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(seeds=seeds, periods=m, bound=BOUND, rows=rows, passed=ok), fh, indent=1)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
