# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2 on the twin against NEURON's Table 2 run logs (one seed, read-only), per scenario over
the window NEURON's logs for that scenario cover.

    twin/.venv/bin/python twin/studies/compare_table2.py --root <selftuning checkout> \
        --logs <runs/fleming2020selftuning> --twin DIR [--scenarios s1 s2 s3] [--low 0.218] [--json F]

DIR is a ``selftuning.py run`` output (its ``seeds*/table.npz`` chunks). For each scenario and
controller: the relative signed MSE of the end-of-step ARV against the scenario's target as % of
the DBS-off run (scenario 3 borrows scenario 1's, as Table 2 does), pulse power Z I^2 f PW (uW),
and per segment of the scenario's schedule the mean ARV (uV) and mean delivered amplitude (mA).
NEURON gives one value (seed 0); the twin gives one per seed, so we report where NEURON's value
falls in the twin's seed spread. Not a pre-registered test.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selftuning import OFF_FROM, PERIOD_S, FREQ_HZ, PW_MS, check_unsealed, paper_only_root, parse_label  # noqa: E402


def load_log(path):
    beta, amp, z = [], [], []
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("kind") != "step":
                continue
            r = d["row"]
            beta.append(r["beta_end_uV"] if r["beta_end_uV"] is not None else np.nan)
            amp.append(r["delivered_mA"])
            z.append(r["z_kohm"])
    return np.array(beta, float), np.array(amp, float), np.array(z, float)


def segments(sc, n):
    """Step ranges between the scenario's schedule changes (target, drive, impedance ramp start)."""
    cuts = sorted({t for t, _ in sc.target_uV} | {t for t, _ in sc.drive} | {t for t, _ in sc.impedance_kohm})
    ks = sorted({min(int(round(t / PERIOD_S)), n) for t in cuts} | {0, n})
    return {"%g-%g s" % (k0 * PERIOD_S, k1 * PERIOD_S): (k0, k1) for k0, k1 in zip(ks, ks[1:]) if k1 > k0}


def measures(beta_uV, amp, z, tgt, off_mse, segs):
    mse = float(np.nanmean(((beta_uV - tgt) / tgt) ** 2))
    out = dict(mse_pct=100.0 * mse / off_mse if off_mse else np.nan,
               power_uW=float(np.mean(np.where(amp > 0, z * amp ** 2 * 1e3 * FREQ_HZ * PW_MS * 1e-3, 0.0))))
    for name, (k0, k1) in segs.items():
        out["beta " + name] = float(np.nanmean(beta_uV[k0:k1]))
        out["amp " + name] = float(np.mean(amp[k0:k1]))
    return out


def twin_runs(twin_dir, sid, low):
    """{controller: [(beta_uV, amp, z) per seed]} for one scenario, seeds in order."""
    out = {}
    for path in sorted(glob.glob(os.path.join(twin_dir, "seeds*", "table.npz"))):
        zf = np.load(path)
        for i, (s2, l2, c, seed) in enumerate(parse_label(x) for x in zf["labels"]):
            if s2 == sid and (l2 is None or abs(l2 - low) < 1e-9):
                out.setdefault(c, []).append((seed, zf["beta_end"][i] * 1000.0, zf["amp"][i], zf["z"][i]))
    return {c: [r[1:] for r in sorted(v, key=lambda r: r[0])] for c, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="repo checkout holding adapters/ (the selftuning branch)")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--scenarios", nargs="*", default=["s1", "s2", "s3"])
    ap.add_argument("--low", type=float, default=0.218)
    ap.add_argument("--json")
    ap.add_argument("--allow-code-root", action="store_true", help="accept a code-stage --root (after the paper-only freeze)")
    ap.add_argument("--unseal", help="a step (c) verdict json (stats.py compare --json) that unseals a sealed DIR")
    a = ap.parse_args()
    check_unsealed(a.twin, a.unseal)
    sys.path.insert(0, paper_only_root(a.root, a.allow_code_root))
    from adapters.scenarios import fleming2020_selftuning as fs
    rows = []
    for sid in a.scenarios:
        sc = fs.SCENARIOS[sid]
        ctrls = [c for c in fs.TABLE2_CONTROLLERS[sid]
                 if os.path.exists(os.path.join(a.logs, "%s-%s-s0.jsonl" % (sid, c)))]
        off_sid = sid if "off" in fs.TABLE2_CONTROLLERS[sid] else OFF_FROM[sid]
        nr = {c: load_log(os.path.join(a.logs, "%s-%s-s0.jsonl" % (sid, c))) for c in ctrls}
        nr_off = nr["off"] if off_sid == sid else load_log(os.path.join(a.logs, "%s-off-s0.jsonl" % off_sid))
        tw = twin_runs(a.twin, sid, a.low)
        tw_off = tw["off"] if off_sid == sid else twin_runs(a.twin, off_sid, a.low)["off"]
        n = min([len(v[0]) for v in nr.values()] + [len(nr_off[0])] + [len(r[0]) for v in tw.values() for r in v])
        T = n * PERIOD_S
        tgt = np.array([sc.target_at((k + 1) * PERIOD_S) for k in range(n)])
        segs = segments(sc, n)
        off_mse = lambda b: float(np.nanmean(((b[:n] - tgt) / tgt) ** 2))  # noqa: E731
        nseeds = len(tw_off)
        print("%s: window 0-%.2f s%s; NEURON seed 0 vs twin %d seeds (mean [min, max]; NEURON's rank among them)"
              % (sid, T, ", low drive %g nA" % a.low if any(v == "low" for _, v in sc.drive) else "", nseeds))
        for c in ctrls:
            nm = measures(nr[c][0][:n], nr[c][1][:n], nr[c][2][:n], tgt, off_mse(nr_off[0]), segs)
            tm = [measures(b[:n], am[:n], z[:n], tgt, off_mse(tw_off[k][0]), segs) for k, (b, am, z) in enumerate(tw[c])]
            for key in nm:
                if c == "off" and not key.startswith("beta "):
                    continue
                v = np.array([m[key] for m in tm])
                rank = int(np.sum(v < nm[key]))
                rows.append(dict(scenario=sid, window_s=T, controller=c, measure=key, neuron=nm[key],
                                 twin_mean=float(v.mean()), twin_min=float(v.min()), twin_max=float(v.max()),
                                 rank=rank, n=len(v)))
                print("  %-12s %-18s NEURON %9.4g   twin %9.4g [%9.4g, %9.4g]   rank %d/%d" % (
                    c, key, nm[key], v.mean(), v.min(), v.max(), rank, len(v)))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(low_nA=a.low, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
