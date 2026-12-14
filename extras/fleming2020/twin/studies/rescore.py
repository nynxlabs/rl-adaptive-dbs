# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Exploratory re-score of the Table 2 float64 runs, no simulation (CPU, seconds).

    twin/.venv/bin/python -I twin/studies/rescore.py --root <paper-only selftuning checkout>
        --out twin/runs/table2-f64/table2 [--unseal twin/runs/verdict-c/f64.json]
        [--json DIR/rescore.json] > DIR/rescore.txt

Reads the stored chunks ``OUT/seeds*/table.npz`` and re-scores every copy in four ways, plus three
side analyses: the per-seed DBS-off runs, the "required off MSE" each controller would need to hit
the paper's printed MSE %, and scenario 3's share of periods at the 3 mA bound with its pulse power
at the actual and at a held 0.5 kOhm electrode impedance. Nothing is simulated and nothing under
the chunks is written.

This is an exploratory re-score of the paper-only first pass. It changes none of its recorded
numbers: ``selftuning.py summary``, ``table2.txt``, ``table2.json`` and ``vs-neuron`` are read,
never rewritten, and the item 1 check compares the re-score's signed relative variant with them.

Variants, each a percent of the same seed's DBS-off run (scored against the copy's own scenario
target, as ``score()`` does), over every 20 ms step of 130 s, then mean and sample sd over seeds:

- ``relative_signed``: e = (beta - target) / target, MSE of e. The paper's measure and ``score()``'s.
- ``relative_rectified``: e = max(e, 0) (half-wave rectified: only the overshoot above target
  counts), in the numerator and in the DBS-off denominator.
- ``absolute_signed``: e = beta - target in uV (no division by target), MSE, numerator and
  denominator.
- ``absolute_rectified``: e = max(beta - target, 0) in uV, numerator and denominator.

Scenario 3 has no DBS-off run of its own; its denominator is scenario 1's off run scored against
scenario 3's target (``OFF_FROM``), as in ``score()``. A target segment is a run of periods whose
``target_at`` is constant; the per-seed DBS-off table reports the beta ARV mean and RMS (uV) over
each full segment.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import selftuning as st  # noqa: E402  (``-I`` keeps the script directory off sys.path)

VARIANTS = ("relative_signed", "relative_rectified", "absolute_signed", "absolute_rectified")
CTRL_ORDER = ("off", "self_tuning", "p7", "p10", "p26", "p40")
PAPER_NAME = {"off": "DBS off", "self_tuning": "self-tuning", "p7": "P7", "p10": "P10",
              "p26": "P26", "p40": "P40"}
# Paper Table 2, printed MSE % of off, keyed by the npz labels (scenario, controller).
PAPER_MSE = {("s1", "self_tuning"): 7.9, ("s1", "p7"): 20.6, ("s1", "p10"): 14.9, ("s1", "p26"): 18.9,
             ("s2", "self_tuning"): 8.6, ("s2", "p10"): 26.6, ("s2", "p40"): 5.0,
             ("s3", "self_tuning"): 6.5, ("s3", "p10"): 23.0, ("s3", "p40"): 4.0}
# Paper Table 2 scenario 3 pulse power (uW).
PAPER_POWER_S3 = {"self_tuning": 11.2, "p10": 6.2, "p40": 27.7}
BOUND_MA = 3.0
Z_HELD_KOHM = 0.5          # the electrode impedance mu is defined against: mu = amp * z / 0.5
BOUND_TOL = 1e-6
ROW_RE = re.compile(r"^(s\d)\s+(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+\[\s*([\d.]+),\s*([\d.]+)\]"
                    r"\s+([\d.]+)\s+\[")


def load_fs(root):
    """The scenarios from the paper-only checkout, imported as ``score()`` imports them."""
    sys.path.insert(0, st.paper_only_root(root))
    from adapters.scenarios import fleming2020_selftuning as fs
    return fs


def load_copies(out):
    """One record per stored copy: key (scenario, low, controller, seed), beta (uV), amp (mA), z (kOhm)."""
    paths = sorted(glob.glob(os.path.join(out, "seeds*", "table.npz")))
    if not paths:
        raise SystemExit("no table.npz under %s" % out)
    recs = []
    for path in paths:
        with np.load(path) as z:
            beta, amp, zk, mu = z["beta_end"] * 1000.0, z["amp"], z["z"], z["mu"]
            for i, label in enumerate(z["labels"]):
                recs.append(dict(key=st.parse_label(label), beta=beta[i], amp=amp[i], z=zk[i],
                                 mu_stored=mu[i], chunk=os.path.basename(os.path.dirname(path))))
    return recs


def target_table(fs, n):
    t_end = (np.arange(n) + 1) * st.PERIOD_S
    return {sid: np.array([fs.SCENARIOS[sid].target_at(t) for t in t_end]) for sid in ("s1", "s2", "s3")}


def segments(tgt):
    """(first period, end period, target) for each run of periods with a constant target."""
    cuts = np.flatnonzero(np.diff(tgt) != 0) + 1
    edges = [0] + [int(c) for c in cuts] + [tgt.size]
    return [(a, b, float(tgt[a])) for a, b in zip(edges[:-1], edges[1:])]


def variants(beta, tgt):
    """The four MSEs (numerators or denominators), written as ``score()`` writes its relative one."""
    e = (beta - tgt) / tgt
    d = beta - tgt
    return {"relative_signed": float(np.mean(e ** 2)),
            "relative_rectified": float(np.mean(np.maximum(e, 0.0) ** 2)),
            "absolute_signed": float(np.mean(d ** 2)),
            "absolute_rectified": float(np.mean(np.maximum(d, 0.0) ** 2))}


def power_uw(amp, zk):
    """Pulse power, ``score()``'s formula: mean over periods of Z I^2 f PW (uW)."""
    return float(np.mean(np.where(amp > 0, zk * amp ** 2 * 1e3 * st.FREQ_HZ * st.PW_MS * 1e-3, 0.0)))


def stat(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()), (float(xs.std(ddof=1)) if xs.size > 1 else 0.0)


def low_key(low):
    return -1.0 if low is None else float(low)


def low_str(low):
    return "-" if low is None else "%.4f" % low


def group_order(key):
    sid, low, c = key
    return (sid, low, CTRL_ORDER.index(c))


def check_against_reference(rows, score_rows, ref_path):
    """Item 1: the re-score vs ``score()`` per copy, and vs table2.txt's printed group lines."""
    mine = {(r["scenario"], low_key(r["low_nA"]), r["controller"], r["seed"]): r for r in rows}
    max_pct = max_rel = max_pow = 0.0
    for s in score_rows:
        k = (s["scenario"], low_key(s["low_nA"]), s["controller"], s["seed"])
        m = mine[k]
        max_pct = max(max_pct, abs(m["relative_signed"] - s["mse_pct"]))
        max_rel = max(max_rel, abs(m["num_relative_signed"] - s["mse_rel_signed"]))
        max_pow = max(max_pow, abs(m["power_uW"] - s["power_uW"]))
    ref = {}
    with open(ref_path) as fh:
        for line in fh:
            g = ROW_RE.match(line.strip())
            if g:
                sid, low, c, n, mean, sd, lo, hi, pw = g.groups()
                ref[(sid, -1.0 if low == "-" else float(low), c)] = dict(
                    n=int(n), mean=mean, sd=sd, lo=lo, hi=hi, power=pw)
    bad = []
    groups = sorted({(r["scenario"], low_key(r["low_nA"]), r["controller"]) for r in rows})
    for key in groups:
        sel = [r for r in rows if (r["scenario"], low_key(r["low_nA"]), r["controller"]) == key]
        p = np.array([r["relative_signed"] for r in sel])
        w = np.array([r["power_uW"] for r in sel])
        want = ref.get(key)
        if want is None:
            bad.append("%s %s %s: not in %s" % (key[0], low_str(None if key[1] < 0 else key[1]), key[2], ref_path))
            continue
        got = dict(n=len(sel), mean="%.1f" % p.mean(), sd="%.1f" % (p.std(ddof=1) if len(p) > 1 else 0.0),
                   lo="%.1f" % p.min(), hi="%.1f" % p.max(), power="%.2f" % w.mean())
        diffs = [f for f in ("n", "mean", "sd", "lo", "hi", "power") if str(got[f]) != str(want[f])]
        if diffs:
            bad.append("%s %s %s: %s differ (mine %s, table2.txt %s)" % (
                key[0], low_str(None if key[1] < 0 else key[1]), key[2], ",".join(diffs),
                {f: got[f] for f in diffs}, {f: want[f] for f in diffs}))
    return dict(groups_checked=len(groups), groups_in_reference=len(ref), mismatches=bad,
                max_abs_diff_pct_vs_score=max_pct, max_abs_diff_rel_signed_vs_score=max_rel,
                max_abs_diff_power_vs_score=max_pow)


def main():
    ap = argparse.ArgumentParser(description="Exploratory re-score of the Table 2 float64 runs (no simulation).")
    ap.add_argument("--root", required=True, help="the paper-only selftuning checkout (scenarios come from it)")
    ap.add_argument("--out", required=True, help="the chunk folder: OUT/seeds*/table.npz")
    ap.add_argument("--json", help="also write the re-score as JSON to this path")
    ap.add_argument("--unseal", help="a step (c) verdict json (stats.py compare --json) that unseals a sealed OUT")
    ap.add_argument("--reference", help="table2.txt to check item 1 against (default: OUT/../scores/table2.txt)")
    a = ap.parse_args()
    st.check_unsealed(a.out, a.unseal)
    ref_path = a.reference or os.path.join(os.path.dirname(os.path.abspath(a.out)), "scores", "table2.txt")

    fs = load_fs(a.root)
    recs = load_copies(a.out)
    by_key = {r["key"]: r for r in recs}
    ns = {r["beta"].size for r in recs}
    if len(ns) != 1:
        raise SystemExit("chunks disagree on the period count: %s" % sorted(ns))
    n = ns.pop()
    tgt = target_table(fs, n)
    off_keys = [r["key"] for r in recs if r["key"][2] == "off"]
    seeds = sorted({r["key"][3] for r in recs})

    def off_of(key):
        """The DBS-off copy that ``score()`` divides by: the copy's own scenario, else OFF_FROM's."""
        sid, low, c, seed = key
        src = sid if any(k[0] == sid for k in off_keys) else st.OFF_FROM.get(sid)
        cands = [k for k in off_keys if k[0] == src and k[3] == seed and (k[1] == low or k[1] is None)]
        if len(cands) != 1:
            raise SystemExit("no unique DBS-off copy for %s (found %d)" % (key, len(cands)))
        return by_key[cands[0]]

    # label set, printed first so the mapping is visible
    print("== labels ==")
    print("chunks: %s; %d copies; %d seeds (%s); %d periods of %g s" % (
        ", ".join(sorted({r["chunk"] for r in recs})), len(recs), len(seeds),
        "%d..%d" % (seeds[0], seeds[-1]), n, st.PERIOD_S * n))
    print("scenario/controller/low copies: " + "; ".join(
        "%s/%s/%s x%d" % (k[0], low_str(k[1]), k[2], sum(1 for r in recs if r["key"][:3] == k))
        for k in sorted({r["key"][:3] for r in recs}, key=lambda k: (k[0], low_key(k[1]), CTRL_ORDER.index(k[2])))))
    print("npz label -> paper: " + ", ".join("%s -> %s" % (c, PAPER_NAME[c]) for c in CTRL_ORDER if
                                            any(r["key"][2] == c for r in recs)))
    print("sealed: %s" % ("yes, unsealed by %s" % a.unseal if os.path.exists(os.path.join(a.out, st.SEAL))
                          else "no SEALED file"))
    print()

    rows = []
    for r in recs:
        sid, low, c, seed = r["key"]
        o = off_of(r["key"])
        t = tgt[sid]
        v, d = variants(r["beta"], t), variants(o["beta"], t)
        row = dict(scenario=sid, low_nA=low, controller=c, seed=seed,
                   num_relative_signed=v["relative_signed"], off_relative_signed=d["relative_signed"],
                   power_uW=power_uw(r["amp"], r["z"]))
        for name in VARIANTS:
            row[name] = 100.0 * v[name] / d[name]
        rows.append(row)

    print("== 1-4. MSE % of the same seed's DBS-off run: mean (sd) over seeds ==")
    print("%-4s %-7s %-12s %3s  %-17s %-17s %-17s %-17s" % (
        "scen", "low nA", "controller", "n", "rel signed (1)", "rel rectified (2)", "abs signed (3)",
        "abs rectified (3)"))
    for key in sorted({(r["scenario"], low_key(r["low_nA"]), r["controller"]) for r in rows}, key=group_order):
        sel = [r for r in rows if (r["scenario"], low_key(r["low_nA"]), r["controller"]) == key]
        cells = ["%7.1f (%4.1f)" % stat([r[v] for r in sel]) for v in VARIANTS]
        print("%-4s %-7s %-12s %3d  %-17s %-17s %-17s %-17s" % (
            key[0], low_str(None if key[1] < 0 else key[1]), key[2], len(sel), *cells))
    print()

    print("== item 1: re-score vs selftuning.score() and table2.txt (signed relative) ==")
    chk = check_against_reference(rows, st.score(a.root, a.out), ref_path)
    print("groups checked %d, in table2.txt %d; max |diff| per copy vs score(): MSE %% %.3g, "
          "rel MSE %.3g, power %.3g uW" % (chk["groups_checked"], chk["groups_in_reference"],
                                          chk["max_abs_diff_pct_vs_score"],
                                          chk["max_abs_diff_rel_signed_vs_score"],
                                          chk["max_abs_diff_power_vs_score"]))
    if chk["mismatches"]:
        print("item 1: DIFFERS from table2.txt:")
        for line in chk["mismatches"]:
            print("  " + line)
    else:
        print("item 1: matches table2.txt in every group (n, mean, sd, min, max to 0.1; power to 0.01)")
    print()

    print("== DBS-off runs per seed: signed relative MSE; beta ARV mean / RMS (uV) per target segment ==")
    off_detail = {}
    for sid in ("s1", "s2"):
        offs = sorted([r for r in recs if r["key"][0] == sid and r["key"][2] == "off"], key=lambda r: r["key"][3])
        segs = segments(tgt[sid])
        print("%s off (%d segments): %s" % (sid, len(segs), "; ".join(
            "seg%d [%g, %g) s target %g uV" % (i + 1, a_ * st.PERIOD_S, b_ * st.PERIOD_S, tv)
            for i, (a_, b_, tv) in enumerate(segs))))
        head = "seed  MSE sig rel  " + "  ".join("seg%d mean  seg%d rms" % (i + 1, i + 1) for i in range(len(segs)))
        print(head)
        per_seed = []
        for r in offs:
            mse = variants(r["beta"], tgt[sid])["relative_signed"]
            seg_vals = []
            for a_, b_, _ in segs:
                x = r["beta"][a_:b_]
                seg_vals.append((float(x.mean()), float(np.sqrt(np.mean(x ** 2)))))
            per_seed.append((r["key"][3], mse, seg_vals))
            print("%4d  %11.4f  " % (r["key"][3], mse) + "  ".join(
                "%9.3f %9.3f" % sv for sv in seg_vals))
        mse_all = np.array([p[1] for p in per_seed])
        summ = ["%9.3f %9.3f" % (np.mean([p[2][i][0] for p in per_seed]), np.mean([p[2][i][1] for p in per_seed]))
                for i in range(len(segs))]
        print("mean  %11.4f  " % mse_all.mean() + "  ".join(summ))
        print("sd    %11.4f  " % (mse_all.std(ddof=1)) + "  ".join(
            "%9.3f %9.3f" % (np.std([p[2][i][0] for p in per_seed], ddof=1),
                             np.std([p[2][i][1] for p in per_seed], ddof=1)) for i in range(len(segs))))
        off_detail[sid] = dict(segments=[dict(start_s=a_ * st.PERIOD_S, end_s=b_ * st.PERIOD_S, target_uV=tv)
                                         for a_, b_, tv in segs],
                               per_seed=[dict(seed=p[0], mse_rel_signed=p[1],
                                              seg_mean_uV=[x[0] for x in p[2]], seg_rms_uV=[x[1] for x in p[2]])
                                         for p in per_seed])
    print()

    print("== 5. required off MSE: controller numerator (signed relative, mean over seeds) / (paper % / 100) ==")
    print("%-4s %-12s %8s %9s %12s %14s %15s %12s" % (
        "scen", "controller", "paper %", "twin %", "numerator", "required off", "twin off MSE", "required/twin"))
    required = []
    for (sid, c), paper in sorted(PAPER_MSE.items(), key=lambda kv: (kv[0][0], CTRL_ORDER.index(kv[0][1]))):
        sel = [r for r in rows if r["scenario"] == sid and r["controller"] == c]
        num = stat([r["num_relative_signed"] for r in sel])[0]
        off_mse = stat([r["off_relative_signed"] for r in sel])[0]
        twin_pct = stat([r["relative_signed"] for r in sel])[0]
        req = num / (paper / 100.0)
        required.append(dict(scenario=sid, controller=c, paper_pct=paper, twin_pct_mean=twin_pct,
                             numerator_mean=num, required_off_mse=req, twin_off_mse_mean=off_mse,
                             required_over_twin=req / off_mse))
        print("%-4s %-12s %8.1f %9.1f %12.4f %14.4f %15.4f %12.3f" % (
            sid, c, paper, twin_pct, num, req, off_mse, req / off_mse))
    print()

    print("== 6. scenario 3: periods at the 3 mA bound, and pulse power (uW) ==")
    s3 = [r for r in recs if r["key"][0] == "s3"]
    mu_gap = 0.0
    bound = {}
    for r in s3:
        mu = r["amp"] * r["z"] / Z_HELD_KOHM
        mu_gap = max(mu_gap, float(np.max(np.abs(mu - r["mu_stored"]))))
        a05 = np.minimum(mu, BOUND_MA)
        p05 = float(np.mean(np.where(r["amp"] > 0, Z_HELD_KOHM * a05 ** 2 * 1e3 * st.FREQ_HZ * st.PW_MS * 1e-3, 0.0)))
        bound.setdefault(r["key"][2], []).append(dict(
            seed=r["key"][3], frac_at_bound=float(np.mean(mu >= BOUND_MA - BOUND_TOL)),
            power_at_0p5_uW=p05, power_actual_uW=power_uw(r["amp"], r["z"])))
    print("%-12s %-22s %-22s %-22s %-10s" % ("controller", "frac at 3 mA (mean sd)", "uW @ z=0.5 (mean sd)",
                                          "uW @ actual z (mean sd)", "paper uW"))
    s3_rows = []
    for c in ("self_tuning", "p10", "p40"):
        vals = bound[c]
        fb, pa, pact = [stat([v[k] for v in vals]) for k in ("frac_at_bound", "power_at_0p5_uW", "power_actual_uW")]
        s3_rows.append(dict(controller=c, frac_at_bound_mean=fb[0], frac_at_bound_sd=fb[1],
                            power_at_0p5_uW_mean=pa[0], power_at_0p5_uW_sd=pa[1],
                            power_actual_uW_mean=pact[0], power_actual_uW_sd=pact[1],
                            paper_power_uW=PAPER_POWER_S3[c], per_seed=vals))
        print("%-12s %-22s %-22s %-22s %-10.1f" % (c, "%.4f (%.4f)" % fb, "%.2f (%.2f)" % pa,
                                                  "%.2f (%.2f)" % pact, PAPER_POWER_S3[c]))
    print("check: max |mu_stored - amp*z/0.5| over s3 copies = %.3g mA (mu = amp*z/0.5 as defined)" % mu_gap)
    print()

    result = dict(root=os.path.abspath(a.root), out=os.path.abspath(a.out), unseal=a.unseal,
                  seeds=seeds, periods=n, rows=rows, item1=chk, off_runs=off_detail,
                  required_off_mse=required, s3=s3_rows, s3_mu_stored_max_gap_mA=mu_gap)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
