# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2 gap tests (twin/studies/README.md § Gap tests, pre-registered dec 15 2026).

    twin/.venv/bin/python -I twin/studies/gaptests.py rescore --root <paper-only selftuning checkout>
        --first twin/runs/table2-f64/table2 --unseal twin/runs/verdict-c/f64.json
        [--json DIR/rescore.json] > DIR/rescore.txt
    twin/.venv/bin/python -I twin/studies/gaptests.py reruns --root ... --first ... --unseal ...
        --out twin/runs/table2-f64-gaptests/reruns [--json DIR/reruns.json] > DIR/reruns.txt

``rescore`` (G1-G3) re-scores the stored first-pass copies under other readings of the measures;
``reruns`` (G4-G10) scores the variant chunks ``selftuning.py run --variants`` wrote, each copy
paired with the in-batch first-pass control copy of the same scenario, controller and seed
(amendment of dec 15 2026). Both apply the
pre-registered rule: a reading *matters* for a Table 2 number when the mean over seeds of
(variant - first pass) exceeds that number's first-pass seed sd (16 seeds, ``FIRST_SD``); it is
*closer to the paper* when |log(mean / paper)| is smaller. Every reading here is a sensitivity
record; none is adopted and nothing under the first-pass folders is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rescore as rs  # noqa: E402
import selftuning as st  # noqa: E402

FPW = st.FREQ_HZ * st.PW_MS * 1e-3           # duty cycle, 130 Hz x 60 us
UW = 1e3                                      # kOhm * mA^2 -> uW
CELLS = [("s1", "self_tuning"), ("s1", "p7"), ("s1", "p10"), ("s1", "p26"),
         ("s2", "self_tuning"), ("s2", "p10"), ("s2", "p40"),
         ("s3", "self_tuning"), ("s3", "p10"), ("s3", "p40")]
PAPER = {"mse": rs.PAPER_MSE,
         "power": {("s1", "self_tuning"): 11.0, ("s1", "p7"): 6.9, ("s1", "p10"): 9.3, ("s1", "p26"): 28.2,
                   ("s2", "self_tuning"): 17.9, ("s2", "p10"): 6.6, ("s2", "p40"): 34.8,
                   ("s3", "self_tuning"): 11.2, ("s3", "p10"): 6.2, ("s3", "p40"): 27.7}}
PAPER_S1_ST_TEXT = 17.9   # §3.2.2.1's 82.1 % reduction (ledger audit.s1_selftuning_mse)
# The pre-registered "matters" thresholds: first-pass seed sd, 16 seeds (scores/table2.json).
FIRST_SD = {"mse": {("s1", "self_tuning"): 0.89, ("s1", "p7"): 2.02, ("s1", "p10"): 2.04, ("s1", "p26"): 2.04,
                    ("s2", "self_tuning"): 1.19, ("s2", "p10"): 2.30, ("s2", "p40"): 1.03,
                    ("s3", "self_tuning"): 1.81, ("s3", "p10"): 2.23, ("s3", "p40"): 1.93},
            "power": {("s1", "self_tuning"): 0.227, ("s1", "p7"): 0.123, ("s1", "p10"): 0.105, ("s1", "p26"): 0.191,
                      ("s2", "self_tuning"): 0.279, ("s2", "p10"): 0.125, ("s2", "p40"): 0.135,
                      ("s3", "self_tuning"): 0.160, ("s3", "p10"): 0.108, ("s3", "p40"): 0.058}}
SHORT = {"self_tuning": "ST", "p7": "P7", "p10": "P10", "p26": "P26", "p40": "P40"}


def cell_name(c):
    return "%s %s" % (c[0], SHORT[c[1]])


# ---------------------------------------------------------------- measures


def rel_mse(beta, tgt, rectify=False):
    e = (beta - tgt) / tgt
    return float(np.mean((np.maximum(e, 0.0) if rectify else e) ** 2))


def power_readings(r, sid):
    """G1: each reading of (11) for one copy (uW). ``pulse`` is the first pass (score()'s)."""
    amp, z, mu = r["amp"], r["z"], r["mu_stored"]
    live = amp > 0
    pulse = np.where(live, z * amp ** 2 * UW * FPW, 0.0)
    out = {"pulse": float(pulse.mean()),
           "envelope": float(np.where(live, z * amp ** 2 * UW, 0.0).mean()),
           "biphasic": 2.0 * float(pulse.mean()),
           "mean_current_sq": float(z.mean() * amp.mean() ** 2 * UW * FPW)}
    if sid == "s3":
        out["s3_z_held_0p5"] = float(np.where(live, st_z0() * amp ** 2 * UW * FPW, 0.0).mean())
        out["s3_commanded_mu"] = float(np.where(mu > 0, z * mu ** 2 * UW * FPW, 0.0).mean())
    return out


def st_z0():
    return rs.Z_HELD_KOHM


def breakpoints(fs, sid, n):
    """Segment edges (period indices) at every change of the scenario's target, drive or impedance
    schedule (impedance: its first ramp point after 0)."""
    sc = fs.SCENARIOS[sid]
    times = {t for t, _ in sc.target_uV} | {t for t, _ in sc.drive}
    if len(sc.impedance_kohm) > 1:
        times |= {t for t, _ in sc.impedance_kohm[1:-1]}
    t_end = (np.arange(n) + 1) * st.PERIOD_S
    # period k is scored at t_end = (k+1) dt against target_at(t_end), so a change at time t starts with
    # the first period whose t_end >= t (rescore.segments' edges on the target schedule)
    cuts = sorted({int(np.searchsorted(t_end, t - 1e-9)) for t in times if t > 0})
    edges = [0] + [c for c in cuts if 0 < c < n] + [n]
    return list(zip(edges[:-1], edges[1:]))


# ---------------------------------------------------------------- the rule


def judge(kind, cell, fp_seed, var_seed, paper=None):
    """Pre-registered comparison of one reading against the first pass on one Table 2 number."""
    fp, var = np.asarray(fp_seed, float), np.asarray(var_seed, float)
    d = var - fp
    paper = PAPER[kind][cell] if paper is None else paper
    fm, vm = float(fp.mean()), float(var.mean())
    lf = abs(math.log(fm / paper)) if fm > 0 else math.inf
    lv = abs(math.log(vm / paper)) if vm > 0 else math.inf
    sd = FIRST_SD[kind][cell]
    return dict(kind=kind, cell=cell_name(cell), n=int(fp.size), paper=paper, first=fm, variant=vm,
                diff=float(d.mean()), diff_sd=float(d.std(ddof=1)) if d.size > 1 else 0.0, sd=sd,
                matters=bool(abs(d.mean()) > sd), closer=bool(lv < lf), log_first=lf, log_variant=lv)


def verdict(results):
    """The pre-registered verdict for one question. ``results``: {reading: [judge rows]} for the
    alternative readings (each judged against the first pass)."""
    moved = {r: [j for j in js if j["matters"]] for r, js in results.items()}
    if not any(moved.values()):
        return "settled by test: no reading matters", {}
    # numbers any reading moves; per number, the reading (first pass included) closest to the paper
    nums = sorted({(j["kind"], j["cell"]) for js in moved.values() for j in js})
    best = {}
    for kind, cell in nums:
        cands = {"first-pass": None}
        for r, js in results.items():
            for j in js:
                if (j["kind"], j["cell"]) == (kind, cell):
                    cands[r] = j["log_variant"]
                    cands["first-pass"] = j["log_first"]
        best[(kind, cell)] = min(cands, key=lambda r: cands[r])
    wins = defaultdict(int)
    for b in best.values():
        wins[b] += 1
    top, k = max(wins.items(), key=lambda kv: kv[1])
    ruled_out = [r for r, js in moved.items() if js and all(not j["closer"] for j in js)]
    tail = ("; ruled out (farther on every number it moves): %s" % ", ".join(ruled_out)) if ruled_out else ""
    if k == len(nums):
        return "settled by test: %s is closest to the paper on every number that matters (%d)%s" % (
            top, len(nums), tail), best
    if k > len(nums) / 2 or ruled_out:
        return "narrowed: %s closest on %d of %d numbers that matter%s" % (top, k, len(nums), tail), best
    return "authors only: no reading closest on more than half of %d numbers that matter (best %s, %d)" % (
        len(nums), top, k), best


def print_question(title, results, extra=None):
    print("== %s ==" % title)
    print("%-22s %-7s %-6s %3s %8s %9s %9s %8s %6s  %-7s %-6s" % (
        "reading", "number", "cell", "n", "paper", "first", "variant", "diff", "sd", "matters", "closer"))
    for r, js in results.items():
        for j in js:
            print("%-22s %-7s %-6s %3d %8.2f %9.2f %9.2f %+8.2f %6.2f  %-7s %-6s" % (
                r, j["kind"], j["cell"], j["n"], j["paper"], j["first"], j["variant"], j["diff"], j["sd"],
                "yes" if j["matters"] else "no", "yes" if j["closer"] else "no"))
    v, best = verdict(results)
    if extra:
        for line in extra:
            print(line)
    print("verdict: " + v)
    print()
    return dict(title=title, results=results, verdict=v,
                closest={"%s %s" % k: b for k, b in best.items()})


# ---------------------------------------------------------------- G1-G3: re-scores of the first pass


def load_copies(out):
    """rescore.load_copies plus the ARV each call read (``x1_in``, uV)."""
    recs = rs.load_copies(out)
    x1 = {}
    for path in sorted(glob.glob(os.path.join(out, "seeds*", "table.npz"))):
        with np.load(path) as z:  # each z[name] decompresses the whole array: read it once per chunk
            xs = z["x1_in"] * 1000.0
            for i, label in enumerate(z["labels"]):
                x1[st.parse_label(label)] = xs[i]
    for r in recs:
        r["x1_in"] = x1[r["key"]]
    return recs


def first_pass(a):
    st.check_unsealed(a.first, a.unseal)
    fs = rs.load_fs(a.root)
    recs = load_copies(a.first)
    n = {r["beta"].size for r in recs}
    if len(n) != 1:
        raise SystemExit("chunks disagree on the period count")
    n = n.pop()
    return fs, recs, n


def index(recs):
    return {(r["key"][0], r["key"][2], r["key"][3]): r for r in recs}


def off_for(by, sid, seed):
    return by[(st.OFF_FROM.get(sid, sid), "off", seed)]


def rescore(a):
    fs, recs, n = first_pass(a)
    by = index(recs)
    seeds = sorted({r["key"][3] for r in recs})
    tgt = rs.target_table(fs, n)
    t_start = np.arange(n) * st.PERIOD_S
    tgt_start = {sid: np.array([fs.SCENARIOS[sid].target_at(t) for t in t_start]) for sid in ("s1", "s2", "s3")}
    print("first pass: %s, %d copies, seeds %d-%d, %d periods; paper-only root %s" % (
        a.first, len(recs), seeds[0], seeds[-1], n, a.root))
    print("rule: matters = |mean paired diff| > first-pass seed sd (16 seeds); closer = smaller |log(mean/paper)|")
    print()
    out = {}

    # per seed, per cell: first-pass MSE % and power, re-derived (checked against score() below)
    fp_mse, fp_pow = {}, {}
    for c in CELLS:
        sid, ctrl = c
        fp_mse[c] = [100 * rel_mse(by[(sid, ctrl, s)]["beta"], tgt[sid]) / rel_mse(off_for(by, sid, s)["beta"], tgt[sid])
                     for s in seeds]
        fp_pow[c] = [power_readings(by[(sid, ctrl, s)], sid)["pulse"] for s in seeds]
    ref = {(r["scenario"], r["controller"], r["seed"]): r for r in st.score(a.root, a.first)}
    gap = max(max(abs(fp_mse[c][i] - ref[(c[0], c[1], s)]["mse_pct"]),
                  abs(fp_pow[c][i] - ref[(c[0], c[1], s)]["power_uW"])) for c in CELLS for i, s in enumerate(seeds))
    print("check: first pass re-derived vs selftuning.score(), max |diff| = %.3g" % gap)
    print()

    # G1 power
    res = defaultdict(list)
    for c in CELLS:
        per = [power_readings(by[(c[0], c[1], s)], c[0]) for s in seeds]
        for reading in per[0]:
            if reading != "pulse":
                res[reading].append(judge("power", c, fp_pow[c], [p[reading] for p in per]))
    out["G1"] = print_question("G1 power formula (first pass: pulse train, mean Z I^2 f PW)", dict(res))

    # G2 error form
    res = defaultdict(list)
    st_text = []
    for c in CELLS:
        sid, ctrl = c
        var = defaultdict(list)
        for s in seeds:
            r, o = by[(sid, ctrl, s)], off_for(by, sid, s)
            v, d = rs.variants(r["beta"], tgt[sid]), rs.variants(o["beta"], tgt[sid])
            for name in rs.VARIANTS[1:]:
                var[name].append(100 * v[name] / d[name])
            var["start_of_step"].append(100 * rel_mse(r["x1_in"], tgt_start[sid]) / rel_mse(o["x1_in"], tgt_start[sid]))
        for name, vals in var.items():
            res[name].append(judge("mse", c, fp_mse[c], vals))
            if c == ("s1", "self_tuning"):
                j = judge("mse", c, fp_mse[c], vals, paper=PAPER_S1_ST_TEXT)
                st_text.append("  s1 ST against the text's 17.9: %-18s %6.2f (closer than first pass %.2f: %s)" % (
                    name, j["variant"], j["first"], "yes" if j["closer"] else "no"))
    j = judge("mse", ("s1", "self_tuning"), fp_mse[("s1", "self_tuning")], fp_mse[("s1", "self_tuning")],
              paper=PAPER_S1_ST_TEXT)
    st_text.insert(0, "  s1 ST first pass %.2f: |log| to 7.9 = %.2f, to 17.9 = %.2f" % (
        j["first"], abs(math.log(j["first"] / 7.9)), j["log_first"]))
    out["G2"] = print_question("G2 error form in the MSE (first pass: relative signed, end-of-step ARV)",
                               dict(res), extra=st_text)

    # G3 DBS-off reference (signed relative error throughout)
    res = defaultdict(list)
    extra = []
    for c in CELLS:
        sid, ctrl = c
        num = [rel_mse(by[(sid, ctrl, s)]["beta"], tgt[sid]) for s in seeds]
        off = [rel_mse(off_for(by, sid, s)["beta"], tgt[sid]) for s in seeds]
        pooled = float(np.mean(off))
        res["pooled_off"].append(judge("mse", c, fp_mse[c], [100 * x / pooled for x in num]))
        segs = breakpoints(fs, sid, n)
        w = np.array([(b - a_) / n for a_, b in segs])
        per_seg = []
        for s in seeds:
            rb, ob = by[(sid, ctrl, s)]["beta"], off_for(by, sid, s)["beta"]
            per_seg.append(100 * float(sum(wi * rel_mse(rb[a_:b], tgt[sid][a_:b]) / rel_mse(ob[a_:b], tgt[sid][a_:b])
                                           for wi, (a_, b) in zip(w, segs))))
        res["per_segment"].append(judge("mse", c, fp_mse[c], per_seg))
        k0 = int(round(10.0 / st.PERIOD_S))
        both, off_only = [], []
        for s in seeds:
            rb, ob = by[(sid, ctrl, s)]["beta"], off_for(by, sid, s)["beta"]
            both.append(100 * rel_mse(rb[k0:], tgt[sid][k0:]) / rel_mse(ob[k0:], tgt[sid][k0:]))
            off_only.append(100 * rel_mse(rb, tgt[sid]) / rel_mse(ob[k0:], tgt[sid][k0:]))
        res["drop_0_10s_both"].append(judge("mse", c, fp_mse[c], both))
        res["drop_0_10s_off_only"].append(judge("mse", c, fp_mse[c], off_only))
        if sid == "s3":
            own = [rel_mse(by[("s1", "off", s)]["beta"], tgt["s1"]) for s in seeds]
            res["s3_over_s1_off_on_s1_targets"].append(judge("mse", c, fp_mse[c], [100 * x / y for x, y in zip(num, own)]))
        if sid in ("s1", "s2"):
            extra.append("  %s per-segment edges (s): %s" % (cell_name(c), ", ".join(
                "%g-%g" % (a_ * st.PERIOD_S, b * st.PERIOD_S) for a_, b in segs)))
    extra = sorted(set(extra))
    # what s1 P7/P10 would need from the off run: the off MSE that puts the twin's numerator on the paper
    for c in (("s1", "p7"), ("s1", "p10")):
        num = np.mean([rel_mse(by[(c[0], c[1], s)]["beta"], tgt[c[0]]) for s in seeds])
        off = np.mean([rel_mse(off_for(by, c[0], s)["beta"], tgt[c[0]]) for s in seeds])
        extra.append("  %s: the paper's %.1f %% needs an off MSE %.2fx ours (%.3f vs %.3f)" % (
            cell_name(c), PAPER["mse"][c], num / (PAPER["mse"][c] / 100) / off, num / (PAPER["mse"][c] / 100), off))
    extra.append("  s3's own DBS-off run would equal s1's by construction (no stimulation, same high drive, same "
                 "seed and steady state), so the first pass already is s3's own off run")
    out["G3"] = print_question("G3 DBS-off reference (first pass: same-seed whole run; s3 uses s1's off on s3's target)",
                               dict(res), extra=extra)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(first=a.first, root=os.path.abspath(a.root), seeds=seeds, check_max_diff=gap,
                           questions=out), fh, indent=1)


# ---------------------------------------------------------------- G4-G10: reruns


def load_variant_copies(out):
    """Variant chunks: {(variant, scenario, low, controller, seed): copy} from OUT/**/table.npz."""
    recs = {}
    for path in sorted(glob.glob(os.path.join(out, "**", "table.npz"), recursive=True)):
        with np.load(path) as z:
            # each z[name] decompresses the whole array, and a row of it keeps all of it alive: read each
            # array once per chunk (row lookups inside the loop made scoring quadratic in the batch size,
            # ~24 GB and over 30 min at 16 seeds)
            beta, amp, zk, mu, x1 = (z["beta_end"] * 1000.0, z["amp"], z["z"], z["mu"], z["x1_in"] * 1000.0)
            for i, label in enumerate(z["labels"]):
                v, key = st.parse_vlabel(label)
                recs[(v,) + key] = dict(beta=beta[i], amp=amp[i], z=zk[i], mu_stored=mu[i], x1_in=x1[i], chunk=path)
    return recs


QUESTION_OF = {"st_fullwave": "G4", "st_theta0_10": "G5", "st_theta0_40": "G5", "st_euler": "G6",
               "st_abs_error": "G7", "period_100ms": "G8", "period_100ms_mean": "G8",
               "s3_current_mode": "G9", "high_26pps": "G10", "s2_settle6": "G11"}
TITLES = {"G4": "G4 rectification in (9b) (first pass: half-wave)",
          "G5": "G5 theta(0) (first pass: 0)",
          "G6": "G6 theta integrator (first pass: exact)",
          "G7": "G7 the controller's error (first pass: relative)",
          "G8": "G8 controller timing (first pass: a call every 20 ms, newest ARV)",
          "G9": "G9 scenario 3 impedance (first pass: voltage control)",
          "G10": "G10 high drive (first pass: the authors' default bias, 0.245 nA)",
          "G11": "G11 scenario 2's settling at low drive before t = 0 (first pass: 2.02 s after a 6 s high-drive steady state)"}


DRIVE_KEYS = {"high_nA", "settle_s"}   # settings that change the drive or its timing, so the DBS-off run too


def chunk_variants(out, variants_files):
    """Every chunk's recorded variants ({name: set}) must match one of VARIANTS_FILES exactly: a chunk
    skipped on a rerun (its table.json exists) after a file changed would otherwise mix specs. One file
    per batch (G11's settling needs its own time axis, so its own batch)."""
    specs = []
    for f in variants_files:
        with open(f) as fh:
            specs.append({v["name"]: dict(v.get("set") or {}) for v in json.load(fh)})
    want = {k: v for sp in specs for k, v in sp.items()}
    if len(want) != sum(len(sp) for sp in specs):
        raise SystemExit("variant names repeat across %s" % ", ".join(variants_files))
    dtypes = {}
    for path in sorted(glob.glob(os.path.join(out, "**", "table.json"), recursive=True)):
        with open(path) as fh:
            meta = json.load(fh)
        dtypes.setdefault(meta.get("dtype"), []).append(os.path.relpath(path, out))
        got = {v["name"]: v["set"] for v in meta.get("variants", [])}
        if got not in specs:
            raise SystemExit("%s was run with variants matching none of %s (%s); rerun that chunk" % (
                path, ", ".join(variants_files), ", ".join(sorted(got))))
        print("chunk %s: twin %s, root %s" % (os.path.relpath(path, out), meta.get("twin_commit", "?")[:9],
                                            meta.get("root_commit", "?")[:9]))
    if len(dtypes) > 1:  # a variant is paired with its in-batch control, but one reading is one precision
        raise SystemExit("chunks under %s ran in several precisions (%s); score each set apart" % (
            out, "; ".join("%s: %s" % (d, ", ".join(p)) for d, p in sorted(dtypes.items(), key=str))))
    dtype = next(iter(dtypes), None)
    print("precision: %s" % dtype)
    return want, dtype


def reruns(a):
    """Each variant copy is paired with the in-batch first-pass control copy of the same scenario,
    controller and seed (same code, same batch; amendment of dec 15 2026, README § Gap tests). The
    stored first pass ran on the pre-speed-push code, so it enters only as a null flip: control vs
    stored, printed apart and never in a verdict."""
    fs, recs, n = first_pass(a)
    by = index(recs)
    tgt = rs.target_table(fs, n)
    var = load_variant_copies(a.out)
    if not var:
        raise SystemExit("no variant chunks under %s" % a.out)
    sets, dtype = chunk_variants(a.out, a.variants)
    lows = {k[2] for k in var if k[2] is not None}
    if len(lows) > 1:
        raise SystemExit("variant chunks hold several low drive levels %s; reruns scores one" % sorted(lows))
    nv = {c["beta"].size for c in var.values()}
    print("variant copies: %d under %s; periods %s" % (len(var), a.out, sorted(nv)))
    nv = min(nv)
    if nv != n:
        print("NOTE: variant runs have %d periods, the first pass %d: both scored over the first %d" % (nv, n, nv))
    m = nv
    ctl = {(k[1], k[3], k[4]): c for k, c in var.items() if k[0] == st.FIRST_PASS}
    if not ctl:
        raise SystemExit("no in-batch first-pass control copies under %s" % a.out)

    def control(sid, ctrl, s, why):
        if (sid, ctrl, s) not in ctl:
            raise SystemExit("%s: no in-batch first-pass control for %s %s seed %d" % (why, sid, ctrl, s))
        return ctl[(sid, ctrl, s)]

    def mse(c, off, sid):
        t = tgt[sid][:m]
        return 100 * rel_mse(c["beta"][:m], t) / rel_mse(off["beta"][:m], t)

    def power(c):
        return float(np.where(c["amp"][:m] > 0, c["z"][:m] * c["amp"][:m] ** 2 * UW * FPW, 0).mean())

    # the null flip: the in-batch control against the stored first pass, same seeds
    null = []
    for c in CELLS:
        sid, ctrl = c
        seeds = sorted(s for (x, y, s) in ctl if (x, y) == c)
        if not seeds:
            continue
        src = st.OFF_FROM.get(sid, sid)
        cm = [mse(ctl[(sid, ctrl, s)], control(src, "off", s, "control"), sid) for s in seeds]
        sm = [mse(by[(sid, ctrl, s)], off_for(by, sid, s), sid) for s in seeds]
        null.append(judge("mse", c, sm, cm))
        null.append(judge("power", c, [power(by[(sid, ctrl, s)]) for s in seeds], [power(ctl[(sid, ctrl, s)]) for s in seeds]))
    print("== null flip: in-batch control (this code) vs the stored first pass (pre-speed-push code) ==")
    print("   'first' = stored, 'variant' = control; no verdict: chaos and code drift alone, the noise a flip sits in")
    for j in null:
        print("%-7s %-6s %3d %8.2f stored %9.2f control %9.2f diff %+8.2f (diff sd %.2f) sd %6.2f  %s" % (
            j["kind"], j["cell"], j["n"], j["paper"], j["first"], j["variant"], j["diff"], j["diff_sd"], j["sd"],
            "beyond sd" if j["matters"] else "within sd"))
    print()
    groups = defaultdict(lambda: defaultdict(list))
    for v in sorted({k[0] for k in var} - {st.FIRST_PASS}):
        seeds = sorted({k[4] for k in var if k[0] == v})
        drive = bool(DRIVE_KEYS & set(sets.get(v, {})))
        for c in CELLS:
            sid, ctrl = c
            have = [s for s in seeds if any(k[0] == v and k[1] == sid and k[3] == ctrl and k[4] == s for k in var)]
            if not have:
                continue
            src = st.OFF_FROM.get(sid, sid)

            def copy(s):
                return next(var[k] for k in var if k[0] == v and k[1] == sid and k[3] == ctrl and k[4] == s)

            def off_v(s):
                own = [k for k in var if k[0] == v and k[1] == src and k[3] == "off" and k[4] == s]
                if own:
                    return var[own[0]]
                if drive:
                    raise SystemExit("variant %s changes the drive but has no DBS-off run of its own (%s seed %d)" % (
                        v, src, s))
                return control(src, "off", s, v)   # the off run doesn't see controller settings

            fpm = [mse(control(sid, ctrl, s, v), control(src, "off", s, v), sid) for s in have]
            vm = [mse(copy(s), off_v(s), sid) for s in have]
            fpp = [power(control(sid, ctrl, s, v)) for s in have]
            vp = [power(copy(s)) for s in have]
            q = QUESTION_OF.get(v, "other")
            groups[q][v].append(judge("mse", c, fpm, vm))
            groups[q][v].append(judge("power", c, fpp, vp))
    out = {}
    for q in sorted(groups, key=lambda q: (len(q), q)):
        out[q] = print_question(TITLES.get(q, q) + " [paired by seed with the in-batch first-pass control]",
                                dict(groups[q]))
    # every copy's own numbers (the control included), for record imports: MSE % of its own DBS-off run
    # (the variant's own where it has one, else the in-batch control's), pulse power
    copies = []
    for (v, sid, low, ctrl, s), c in sorted(var.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3], kv[0][4])):
        if ctrl == "off":
            continue
        src = st.OFF_FROM.get(sid, sid)
        own = next((k for k in var if k[0] == v and k[1] == src and k[3] == "off" and k[4] == s), None)
        if own is None and (v != st.FIRST_PASS and DRIVE_KEYS & set(sets.get(v, {}))):
            raise SystemExit("variant %s changes the drive but has no DBS-off run of its own (%s seed %d)" % (v, src, s))
        off = var[own] if own else control(src, "off", s, v)
        copies.append(dict(variant=v, scenario=sid, low_nA=low, controller=ctrl, seed=s,
                           relative_signed=mse(c, off, sid), power_uW=power(c), chunk=c["chunk"]))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(out=a.out, first=a.first, dtype=dtype, seeds=sorted({k[4] for k in var}), periods=m, baseline="in-batch first-pass control",
                           null_flip=null, questions=out, copies=copies), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rescore", "reruns"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, help="the paper-only selftuning checkout")
        p.add_argument("--first", required=True, help="first-pass chunks: FIRST/seeds*/table.npz")
        p.add_argument("--unseal", help="step (c) verdict json that unseals a sealed FIRST")
        p.add_argument("--json")
        if name == "reruns":
            p.add_argument("--out", required=True, help="variant chunks (selftuning.py run --variants)")
            p.add_argument("--variants", nargs="+", default=[os.path.join(HERE, "gaptests_variants.json"),
                                                             os.path.join(HERE, "gaptests_settle.json")],
                           help="the variants files; every chunk must have been run with one of them")
    a = ap.parse_args()
    rescore(a) if a.cmd == "rescore" else reruns(a)


if __name__ == "__main__":
    main()
