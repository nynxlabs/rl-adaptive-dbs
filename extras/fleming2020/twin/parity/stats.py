# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Parity step (c): statistics over seeds, twin vs NEURON, judged by the bounds PARITY.md pre-registers.

    twin/.venv/bin/python twin/parity/stats.py twin --out DIR [--dtype f64|f32] [--seeds 16] [--indep]
    twin/.venv/bin/python twin/parity/stats.py compare --twin DIR --neuron DIR [--json out]

``twin`` runs the design of PARITY.md: steady states for keys 0..4 (6 s from t = 0), then per seed s an
OL run (Constant 2.5 mA) and a CL run (the script's PI) from ss(s mod 5), 3.52 s, sharing the seed's
noise, all copies at once. ``--indep`` adds 16 seeds with their own steady states (the twin-only check).
``compare`` computes the metrics from the twin's npz and NEURON's ``dbs.npz`` files and prints the verdicts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

SS_MS = 6000.0
RUNTIME_MS = 3520.0
FS = 2000.0
POPS = ("ctx_soma", "int", "stn", "gpe", "gpi", "thal")
WIN = {"OFF": (0.9, 1.9), "OL": (2.42, 3.42), "CL": (2.42, 3.42)}
SETPOINT = 1.0414e-04


def controllers(kind, n):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), ".upstream"))
    import Controllers as C  # the authors' Controllers.py (imports only math)
    if kind == "ol":
        return [C.Constant_Controller(SetPoint=SETPOINT, MinValue=0.0, MaxValue=3.0, ConstantValue=2.5, Ts=0.02) for _ in range(n)]
    return [C.standard_PID_Controller(SetPoint=SETPOINT, Kp=0.23, Ti=0.2, Td=0, Ts=0.02, MinValue=0.0, MaxValue=3.0)
            for _ in range(n)]


# -- the twin's runs -------------------------------------------------------------------------------
def run_twin(out, dtype_name, nseeds, indep):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network
    dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
    topo = network.load()
    t0 = time.time()
    # steady states: 5 shared keys (+ nseeds independent ones)
    ss_seeds = [1000 + k for k in range(5)] + ([2000 + s for s in range(nseeds)] if indep else [])
    ss = batch.Twin(batch.seed_keys(ss_seeds), dtype, topo=topo)
    ss.advance_to(int(round(SS_MS / network.DT)))
    print("steady states: %d copies, %.0f s wall" % (ss.B, time.time() - t0), flush=True)
    # copies: OL then CL per seed, the seed's noise shared by its two runs
    idx, keys, labels = [], [], []
    for group, base, first in (("shared", 0, 0), ("indep", 5, 0)):
        if group == "indep" and not indep:
            continue
        for s in range(nseeds):
            src = s % 5 if group == "shared" else base + s
            for kind in ("ol", "cl"):
                idx.append(src)
                keys.append(jax.random.fold_in(jax.random.PRNGKey(s), 7 if group == "shared" else 8))
                labels.append((group, s, kind))
    tw = batch.copies(ss, idx, jnp.stack(keys))
    del ss
    loop = batch.ClosedLoop(tw, SS_MS, keep_all=True)  # the metrics need the whole LFP and spike record
    ctrls = []
    for g, s, kind in labels:
        ctrls.append(controllers(kind, 1)[0])
    obs = loop.start()
    ncalls = len(np.arange(SS_MS + 2020.0, SS_MS + RUNTIME_MS + 0.01, 20.0))
    betas, amps = [], []
    for k in range(ncalls):
        t_ms = SS_MS + 2020.0 + 20.0 * k - network.DT
        a = np.array([c.update(state_value=float(b), current_time=t_ms) for c, b in zip(ctrls, obs["beta"])])
        betas.append(obs["beta"]); amps.append(a)
        if k + 1 < ncalls:
            obs = loop.step(a)
    wall = time.time() - t0
    j_ss = int(round(SS_MS / network.DT)) // batch.LFP_EVERY
    j_end = max(tw.lfp)
    lfp = tw.lfp_series(j_ss + 1, j_end + 1)  # plain samples d[1 ..] after the steady state
    b0, b1 = j_ss, tw.n // batch.LFP_EVERY + 1
    spk = np.stack([tw.spk.get(j, np.zeros((tw.B, 6), np.int64)) for j in range(b0, b1)], axis=1)  # (B, bins, 6)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "twin.npz"), lfp=lfp, spk=spk.astype(np.int16), beta=np.array(betas).T,
                        amp=np.array(amps).T, labels=np.array(["%s/%d/%s" % l for l in labels]),
                        meta=json.dumps({"dtype": dtype_name, "nseeds": nseeds, "indep": indep, "wall_s": wall,
                                         "kernel": tw.kernel}))
    print("done: %d copies, %.0f s wall" % (tw.B, wall), flush=True)


# -- metrics ---------------------------------------------------------------------------------------
def plain_from_script_stream(x):
    """The script's STN_LFP stream -> d[0 ..] (d[0] the placeholder), checking each padding copy."""
    x = np.asarray(x, float)
    pads = np.arange(4040, x.size, 41)
    assert np.all(x[pads] == x[pads - 1]), "padding copies not where expected"
    return np.delete(x, pads)


def beta_series(d):
    from scipy import signal
    from fleming_twin.batch import BETA_A, BETA_B
    return np.abs(signal.filtfilt(BETA_B, BETA_A, d[1:]))  # sample i (from 1) at 0.5 i ms


def metrics(d, spk_bins, beta_calls, amp_calls, cond):
    """d: plain LFP from d[0]; spk_bins: (bins, 6) counts per 0.5 ms bin from the steady state; per-call
    beta / amplitude (call k at 2.02 + 0.02 k s)."""
    w0, w1 = WIN[cond]
    i0, i1 = int(round(w0 * FS)), int(round(w1 * FS))
    out = {}
    rates = spk_bins[i0:i1].sum(axis=0) / 100.0 / (w1 - w0)
    out.update({"rate_" + p: float(r) for p, r in zip(POPS, rates)})
    out["B"] = float(beta_series(d)[i0 - 1:i1 - 1].mean())
    if cond != "OFF":
        k = np.arange(len(beta_calls))
        tk = 2.02 + 0.02 * k
        sel = (tk >= w0 - 1e-9) & (tk < w1 - 1e-9)
        out["B_ctrl"] = float(np.mean(beta_calls[sel]))
        if cond == "CL":  # A and P are pre-registered for the closed loop only (OL holds 2.5 mA)
            a = np.asarray(amp_calls)[sel]
            out["A"], out["P"] = float(a.mean()), float((a ** 2).mean())
        out["mse_rel"] = float(np.mean(((beta_calls[sel] - SETPOINT) / SETPOINT) ** 2))
    from scipy import signal
    f, p = signal.welch(d[1:][i0 - 1:i1 - 1], fs=FS, nperseg=int(0.5 * FS), noverlap=int(0.25 * FS), window="hann")
    out["beta_psd"] = float(p[(f >= 21) & (f <= 29)].mean())
    return out


def neuron_metrics(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    d = plain_from_script_stream(z["lfp"])
    nb = int(round(RUNTIME_MS * FS / 1000.0)) + 1
    bins = np.zeros((nb, 6), np.int64)
    for j, p in enumerate(POPS):
        t = z["spk_%s_t" % p] - SS_MS
        b = np.floor(t / 0.5 + 1e-9).astype(int)
        b = b[(b >= 0) & (b < nb)]
        np.add.at(bins[:, j], b, 1)
    # our emulation of the script's controller input (batch.script_stream_index) against its own values
    from fleming_twin.batch import beta_arv, script_stream_index
    beta = np.asarray(z["beta"])
    emu = np.array([beta_arv(d[script_stream_index(k)]) for k in range(len(beta))])
    meta["beta_emulation_max_rel"] = float(np.max(np.abs(emu - beta) / np.abs(beta)))
    return d, bins, beta, np.asarray(z["amp"]), meta


def welch_ci(a, b, level=0.90):
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1e9
    q = stats.t.ppf(0.5 + level / 2, df)
    diff = a.mean() - b.mean()
    return diff, diff - q * se, diff + q * se


def delta(metric, neuron_mean, off_b_mean):
    if metric.startswith("rate_"):
        return max(0.10 * abs(neuron_mean), 1.0)
    if metric in ("B", "B_ctrl"):
        return max(0.15 * abs(neuron_mean), 0.05 * off_b_mean)
    if metric == "A":
        return max(0.15 * abs(neuron_mean), 0.1)
    if metric == "P":
        return 0.25 * abs(neuron_mean)
    return None


def verdict(lo, hi, d):
    if -d <= lo and hi <= d:
        return "pass"
    if lo <= 0 <= hi:
        return "inconclusive"
    return "fail"


def twin_sets(twin_dir, group="shared", below=None):
    """Per-condition metric dicts of one group of a twin.npz (seeds < ``below`` only, when given)."""
    z = np.load(os.path.join(twin_dir, "twin.npz"))
    out = {"OFF": [], "OL": [], "CL": []}
    for i, l in enumerate(z["labels"]):
        g, s, kind = l.split("/")
        if g != group or (below is not None and int(s) >= below):
            continue
        d = np.concatenate([[0.0], z["lfp"][i]])
        spk = z["spk"][i].astype(np.int64)
        beta, amp = z["beta"][i], z["amp"][i]
        if kind == "ol":
            out["OFF"].append(metrics(d, spk, beta, amp, "OFF"))
            out["OL"].append(metrics(d, spk, beta, amp, "OL"))
        else:
            out["CL"].append(metrics(d, spk, beta, amp, "CL"))
    return out


def neuron_sets(neuron_dir, below=None):
    out = {"OFF": [], "OL": [], "CL": []}
    emu_worst = 0.0
    for path in sorted(glob.glob(os.path.join(neuron_dir, "*", "dbs.npz"))):
        kind, seed = os.path.basename(os.path.dirname(path)).split("-s")
        if below is not None and int(seed) >= below:
            continue
        d, bins, beta, amp, meta = neuron_metrics(path)
        emu_worst = max(emu_worst, meta["beta_emulation_max_rel"])
        if kind == "ol":
            out["OFF"].append(metrics(d, bins, beta, amp, "OFF"))
            out["OL"].append(metrics(d, bins, beta, amp, "OL"))
        else:
            out["CL"].append(metrics(d, bins, beta, amp, "CL"))
    print("beta ARV emulation vs the script's own values (NEURON runs): max rel diff %.2g" % emu_worst)
    return out


def judge(tw, ref, label, js=None, interim=False):
    """The pre-registered test of ``tw`` against the reference ``ref`` (NEURON, or another twin set).

    ``interim``: the one look PARITY.md allows after seeds 0-7. It can only stop the runs, on a clear
    failure (a primary metric's whole interval outside +-delta); it never declares a pass."""
    off_b = np.mean([m["B"] for m in ref["OFF"]]) if ref["OFF"] else np.nan
    rows = []
    for cond in ("OFF", "OL", "CL"):
        if not tw[cond] or not ref[cond]:
            continue
        for metric in tw[cond][0]:
            a = [m[metric] for m in tw[cond]]
            b = [m[metric] for m in ref[cond]]
            diff, lo, hi = welch_ci(a, b)
            dl = delta(metric, np.mean(b), off_b)
            rows.append(dict(cond=cond, metric=metric, n_twin=len(a), n_neuron=len(b), twin_mean=float(np.mean(a)),
                             neuron_mean=float(np.mean(b)), diff=float(diff), ci90=[float(lo), float(hi)],
                             delta=dl, verdict=verdict(lo, hi, dl) if dl is not None else "report"))
    for r in rows:
        print("%-4s %-14s twin %-11.4g ref %-11.4g diff %+.3g  CI90 [%+.3g, %+.3g]  delta %-9s %s" % (
            r["cond"], r["metric"], r["twin_mean"], r["neuron_mean"], r["diff"], r["ci90"][0], r["ci90"][1],
            "%.3g" % r["delta"] if r["delta"] is not None else "-", r["verdict"]))
    prim = [r for r in rows if r["verdict"] != "report"]
    overall = "pass" if prim and all(r["verdict"] == "pass" for r in prim) else (
        "fail" if any(r["verdict"] == "fail" for r in prim) else "inconclusive")
    if interim:
        clear = [r for r in prim if r["ci90"][0] > r["delta"] or r["ci90"][1] < -r["delta"]]
        for r in clear:
            print("clear failure: %s %s CI90 [%+.3g, %+.3g] outside +-%.3g" % (
                r["cond"], r["metric"], r["ci90"][0], r["ci90"][1], r["delta"]))
        overall = "stop" if clear else "continue"
        print("step (c) interim look %s: %s (no pass is declared at the interim look)" % (label, overall))
    else:
        print("step (c) %s: %s" % (label, overall))
    if js:
        with open(js, "w") as fh:
            json.dump(dict(label=label, overall=overall, interim=interim, rows=rows), fh, indent=1)
    return overall, rows


def compare(twin_dir, neuron_dir, group="shared", js=None, below=None):
    tw, ref = twin_sets(twin_dir, group, below), neuron_sets(neuron_dir, below)
    n = min(len(tw["CL"]), len(ref["CL"]), len(tw["OL"]), len(ref["OL"]))
    label = "%s (%s) vs NEURON, %d seeds" % (group, os.path.basename(twin_dir.rstrip("/")), n)
    return judge(tw, ref, label, js, interim=below is not None and below < 16)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twin")
    t.add_argument("--out", required=True)
    t.add_argument("--dtype", default="f64")
    t.add_argument("--seeds", type=int, default=16)
    t.add_argument("--indep", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--twin", required=True)
    c.add_argument("--neuron", required=True)
    c.add_argument("--group", default="shared")
    c.add_argument("--json")
    c.add_argument("--interim-below", type=int, help="the interim look: seeds below this only (8), stop-on-clear-failure rule")
    r = sub.add_parser("compare-twin", help="one twin set against another (float32 vs float64, shared vs independent steady states)")
    r.add_argument("--twin", required=True)
    r.add_argument("--group", default="shared")
    r.add_argument("--ref", required=True)
    r.add_argument("--ref-group", default="shared")
    r.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "twin":
        run_twin(a.out, a.dtype, a.seeds, a.indep)
    elif a.cmd == "compare":
        compare(a.twin, a.neuron, a.group, a.json, a.interim_below)
    else:
        judge(twin_sets(a.twin, a.group), twin_sets(a.ref, a.ref_group), "%s %s vs %s %s" % (
            os.path.basename(a.twin.rstrip("/")), a.group, os.path.basename(a.ref.rstrip("/")), a.ref_group), a.json)


if __name__ == "__main__":
    main()
