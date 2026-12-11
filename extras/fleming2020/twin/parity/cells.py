# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Parity step (a): every cell type alone vs NEURON (``neuron_ref.py cells``).

    twin/.venv/bin/python twin/parity/cells.py runs/cells [--dbs-play interp|extrap] [--release state|cur]

Replays each NEURON case in the twin (float64, CPU) and prints, per recorded compartment, the
largest voltage difference over the run and whether the spike times match.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

from fleming_twin import cable, cells, synapse  # noqa: E402

DT = 0.01
BIAS = {"cortical": 0.245, "interneuron": 0.070, "stn": -0.125, "gpe": -0.009, "gpi": 0.006, "thalamic": 0.0}
THR = {"soma": 10.0, "middle_node": -10.0, "collateral": 10.0}


def played(times, sig, nsteps, mode):
    """Vector.play(continuous) value at t_n + dt/2 for every step n."""
    tq = (np.arange(nsteps) + 0.5) * DT
    if mode == "interp":
        return np.interp(tq, times, sig)
    # extrapolate from the last sample whose event has been delivered (time <= t_n + dt/2)
    k = np.searchsorted(times, tq + 1e-9, side="right") - 1
    k = np.clip(k, 1, len(times) - 1)
    t0, t1, x0, x1 = times[k - 1], times[k], sig[k - 1], sig[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        th = np.where(t1 > t0, (tq - t0) / (t1 - t0), 0.5)
    return x0 + th * (x1 - x0)


def spikes_from(v, thr):
    above = v > thr
    on = above & ~np.concatenate(([False], above[:-1]))
    return np.flatnonzero(on[:-1]) * DT  # NEURON checks v_n at the start of step n < N


def simulate(meta, data, dbs_play="interp", release_at="state", dtype=jnp.float64):
    """``dtype`` sets the state and current precision; event times stay float64, as in the network twin."""
    kind, tstop = meta["kind"], meta["tstop"]
    N = int(round(tstop / DT))
    tmid = (np.arange(N) + 0.5) * DT
    i_inj = np.full(N, BIAS[kind])
    for (t0, t1, amp) in meta["steps"]:
        i_inj += np.where((tmid >= t0) & (tmid < t1), amp, 0.0)
    if meta.get("gpe_dbs"):
        i_inj += played(data["sig_times"], data["sig"], N, dbs_play)
    ve = None
    if meta.get("dbs"):
        is_ = played(data["sig_times"], data["sig"], N, dbs_play)
        rx = np.asarray(meta["dbs"][1])
        ve = is_[:, None] * rx[None, :] * 1e6  # (N, 11) mV
    # per step: the arriving events' exact times (+inf: none) and weights
    K = 4
    ev = {r: (np.full((N, K), np.inf), np.zeros((N, K)), np.zeros(N, np.int32)) for r in ("AMPA", "GABAa")}
    for rec, w, times in meta["events"]:
        ta, wt, cnt = ev[rec]
        for T in times:
            n = int(round(T / DT))
            ta[n, cnt[n]], wt[n, cnt[n]] = T, w
            cnt[n] += 1
    tacc = np.zeros(N + 1)  # NEURON's accumulated t
    for k in range(N):
        tacc[k + 1] = (tacc[k] + 0.5 * DT) + 0.5 * DT
    cd = int(round(synapse.CDUR_MS / DT))
    if kind == "cortical":
        s0 = cable.init(-68.0, -68.0, 1, dtype)
        stepf = lambda s, i, gA, gG, ve_n: cable.step(s, i, gA, gG, ve_n, DT)
    else:
        init, f = {"interneuron": (cells.interneuron_init, cells.interneuron_step), "stn": (cells.stn_init, cells.stn_step),
                   "gpe": (cells.gp_init, cells.gp_step), "gpi": (cells.gp_init, cells.gp_step),
                   "thalamic": (cells.thalamic_init, cells.thalamic_step)}[kind]
        s0 = init(jnp.full((1,), -68.0, dtype))
        stepf = lambda s, i, gA, gG, ve_n: f(s, i, gA, gG, DT)
    sA, sG = synapse.init((1,), dtype), synapse.init((1,), dtype)
    xs = dict(n=jnp.arange(N), i=jnp.asarray(i_inj, dtype)[:, None], tA=jnp.asarray(ev["AMPA"][0])[:, None],
              wA=jnp.asarray(ev["AMPA"][1], dtype)[:, None], tG=jnp.asarray(ev["GABAa"][0])[:, None],
              wG=jnp.asarray(ev["GABAa"][1], dtype)[:, None], t0=jnp.asarray(tacc[:-1]), t1=jnp.asarray(tacc[1:]))
    if ve is not None:
        xs["ve"] = jnp.asarray(ve, dtype)[:, :, None]

    def body(carry, x):
        s, sA, sG = carry
        n = x["n"]
        sA = synapse.deliver(sA, n, x["tA"], x["wA"], cd)
        sG = synapse.deliver(sG, n, x["tG"], x["wG"], cd)
        if release_at == "cur":
            sA = synapse.release(sA, x["t0"] + 0.5 * DT, synapse.AMPA)
            sG = synapse.release(sG, x["t0"] + 0.5 * DT, synapse.GABAA)
        v_n = s["v"][0] if kind == "cortical" else s["v"]
        iA, iG = sA["R"] * (v_n - 0.0), sG["R"] * (v_n + 80.0)
        s = stepf(s, x["i"], sA["R"], sG["R"], x.get("ve"))
        if release_at == "state":
            sA = synapse.release(sA, x["t1"], synapse.AMPA)
            sG = synapse.release(sG, x["t1"], synapse.GABAA)
        v = s["v"][:, 0] if kind == "cortical" else s["v"]
        rec = dict(v=v, iA=iA, iG=iG)
        if "cai" in s:
            rec["cai"] = s["cai"]
        return (s, sA, sG), rec

    run = jax.jit(lambda c, xs: jax.lax.scan(body, c, xs))
    _, rec = run((s0, sA, sG), xs)
    v0 = s0["v"][:, 0] if kind == "cortical" else s0["v"]
    out = {"v": np.vstack([np.asarray(v0)[None], np.asarray(rec["v"])])}
    out["iA"] = np.concatenate(([0.0], np.asarray(rec["iA"]).ravel()))
    out["iG"] = np.concatenate(([0.0], np.asarray(rec["iG"]).ravel()))
    if "cai" in rec:
        out["cai"] = np.concatenate((np.asarray(s0["cai"]), np.asarray(rec["cai"]).ravel()))
    return out


def compare(path, **kw):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    data = {k: z[k] for k in z.files}
    tw = simulate(meta, data, **kw)
    kind = meta["kind"]
    g = cable.GEOM
    rows = []
    if kind == "cortical":
        idx = {"soma": g.soma, "ais": g.names.index("ais_2"), "middle_node": g.middle_node,
               "collateral": g.collateral_mid, "coll_0": int(g.collateral[0]), "coll_10": int(g.collateral[-1])}
        vkeys = [k for k in z.files if k not in ("meta", "t", "sig", "sig_times", "AMPA_i", "GABAa_i") and not k.startswith("spk_")]
        if len(vkeys) == g.n:  # record_all: every segment in section order
            idx = {k: i for i, k in enumerate(vkeys)}
        for k, i in idx.items():
            rows.append((k, float(np.max(np.abs(data[k] - tw["v"][:, i])))))
    else:
        rows.append(("soma", float(np.max(np.abs(data["soma"] - tw["v"][:, 0])))))
        if "cai" in data:
            rows.append(("cai(rel)", float(np.max(np.abs(data["cai"] - tw["cai"]) / np.abs(data["cai"]).max()))))
    # NEURON records the point process's i as assigned in the step that ends at the sample time
    rows.append(("AMPA_i", float(np.max(np.abs(data["AMPA_i"][1:] - tw["iA"][1:])))))
    rows.append(("GABAa_i", float(np.max(np.abs(data["GABAa_i"][1:] - tw["iG"][1:])))))
    spk = {}
    for src, thr in THR.items():
        key = "spk_" + src
        if key not in data:
            continue
        col = 0 if src == "soma" else (g.middle_node if src == "middle_node" else g.collateral_mid)
        mine = spikes_from(tw["v"][:, col], thr)
        ref = data[key]
        same = len(mine) == len(ref) and (len(ref) == 0 or np.max(np.abs(mine - ref)) < DT / 2)
        shift = float(np.max(np.abs(mine - ref))) if len(mine) == len(ref) and len(ref) else None
        spk[src] = (int(len(ref)), int(len(mine)), bool(same), shift)
    return meta, rows, spk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--dbs-play", default="interp", choices=["interp", "extrap"])
    ap.add_argument("--release", default="state", choices=["state", "cur"])
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--dtype", default="f64", choices=["f64", "f32"])
    a = ap.parse_args()
    dt = jnp.float64 if a.dtype == "f64" else jnp.float32
    report = {}
    for f in sorted(os.listdir(a.dir)):
        if not f.endswith(".npz") or (a.only and a.only not in f):
            continue
        meta, rows, spk = compare(os.path.join(a.dir, f), dbs_play=a.dbs_play, release_at=a.release, dtype=dt)
        worst = max(r[1] for r in rows if not r[0].endswith("_i") and r[0] != "cai(rel)")
        print("%-28s max|dv| %.3g mV  " % (f[:-4], worst) + "  ".join("%s %.2g" % r for r in rows) +
              "  spikes " + " ".join("%s %d/%d %s" % (k, a_, b_, ("ok" if s else "DIFF") + ("" if sh is None else " (max shift %.2g ms)" % sh))
                                    for k, (a_, b_, s, sh) in spk.items()))
        report[f[:-4]] = {"rows": rows, "spikes": {k: list(v) for k, v in spk.items()}}
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
