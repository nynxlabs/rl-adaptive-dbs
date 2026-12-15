# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Parity step (b): the whole network vs NEURON from the same state with the same noise.

    twin/.venv/bin/python twin/parity/net.py <neuron net.npz> [--floor other.npz ...] [--cpu] [--json out]
        [--save traces.npz] [--tstop ms]

Replays a ``neuron_net.py net`` run in the twin (float64, float32 with ``--f32``, or ``--dtype f64+cableds``: the
double-single cable kernel, which implies ``--pallas``): NEURON's initial state, its SynNoise
draws and NoisyCurrentSource amplitudes, the authors' connections. Reports the divergence time
(first unmatched spike) against NEURON, and between NEURON runs (the chaos floor). ``--save`` keeps the
twin's own probe voltages, LFP and spikes, so two twin builds can be compared (``parity/twin_diff.py``);
``--tstop`` cuts the run short (a smoke test; the gate is the dump's full length).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "--cpu" in sys.argv:
    os.environ["JAX_PLATFORMS"] = "cpu"
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
from fleming_twin import cable, network as net, precision  # noqa: E402


def _spec(argv):
    """The precision from --f32 / --dtype SPEC: f64, f32 or f64+cableds (a replay has one dtype throughout)."""
    spec = "f32" if "--f32" in argv else "f64"
    for i, x in enumerate(argv):
        if x == "--dtype" and i + 1 < len(argv):
            spec = argv[i + 1]
        elif x.startswith("--dtype="):
            spec = x.split("=", 1)[1]
    p = precision.parse(spec)
    if len(set(p.dtypes)) != 1:
        raise SystemExit("net.py replays in one dtype: f64, f32 or f64+cableds, not %s" % p.name)
    return p


DT = 0.01
PREC = _spec(sys.argv)
KERNEL = "pallas" if "--pallas" in sys.argv or PREC.cable_ds else "xla"
DTYPE = PREC.base  # state and currents; event times stay float64
POPS = {"ctx_soma": "ctx_soma", "ctx_mid": "ctx_mid", "ctx_coll": "ctx_coll", "int": "int", "stn": "stn", "gpe": "gpe",
        "gpi": "gpi", "thal": "thal"}


def state_from_dump(z, B=1):
    st = net.init_state(B, DTYPE)
    ctx = dict(st["ctx"])
    for k in ("v", "m", "h", "n", "mk", "hk"):
        a = z["ctx_" + k].T  # (137, 100)
        if k != "v":  # mechanisms absent on some nodes (soma; K channels on myelin): keep the twin's value there
            a = np.where(np.isnan(a), np.asarray(ctx[k]), a)
        ctx[k] = jnp.asarray(a, DTYPE)
    for k in ("sm", "sh", "sn", "sp"):
        ctx[k] = jnp.asarray(z["ctx_" + k], DTYPE)
    st["ctx"] = ctx
    for pop, fields in (("int", "v m h n"), ("stn", "v m h n p q c d1 d2 a b r cai"), ("gpe", "v m h n p q r cai"),
                        ("gpi", "v m h n p q r cai"), ("thal", "v h r")):
        s = dict(st[pop])
        for f in fields.split():
            s[f] = jnp.asarray(z["%s_%s" % (pop, f)], DTYPE)[None, :]
        st[pop] = s
    # thalamic m_inf / p_inf: the INITIAL table values at the init voltage (-65 mV), as twin init computes them
    return st


def inputs(z, nsteps):
    meta = json.loads(str(z["meta"]))
    x = {}
    for key in ("ctx", "int"):
        amp, times = z["noise_%s_amp" % key], z["noise_%s_times" % key]
        assert np.allclose(times[:-1], np.arange(len(times) - 1)), "noise not every 1 ms from 0"
        m = np.arange(nsteps) // 100
        x[key + "_noise"] = amp[:, m].T[:, None, :]  # (n, 1, 100)
    sn = np.zeros((nsteps, 3, 1, 100))
    n0 = int(z["synnoise_n0"])
    for j, key in enumerate(("ctx", "int", "thal")):
        rec = z["synnoise_" + key]  # rec[:, k] = recorded at t_{n0+k} = current of step n0+k-1
        steps = n0 + np.arange(rec.shape[1]) - 1
        ok = steps < nsteps
        sn[steps[ok], j, 0, :] = rec[:, ok].T
    x["syn_noise"] = sn
    x["is_mid"] = np.zeros((nsteps, 1))
    x["gpe_dbs"] = np.zeros((nsteps, 1, 100))
    x["ctx_bias"] = np.full((nsteps, 1), net.BIAS_NA["ctx"])
    return x, meta


def run_twin(z, tstop=None):
    meta = json.loads(str(z["meta"]))
    tstop = tstop or meta["tstop"]
    nsteps = int(round(tstop / DT))
    topo = net.load()
    st = state_from_dump(z)
    x, _ = inputs(z, nsteps)
    cs = None
    if KERNEL == "pallas":
        import functools
        from fleming_twin import kernels
        cs = functools.partial(kernels.cable_step, cable_ds=PREC.cable_ds)
    step = net.make_step(topo, 1, PREC, record_spikes=True, probe=5, cable_step=cs)
    run = jax.jit(lambda s, xs: jax.lax.scan(step, s, xs))
    xs = jax.tree.map(lambda a: jnp.asarray(a, DTYPE), x)
    _, y = run(st, xs)
    return jax.tree.map(np.asarray, y), nsteps


def spikes_twin(y):
    out = {}
    for k, a in y["spk"].items():
        n, b, i = np.nonzero(a)
        out[k] = (n * DT, i)
    return out


def spikes_neuron(z):
    out = {}
    names = {"ctx_soma": "ctx_soma", "ctx_mid": "ctx_mid", "ctx_coll": "ctx_coll", "int": "int", "stn": "stn", "gpe": "gpe",
             "gpi": "gpi", "thal": "thal"}
    for k, nk in names.items():
        out[k] = (z["spk_%s_t" % nk], z["spk_%s_i" % nk])
    return out


def divergence(a, b, tol=0.05, tmax=np.inf):
    """Earliest spike in either raster with no partner (same population and neuron, |dt| <= tol)."""
    first = np.inf
    where = None
    for k in a:
        if k not in b:
            continue
        for (t1, i1), (t2, i2) in ((a[k], b[k]), (b[k], a[k])):
            for cell in np.unique(i1):
                s1 = np.sort(t1[i1 == cell])
                s2 = np.sort(t2[i2 == cell])
                for t in s1:
                    if t > tmax:
                        break
                    if s2.size == 0 or np.min(np.abs(s2 - t)) > tol:
                        if t < first:
                            first, where = t, (k, int(cell))
                        break
    return first, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neuron")
    ap.add_argument("--floor", nargs="*", default=[])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--pallas", action="store_true", help="the GPU cable kernel (float64 matches the XLA step to rounding)")
    ap.add_argument("--f32", action="store_true", help="run the twin in float32")
    ap.add_argument("--dtype", default=None, help="f64, f32 or f64+cableds (the double-single cable kernel; implies --pallas)")
    ap.add_argument("--json", default="")
    ap.add_argument("--save", default="", help="npz of the twin's probe voltages, LFP and spikes")
    ap.add_argument("--tstop", type=float, default=None, help="ms (default: the NEURON run's)")
    a = ap.parse_args()
    z = np.load(a.neuron)
    meta = json.loads(str(z["meta"]))
    # the twin's own initialisation must reproduce NEURON's
    tw0 = net.init_state(1, DTYPE)
    d0 = state_from_dump(z)
    init_diff = max(float(np.max(np.abs(np.asarray(tw0[p][f]) - np.asarray(d0[p][f]))))
                    for p in ("ctx", "int", "stn", "gpe", "gpi", "thal") for f in d0[p])
    y, nsteps = run_twin(z, a.tstop)
    if a.save:
        sp = {"spk_%s" % k: np.stack(np.nonzero(v[:, 0]), axis=1).astype(np.int32) for k, v in y["spk"].items()}
        np.savez_compressed(a.save, lfp=y["lfp"][:, 0], kernel=KERNEL, dtype=str(np.dtype(DTYPE)) if PREC.uniform is not None else PREC.name,
                            **{"v_" + k: v[:, 0] for k, v in y["v"].items()}, **sp)
    tn, nn = spikes_twin(y), spikes_neuron(z)
    tmax = nsteps * DT
    res = {"tstop_ms": tmax, "init_max_abs_diff": init_diff if meta["perturb_mv"] == 0 else None}
    if PREC.uniform is None:  # (the records of the uniform runs keep their old keys)
        res.update(precision=PREC.name, kernel=KERNEL)
    res["counts"] = {k: [int(len(nn[k][0])), int(len(tn[k][0]))] for k in nn}
    t_div, where = divergence(tn, nn, tmax=tmax - 1)
    res["t_div_twin_ms"] = None if np.isinf(t_div) else float(t_div)
    res["t_div_where"] = where
    # voltage traces until divergence
    vd = {}
    for k, nk in (("ctx_soma", "ctx"), ("ctx_coll", "ctxcoll"), ("int", "int"), ("stn", "stn"), ("gpe", "gpe"), ("gpi", "gpi"), ("thal", "thal")):
        ref = np.stack([z["v_%s_%d" % (nk, i)] for i in range(5)], axis=1)[1:nsteps + 1]
        mine = y["v"][k][:, 0, :]
        lim = int(min(nsteps, (t_div if np.isfinite(t_div) else tmax) / DT * 0.9))
        vd[k] = float(np.max(np.abs(ref[:lim] - mine[:lim])))
    res["max_abs_dv_before_div_mV"] = vd
    lfp_ref = (z["stn_ampa_i"] + z["stn_gabaa_i"]).T @ net.load().lfp_w
    k = np.arange(1, len(lfp_ref))
    k = k[50 * k - 1 < nsteps]
    lim = int((t_div if np.isfinite(t_div) else tmax) * 0.9 / 0.5)
    lfp_tw = y["lfp"][50 * k - 1, 0]
    res["lfp_max_rel_diff_before_div"] = float(np.max(np.abs(lfp_ref[k][:lim] - lfp_tw[:lim])) / np.max(np.abs(lfp_ref[k][:lim])))
    for f in a.floor:
        zf = np.load(f)
        mf = json.loads(str(zf["meta"]))
        td, w = divergence(spikes_neuron(zf), nn, tmax=tmax - 1)
        res["t_div_neuron_perturb_%g_ms" % mf["perturb_mv"]] = None if np.isinf(td) else float(td)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
