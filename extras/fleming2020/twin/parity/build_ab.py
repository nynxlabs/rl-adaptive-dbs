# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Two builds of the twin package on the same batched run with DBS on, compared leaf by leaf.

    twin/.venv/bin/python -I twin/parity/build_ab.py --old /tmp/old-tree/twin [--copies 3] [--steps 1000]
        [--kernel auto|xla|pallas] [--amps 0 1.5 2.5] [--lanes 100 300] [--kernel-steps 200] [--json out]

``--old`` is a ``twin`` directory of another commit (``git archive <commit>:extras/fleming2020/twin``); this
tree's package is the new build. Two checks:

- **kernel**: the cortical cable step alone (``kernels.cable_step``; in Pallas' interpret mode off a GPU)
  from the same random state for ``--kernel-steps`` steps, at each lane count in ``--lanes``: the largest
  difference per state array, on the rows the kernel integrates (``kernels.LIVE``);
- **network**: ``--copies`` copies (one DBS amplitude each, cycling ``--amps``; pulses at 130 Hz from step 0,
  so the collateral and GPe inputs both run) for ``--steps`` steps from t = 0: the largest difference per
  state leaf, in the LFP, and whether the spike counts per 0.5 ms bin are identical.

``pass``: identical spikes, voltages within ``--dv-tol`` mV and the LFP within ``--lfp-tol`` relative (the
twin's distance from NEURON in step (b), as ``twin_diff.py``). Changes that move no arithmetic should show 0.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TWIN = os.path.dirname(HERE)


def load(tree, name):
    """The ``fleming_twin`` package under ``tree`` as module ``name`` (two builds side by side)."""
    init = os.path.join(tree, "fleming_twin", "__init__.py")
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[os.path.dirname(init)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return {m: importlib.import_module("%s.%s" % (name, m)) for m in ("batch", "cable", "dbs", "kernels", "network")}


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == bool or b.dtype == bool:
        return float(np.sum(a != b))
    return float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.0


def kernel_check(new, old, lanes, steps, dtype):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(1)
    s = new["cable"].init(-65.0, -68.0, lanes, dtype)
    s = {k: v + jnp.asarray(rng.normal(0, 5 if k == "v" else 0.01, v.shape), dtype) for k, v in s.items()}
    i_s = jnp.asarray(rng.normal(0.2, 0.1, lanes), dtype)
    gA, gG = (jnp.asarray(rng.uniform(0, 0.01, lanes), dtype) for _ in range(2))
    ve = jnp.asarray(rng.normal(0, 20, (11, lanes)), dtype)
    fa = jax.jit(lambda s: new["kernels"].cable_step(s, i_s, gA, gG, ve, 0.01))
    fb = jax.jit(lambda s: old["kernels"].cable_step(s, i_s, gA, gG, ve, 0.01))
    sa, sb = s, s
    for _ in range(steps):
        sa, sb = fa(sa), fb(sb)
    live = new["kernels"].LIVE
    out = {}
    for k in sa:
        rows = live.get(k, slice(None))
        out[k] = maxdiff(np.asarray(sa[k])[rows], np.asarray(sb[k])[rows])
    return out


def network_run(mods, B, steps, amps, kernel, dtype, topo):
    import jax
    batch, dbs = mods["batch"], mods["dbs"]
    tw = batch.Twin(batch.seed_keys(range(B)), dtype, topo=topo, kernel=kernel)
    unit_all, _, _ = dbs.generate_dbs_signal(0.0, (steps + 2) * batch.DT, batch.DT, 1.0, dbs.FREQ_HZ, dbs.PULSE_MS, 0)
    A = np.zeros((B, 2))
    A[:, 0] = [amps[b % len(amps)] for b in range(B)]
    NE = np.zeros((B, 2))
    NE[:, 0] = dbs.n_entrained(A[:, 0])
    n = 0
    while n < steps:
        L = min(batch.CHUNK, steps - n)
        tw.run(L, unit_all[n:n + L + 1], np.zeros(L + 1, np.int32), A, NE)
        n += L
    st = jax.device_get(tw.state)
    j = sorted(tw.lfp)
    nb = max(tw.spk) + 1 if tw.spk else 0
    return st, tw.lfp_series(j[0], j[-1] + 1), tw.spike_counts(0, nb), np.stack([tw.spike_counts(b, b + 1) for b in range(nb)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="the other build's twin directory")
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--kernel", default="auto", choices=["auto", "xla", "pallas"])
    ap.add_argument("--amps", type=float, nargs="*", default=[0.0, 1.5, 2.5])
    ap.add_argument("--lanes", type=int, nargs="*", default=[100, 300])
    ap.add_argument("--kernel-steps", type=int, default=200)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--dv-tol", type=float, default=3.5e-6)
    ap.add_argument("--lfp-tol", type=float, default=7e-10)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    dtype = jnp.float32 if a.f32 else jnp.float64
    new = load(TWIN, "fleming_twin_new")
    old = load(os.path.abspath(a.old), "fleming_twin_old")
    kernel = ("pallas" if jax.default_backend() == "gpu" else "xla") if a.kernel == "auto" else a.kernel
    res = dict(new=TWIN, old=os.path.abspath(a.old), backend=jax.default_backend(), dtype=str(np.dtype(dtype)),
               kernel=kernel, copies=a.copies, lanes_network=a.copies * new["network"].N, steps=a.steps, amps=a.amps,
               split_arrivals=getattr(new["network"], "SPLIT_ARRIVALS", None), blk=new["kernels"].BLK)
    res["kernel_check"] = {str(L): kernel_check(new, old, L, a.kernel_steps, dtype) for L in a.lanes}
    res["kernel_steps"] = a.kernel_steps
    print(json.dumps({"kernel_check": res["kernel_check"]}), flush=True)
    topo = new["network"].load()
    ra = network_run(new, a.copies, a.steps, a.amps, kernel, dtype, topo)
    rb = network_run(old, a.copies, a.steps, a.amps, kernel, dtype, topo)
    la, lb = jax.tree_util.tree_flatten_with_path(ra[0])[0], jax.tree_util.tree_flatten_with_path(rb[0])[0]
    assert [p for p, _ in la] == [p for p, _ in lb], "state trees differ"
    res["state_max_abs_diff"] = {jax.tree_util.keystr(p): maxdiff(x, y) for (p, x), (_, y) in zip(la, lb)}
    vkeys = [k for k in res["state_max_abs_diff"] if k.endswith("['v']")]
    res["max_abs_dv_mV"] = max(res["state_max_abs_diff"][k] for k in vkeys)
    res["max_abs_state_diff"] = max(res["state_max_abs_diff"].values())
    assert ra[1].shape == rb[1].shape
    res["lfp_samples"] = int(ra[1].shape[1])
    res["lfp_max_abs_diff"] = maxdiff(ra[1], rb[1])
    res["lfp_max_rel_diff"] = res["lfp_max_abs_diff"] / max(float(np.abs(rb[1]).max()), 1e-300)
    res["spikes_total"] = ra[2].sum(axis=0).tolist()
    res["spikes_identical"] = bool(ra[3].shape == rb[3].shape and np.array_equal(ra[3], rb[3]))
    res["bit_identical"] = bool(res["max_abs_state_diff"] == 0 and res["lfp_max_abs_diff"] == 0 and res["spikes_identical"])
    kv = max(d["v"] for d in res["kernel_check"].values())
    res["pass"] = bool(res["spikes_identical"] and res["max_abs_dv_mV"] <= a.dv_tol and kv <= a.dv_tol
                       and res["lfp_max_rel_diff"] <= a.lfp_tol)
    res["tolerances"] = dict(dv_mV=a.dv_tol, lfp_rel=a.lfp_tol)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
