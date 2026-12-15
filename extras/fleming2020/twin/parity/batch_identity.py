# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Does a copy's run depend on how many other copies share its batch? One seed alone against the same
seed inside bigger batches, bit for bit.

    twin/.venv/bin/python -I twin/parity/batch_identity.py [--sizes 1 12 256] [--seed 7] [--ss-ms 300]
        [--off-ms 100] [--loop-ms 100] [--seg-ms 20] [--kernel auto|xla|pallas] [--f32 | --dtype SPEC] [--json out]

The run follows the Table 2 path (``studies/selftuning.py``): a steady state from t = 0 with the seed's
key (1000 + seed: membrane noise and the SynNoise window), then ``batch.copies`` of it with the seed's
second key (fold_in(seed, 10); membrane noise off from there), ``--off-ms`` with DBS off, then
``--loop-ms`` of closed loop in ``--seg-ms`` segments: each segment's amplitude (130 Hz pulses, the GPe
share entrained as the script interpolates it) comes from the copy's own LFP over the previous segment,
amp = clip(gain * rms(LFP) / rms(LFP over the DBS-off stretch), 0, 3) mA. So a rounding difference in
the LFP reaches the stimulation, as in the paper's loop. The other copies of a batch get other seeds
and gains.

For each batch size the seed sits at several positions (first, middle, last: different kernel blocks
and lanes), and every one of them is compared with the batch of 1: the LFP (every 0.5 ms sample), the
spike counts per population and 0.5 ms bin, the amplitudes, and every leaf of the copy's state at the
end of the steady state and at the end of the run. ``pass``: all identical. The first difference is
reported (phase, sample, time). ``--dtype`` takes a precision spec (``f64``, ``f32``, ``f64+cableds``;
precision.py); ``auto`` picks the Pallas kernel on a GPU, and for ``f64+cableds`` everywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _label(prec):
    """float64 / float32 as before for a uniform spec, else the spec (f64+cableds)."""
    return str(np.dtype(prec.uniform)) if prec.uniform is not None else prec.name


def positions(B):
    return sorted({0, B // 2 + 1, B - 1} & set(range(B)))


def gain(i, target):
    return 1.5 if target else 0.5 + 2.0 * ((i * 0.6180339887) % 1.0)


def rms_rows(x):  # per row, one row at a time: the result can't depend on how many rows there are
    return np.array([np.sqrt(np.mean(np.square(r))) for r in x])


def run_size(B, a, dtype, kernel):
    import jax
    from fleming_twin import batch, dbs, network
    pos = positions(B)
    seeds = [a.seed if i in pos else 100 + i for i in range(B)]
    g = np.array([gain(i, i in pos) for i in range(B)])
    DT = network.DT
    ss_steps, off_steps, L = (int(round(x / DT)) for x in (a.ss_ms, a.off_ms, a.seg_ms))
    nseg = int(round(a.loop_ms / a.seg_ms))
    t0 = time.time()
    ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), dtype, kernel=kernel)
    ss.advance_to(ss_steps)
    ss_state = jax.device_get(ss.state)
    tw = batch.copies(ss, list(range(B)), jax.numpy.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for s in seeds]))
    tw.advance_to(ss_steps + off_steps)
    j_off0, j_now = ss_steps // network.LFP_EVERY + 1, tw.n // network.LFP_EVERY + 1
    ref = np.maximum(rms_rows(tw.lfp_series(j_off0, j_now)), 1e-12)  # (a toy run's DBS-off LFP can be 0)
    sig, _, _ = dbs.generate_dbs_signal(0.0, (nseg * L + 2) * DT, DT, 1.0, dbs.FREQ_HZ, dbs.PULSE_MS, 0)
    amps = []
    amp = np.clip(g, 0.0, 3.0)
    for k in range(nseg):
        A, NE = np.zeros((B, 2)), np.zeros((B, 2))
        A[:, 0], NE[:, 0] = amp, dbs.n_entrained(amp)
        tw.run(L, sig[k * L:k * L + L + 1], np.zeros(L + 1, np.int32), A, NE)
        amps.append(amp)
        j_from, j_now = j_now, tw.n // network.LFP_EVERY + 1
        amp = np.clip(g * rms_rows(tw.lfp_series(j_from, j_now)) / ref, 0.0, 3.0)
    end_state = jax.device_get(tw.state)
    wall = time.time() - t0
    j_end = tw.n // network.LFP_EVERY + 1
    lfp = np.stack([ss.lfp[j] if j in ss.lfp else tw.lfp[j] for j in range(1, j_end)], axis=1)  # (B, samples)
    nb = tw.n // network.LFP_EVERY + 1
    spk = np.zeros((B, nb, len(batch.POPS)), np.int64)
    for src in (ss.spk, tw.spk):
        for j, c in src.items():
            spk[:, j] += c
    out = {}
    for p in pos:
        out[p] = dict(lfp=lfp[p], spk=spk[p], amps=np.array([x[p] for x in amps]),
                      ss_state=batch.take_copies(ss_state, [p], B), end_state=batch.take_copies(end_state, [p], B))
    return out, dict(copies=B, positions=pos, wall_s=round(wall, 1), steps=int(tw.n), ss_steps=ss_steps,
                     seg_steps=L, segments=nseg, kernel=tw.kernel)


def compare(x, r, ss_steps):
    """Where copy record ``x`` first differs from the reference ``r`` (None: identical)."""
    import jax
    res = {}
    d = np.flatnonzero(x["lfp"] != r["lfp"])
    res["lfp_identical"] = d.size == 0
    res["lfp_max_abs_diff"] = float(np.max(np.abs(x["lfp"] - r["lfp"])))
    if d.size:
        j = int(d[0]) + 1  # sample j is t = 0.5 j ms
        res["lfp_first_diff"] = dict(sample=j, t_ms=0.5 * j, phase="steady state" if 50 * j - 1 < ss_steps else "after")
    b = np.flatnonzero(np.any(x["spk"] != r["spk"], axis=1))
    res["spikes_identical"] = b.size == 0
    if b.size:
        res["spikes_first_diff_t_ms"] = 0.5 * int(b[0])
    res["amps_identical"] = bool(np.array_equal(x["amps"], r["amps"]))
    res["amps_max_abs_diff"] = float(np.max(np.abs(x["amps"] - r["amps"]))) if len(r["amps"]) else 0.0
    for tag in ("ss_state", "end_state"):
        lx = jax.tree_util.tree_flatten_with_path(x[tag])[0]
        lr = jax.tree_util.tree_flatten_with_path(r[tag])[0]
        diff = {}
        for (p, u), (_, v) in zip(lx, lr):
            u, v = np.asarray(u), np.asarray(v)
            if not np.array_equal(u, v):
                diff[jax.tree_util.keystr(p)] = float(np.max(np.abs(u.astype(float) - v.astype(float))))
        res[tag + "_identical"] = not diff
        res[tag + "_leaves_differing"] = len(diff)
        res[tag + "_worst"] = dict(sorted(diff.items(), key=lambda kv: -kv[1])[:5])
    res["identical"] = all(res[k] for k in ("lfp_identical", "spikes_identical", "amps_identical", "ss_state_identical",
                                            "end_state_identical"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[1, 12, 256])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ss-ms", type=float, default=300.0)
    ap.add_argument("--off-ms", type=float, default=100.0)
    ap.add_argument("--loop-ms", type=float, default=100.0)
    ap.add_argument("--seg-ms", type=float, default=20.0)
    ap.add_argument("--kernel", default="auto", choices=["auto", "xla", "pallas"])
    ap.add_argument("--f32", action="store_true", help="the same as --dtype f32")
    ap.add_argument("--dtype", default=None, help="a precision spec (f64, f32, f64+cableds; precision.py)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import precision
    if a.f32 and a.dtype not in (None, "f32"):
        ap.error("--f32 and --dtype %s" % a.dtype)
    dtype = precision.parse(a.dtype or ("f32" if a.f32 else "f64"))
    kernel = ("pallas" if jax.default_backend() == "gpu" or dtype.cable_ds else "xla") if a.kernel == "auto" else a.kernel
    assert a.sizes[0] == 1 or len(a.sizes) > 1, "the first size is the reference"
    res = dict(backend=jax.default_backend(), device=str(jax.devices()[0]), dtype=_label(dtype), kernel=kernel,
               seed=a.seed, ss_ms=a.ss_ms, off_ms=a.off_ms, loop_ms=a.loop_ms, seg_ms=a.seg_ms, runs=[], compared=[])
    ref = None
    for B in a.sizes:
        recs, meta = run_size(B, a, dtype, kernel)
        res["runs"].append(meta)
        print(json.dumps(meta), flush=True)
        if ref is None:
            ref_B, ref = B, recs[0]
            others = [(p, r) for p, r in recs.items() if p != 0]
        else:
            others = list(recs.items())
        for p, rec in others:
            c = dict(copies=B, position=p, reference="%d copies, position 0" % ref_B, **compare(rec, ref, meta["ss_steps"]))
            res["compared"].append(c)
            print("%5d copies, position %4d: %s" % (B, p, "identical" if c["identical"] else "DIFFERS " + json.dumps(
                {k: v for k, v in c.items() if k not in ("copies", "position", "reference")})), flush=True)
    res["lfp_samples"] = int(len(ref["lfp"]))
    res["pass"] = bool(res["compared"]) and all(c["identical"] for c in res["compared"])
    print("batch identity: %s (%d comparisons against %d copies, %s, %s, %s)" % (
        "PASS" if res["pass"] else "FAIL", len(res["compared"]), ref_B, res["dtype"], kernel, res["backend"]))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
