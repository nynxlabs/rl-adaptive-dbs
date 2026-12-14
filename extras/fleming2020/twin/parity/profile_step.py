# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Where a twin step spends its GPU time: one traced 20 ms chunk, GPU kernels summed by name.

    XLA_PYTHON_CLIENT_PREALLOCATE=true twin/.venv/bin/python twin/parity/profile_step.py \
        --copies 256 --dtype f64 --out twin/runs/profile/f64-256 [--chunks 1]

Runs one chunk to compile, then traces ``--chunks`` chunks with the JAX profiler (a Perfetto trace in
OUT) and prints the GPU kernels by total time, with their share of the traced device time. The XLA
HLO of the chunk goes to OUT/hlo.txt, so a fusion name in the table can be looked up there.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def kernel_table(trace_dir):
    paths = glob.glob(os.path.join(trace_dir, "**", "*.trace.json.gz"), recursive=True)
    assert paths, "no perfetto trace under %s" % trace_dir
    with gzip.open(sorted(paths)[-1]) as fh:
        tr = json.load(fh)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    pids = {e["pid"]: e["args"].get("name", "") for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
    gpu = {p for p, n in pids.items() if "gpu" in n.lower() or "/device:" in n.lower()}
    tot, cnt = collections.Counter(), collections.Counter()
    for e in ev:
        if e.get("ph") == "X" and e.get("pid") in gpu and "dur" in e:
            tot[e["name"]] += e["dur"]
            cnt[e["name"]] += 1
    return tot, cnt, pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=256)
    ap.add_argument("--dtype", default="f64")
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000, help="steps per chunk (2000 = 20 ms)")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, precision
    os.makedirs(a.out, exist_ok=True)
    t = batch.Twin(batch.seed_keys(range(a.copies)), precision.parse(a.dtype))  # f64, f32 or a spec (f32+lfp64)
    dt = t.dtype  # the inputs' dtype
    t.state["n"] = jnp.asarray(30000, jnp.int32)  # past SynNoise, as speed.py
    t.n = 30000
    t0 = time.time()
    t.run(a.steps)
    jax.block_until_ready(t.state)
    print("compile + first chunk: %.1f s" % (time.time() - t0), flush=True)
    fn = t._chunk(a.steps, False)
    try:
        args = (t.state, t.keys, jnp.zeros(a.steps + 1, dt), jnp.zeros(a.steps + 1, jnp.int32),
                jnp.zeros((t.B, 2), dt), jnp.zeros((t.B, 2), dt), t.bias, jnp.asarray(batch.NO_STOP_MS, jnp.int32))
        with open(os.path.join(a.out, "hlo.txt"), "w") as fh:
            fh.write(fn.lower(*args).compile().as_text())
    except Exception as e:  # the HLO dump is a convenience
        print("no HLO dump: %s" % e, flush=True)
    walls = []
    with jax.profiler.trace(a.out, create_perfetto_trace=True):
        for _ in range(a.chunks):
            t0 = time.time()
            t.run(a.steps)
            jax.block_until_ready(t.state)
            walls.append(time.time() - t0)
    w = sum(walls) / len(walls)
    print("traced: %d chunk(s), %.3f s wall each, %.1f sim ms/s total" % (
        len(walls), w, 1000.0 * a.steps * batch.DT / 1000.0 * a.copies / w), flush=True)
    tot, cnt, _ = kernel_table(a.out)
    all_us = sum(tot.values())
    print("GPU kernel time: %.3f s over %d chunk(s) (%.0f%% of wall)" % (all_us / 1e6, a.chunks, 100 * all_us / 1e6 / sum(walls)))
    rows = []
    for name, us in tot.most_common(a.top):
        rows.append(dict(name=name, us=us, calls=cnt[name], share=us / all_us))
        print("%6.2f%%  %9.1f ms  %8d calls  %s" % (100 * us / all_us, us / 1000, cnt[name], name[:110]))
    with open(os.path.join(a.out, "kernels.json"), "w") as fh:
        json.dump(dict(copies=a.copies, dtype=a.dtype, steps=a.steps, wall_s=walls, gpu_s=all_us / 1e6, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
