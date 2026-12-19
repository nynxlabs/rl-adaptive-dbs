# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Throughput table: simulated seconds per wall second and peak VRAM, per copy count and precision.

    twin/.venv/bin/python twin/parity/speed.py --out twin/runs/speed.json [--copies 1 12 64 256] [--max] [--cpu]

Each configuration runs in its own process (a failed allocation can't poison the next): one 20 ms
chunk to compile, then ``--reps`` chunks timed (median). ``--max`` doubles the copy count from 512
until a configuration fails, to find the most that fit on the card. ``--cpu`` runs on JAX's CPU backend
(the XLA step; no GPU kernel, except for f64+cableds, which runs the kernel in interpret mode).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def one(dtype, B, reps):
    import time
    sys.path.insert(0, os.path.dirname(HERE))
    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, precision
    dt = precision.parse(dtype)  # f64, f32, a per-piece spec (f32+lfp64) or f64+cableds
    t = batch.Twin(batch.seed_keys(range(B)), dt)
    t.state["n"] = jnp.asarray(30000, jnp.int32)  # past SynNoise: the steady-state chunk variant
    t.n = 30000
    t0 = time.time()
    t.run(batch.CHUNK)
    jax.block_until_ready(t.state)
    compile_s = time.time() - t0
    walls = []
    for _ in range(reps):
        t0 = time.time()
        t.run(batch.CHUNK)
        jax.block_until_ready(t.state)
        walls.append(time.time() - t0)
    w = float(np.median(walls))
    stats = jax.devices()[0].memory_stats() or {}
    sim = batch.CHUNK * batch.DT / 1000.0
    return dict(dtype=dtype, copies=B, kernel=t.kernel, compile_s=round(compile_s, 1), wall_s_per_20ms=round(w, 4),
                sim_ms_per_s_total=round(1000.0 * sim * B / w, 2),
                sim_s_per_wall_s_per_copy=round(sim / w, 5), sim_s_per_wall_s_total=round(sim * B / w, 4),
                peak_vram_GB=round(stats.get("peak_bytes_in_use", 0) / 1e9, 3), device=str(jax.devices()[0]))


def run_child(dtype, B, reps, cpu=False):
    # reserve the card up front: under WSL2, growing the pool on demand (our job queue's GPU jobs set
    # PREALLOCATE=false) makes steps 25-50x slower once the pool passes ~4 GB
    env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION="0.95", XLA_PYTHON_CLIENT_PREALLOCATE="true")
    if cpu:
        env["JAX_PLATFORMS"] = "cpu"
    p = subprocess.run([sys.executable, __file__, "--child", dtype, str(B), str(reps)], capture_output=True, text=True,
                       env=env, timeout=3600)
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    return dict(dtype=dtype, copies=B, error=(p.stderr.strip().splitlines() or ["?"])[-1][:300])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        print(json.dumps(one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", type=int, nargs="*", default=[1, 12, 64, 256])
    ap.add_argument("--dtypes", nargs="*", default=["f64", "f32"], help="f64, f32, per-piece specs (f32+lfp64) or f64+cableds; a row keeps the spec as given")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    rows = []
    for dtype in a.dtypes:
        for B in a.copies:
            rows.append(run_child(dtype, B, a.reps, a.cpu))
            print(json.dumps(rows[-1]), flush=True)
        if a.max:
            B = 512
            while True:
                r = run_child(dtype, B, 2, a.cpu)
                rows.append(r)
                print(json.dumps(r), flush=True)
                if "error" in r or B >= 16384:
                    break
                B *= 2
    with open(a.out, "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
