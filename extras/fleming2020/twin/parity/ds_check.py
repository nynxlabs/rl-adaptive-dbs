# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Development checks for the double-single cable kernel (precision ``f64+cableds``; PARITY.md § Double-single
cable). They judge nothing in the pre-registered gates; ``ds_gate.sh`` runs the GPU ones.

    twin/.venv/bin/python -I twin/parity/ds_check.py prims [--n 200000] [--exact 2000] [--json out]
    twin/.venv/bin/python -I twin/parity/ds_check.py kernel [--lanes 100 300] [--steps 200] [--interpret-steps 0]
        [--max-dv1 1e-11] [--max-gate1 1e-13] [--max-dv 3.5e-6] [--json out]
    twin/.venv/bin/python -I twin/parity/ds_check.py network [--copies 3] [--steps 1000] [--json out]
    twin/.venv/bin/python -I twin/parity/ds_check.py ops [--json out]

- **prims**: the primitives (``ds.py``, the interpret-mode operations) against float64 and, on ``--exact``
  samples, exact rationals: the largest relative error of add, sub (with cancellation), mul, div and
  expm1 over the kernel's ranges, and whether two_sum / two_prod are error-free under ``jit``.
- **kernel**: the cable step alone (``kernels.cable_step``, the soma's XLA part included) from a random
  state, ``--steps`` steps at each lane count: double-single against the float64 kernel, and for scale
  the float64 kernel against the plain-JAX float64 step (pure float64 rounding differences grow the same
  way: the random state spikes). Off a GPU both kernels run in interpret mode. Fails when the first step
  differs by more than ``--max-dv1`` mV / ``--max-gate1``, or the last by more than ``--max-dv`` mV, or
  a row the kernel doesn't integrate moved. ``--interpret-steps N``: also the double-single kernel on this
  backend against the same kernel in interpret mode on the CPU device, N steps of the kernel alone (on a
  GPU: whether the Triton build gives the interpret mode's bits; expected identical).
- **network**: ``--copies`` copies with DBS on (130 Hz, one amplitude each, as ``build_ab.py``) for
  ``--steps`` steps, ``f64+cableds`` against ``f64``, both on the Pallas kernel: identical spikes, and
  the largest state, voltage and LFP differences.
- **ops**: both kernels lowered for CUDA (sm_86, from any machine) to Triton IR, operations counted per
  lane and step through the loops, and a cost estimate on an RTX 3070 (see ``estimate``).
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import os
import re
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def _log2(x):
    return round(math.log2(float(x)), 2) if x > 0 else None


# -- primitives ----------------------------------------------------------------------------------------
def prims(a):
    jax = _jax()
    import jax.numpy as jnp
    from fleming_twin import ds
    o = ds.CPU
    rng = np.random.default_rng(3)
    n = a.n

    def pair(x):
        h, l = ds.split_array(x)
        return jnp.asarray(h), jnp.asarray(l)

    def val(p):
        return np.asarray(p[0], np.float64) + np.asarray(p[1], np.float64)

    def frac(p, k):
        return Fraction(float(np.asarray(p[0])[k])) + Fraction(float(np.asarray(p[1])[k]))

    # the kernel's ranges: potentials -100..60 mV, gates 0..1, conductances and couplings 1e-6..10,
    # time constants 0.01..6 ms, the table position 0..400
    v = rng.uniform(-100, 60, n)
    near = v * (1 + rng.choice([-1, 1], n) * 10.0 ** rng.uniform(-9, -0.3, n))  # x - y cancels, by 0.3 to 9 digits
    mag = 10.0 ** rng.uniform(-6, 2, n) * rng.choice([-1, 1], n)
    den = 10.0 ** rng.uniform(-2, 1, n)
    r = -10.0 ** rng.uniform(math.log10(0.01 / 6), math.log10(0.76), n)  # -dt / tau
    X, Y, NEAR, M, D, R = (pair(x) for x in (v, mag, near, mag[::-1].copy(), den, r))
    k, degree = ds.expm1_plan(0.76)
    f = jax.jit(lambda X, Y, NEAR, M, D, R: dict(add=ds.add(o, X, Y), sub=ds.sub(o, X, NEAR), mul=ds.mul(o, Y, M),
                                                 div=ds.div(o, M, D), expm1=ds.expm1(o, R, k, degree)))
    out = f(X, Y, NEAR, M, D, R)
    ins = dict(add=(X, Y), sub=(X, NEAR), mul=(Y, M), div=(M, D), expm1=(R,))
    ref64 = dict(add=lambda x, y: x + y, sub=lambda x, y: x - y, mul=lambda x, y: x * y, div=lambda x, y: x / y,
                 expm1=np.expm1)
    res = {"n": n, "expm1_plan": {"k": k, "degree": degree}, "vs_float64": {}, "exact": {}}
    for name, z in out.items():
        want = ref64[name](*(val(p) for p in ins[name]))
        err = np.abs(val(z) - want) / np.maximum(np.abs(want), 1e-300)
        res["vs_float64"][name] = dict(max_rel=float(err.max()), log2=_log2(err.max()))

    def exp_frac(x):  # expm1 by its series in rationals (|x| < 1: 40 terms leave < 1e-60)
        s, t = Fraction(0), Fraction(1)
        for j in range(1, 40):
            t = t * x / j
            s += t
        return s
    exact = dict(add=lambda x, y: x + y, sub=lambda x, y: x - y, mul=lambda x, y: x * y, div=lambda x, y: x / y,
                 expm1=exp_frac)
    m = min(a.exact, n)
    for name, z in out.items():
        worst = Fraction(0)
        for i in range(m if name != "expm1" else min(m, 300)):
            want = exact[name](*(frac(p, i) for p in ins[name]))
            if want != 0:
                worst = max(worst, abs((frac(z, i) - want) / want))
        res["exact"][name] = dict(samples=m if name != "expm1" else min(m, 300), max_rel=float(worst),
                                  log2=_log2(worst))
    # error-free transformations under jit (a contracted product or a reassociated sum breaks them)
    a32, b32 = (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)).astype(np.float32), rng.standard_normal(n).astype(np.float32)
    s, e = jax.jit(lambda x, y: ds.two_sum(o, x, y))(a32, b32)
    p, q = jax.jit(lambda x, y: ds.two_prod(o, x, y))(a32, b32)
    A, B = a32.astype(np.float64), b32.astype(np.float64)
    res["two_sum_exact"] = bool(np.all(np.asarray(s, np.float64) + np.asarray(e, np.float64) == A + B))
    res["two_prod_exact"] = bool(np.all(np.asarray(p, np.float64) + np.asarray(q, np.float64) == A * B))
    worst = max(v["max_rel"] for v in res["exact"].values())
    res["pass"] = bool(res["two_sum_exact"] and res["two_prod_exact"] and worst < 2.0 ** -44)
    return res


# -- the cable step alone ------------------------------------------------------------------------------
def _random_state(lanes, seed=1):
    import jax.numpy as jnp
    from fleming_twin import cable
    rng = np.random.default_rng(seed)
    s = cable.init(-65.0, -68.0, lanes, jnp.float64)
    s = {k: v + jnp.asarray(rng.normal(0, 5 if k == "v" else 0.01, v.shape)) for k, v in s.items()}
    i_s = jnp.asarray(rng.normal(0.2, 0.1, lanes))
    gA, gG = (jnp.asarray(rng.uniform(0, 0.01, lanes)) for _ in range(2))
    ve = jnp.asarray(rng.normal(0, 20, (11, lanes)))
    return s, i_s, gA, gG, ve


def _leaf_diff(sa, sb):
    from fleming_twin import kernels
    d = {k: float(np.max(np.abs(np.asarray(sa[k])[kernels.LIVE.get(k, slice(None))]
                                - np.asarray(sb[k])[kernels.LIVE.get(k, slice(None))]))) for k in sa}
    return d["v"], max(x for k, x in d.items() if k != "v"), d


def kernel(a):
    """Three runs from one random state: the double-single kernel (ds), the float64 kernel (f64) and the
    plain-JAX float64 step (xla). ds - f64 is the double-single error; f64 - xla is how far pure float64
    rounding differences (one division per row in the kernel) grow over the same steps, for scale: from a
    random state the cells spike, and any difference grows by orders of magnitude."""
    jax = _jax()
    from fleming_twin import cable, kernels
    res = dict(backend=jax.default_backend(), steps=a.steps, lanes={}, interpret={},
               criteria=dict(first_step_dv_mV=a.max_dv1, first_step_gate=a.max_gate1, dv_mV=a.max_dv))
    ok = True
    for L in a.lanes:
        s, i_s, gA, gG, ve = _random_state(L)
        f64 = jax.jit(lambda s: kernels.cable_step(s, i_s, gA, gG, ve, 0.01))
        dsk = jax.jit(lambda s: kernels.cable_step(s, i_s, gA, gG, ve, 0.01, cable_ds=True))
        xla = jax.jit(lambda s: cable.step(s, i_s, gA, gG, ve, 0.01))
        sa, sb, sx = s, s, s
        trace = []
        for k in range(a.steps):
            sa, sb, sx = f64(sa), dsk(sb), xla(sx)
            if k + 1 in (1, 10, 50, 100) or k + 1 == a.steps:
                dv, dg, _ = _leaf_diff(sa, sb)
                xv, xg, _ = _leaf_diff(sa, sx)
                trace.append(dict(step=k + 1, ds_f64_dv_mV=dv, ds_f64_gate=dg, f64_xla_dv_mV=xv, f64_xla_gate=xg))
        dv, dg, per = _leaf_diff(sa, sb)
        frozen = all(np.array_equal(np.asarray(sb[key])[~rows], np.asarray(s[key])[~rows]) for key, rows in kernels.LIVE.items())
        finite = all(bool(np.all(np.isfinite(np.asarray(x)))) for x in sb.values())
        r = dict(max_abs_dv_mV=dv, max_abs_gate=dg, per_leaf=per, trace=trace, untouched_rows_frozen=frozen, finite=finite)
        r["pass"] = bool(finite and frozen and trace[0]["ds_f64_dv_mV"] <= a.max_dv1 and trace[0]["ds_f64_gate"] <= a.max_gate1
                         and dv <= a.max_dv)
        ok &= r["pass"]
        res["lanes"][str(L)] = r
        print(json.dumps({str(L): {k: v for k, v in r.items() if k != "per_leaf"}}), flush=True)
    if a.interpret_steps:
        for L in a.lanes:
            r = _vs_interpret(L, a.interpret_steps)
            r["pass"] = bool(r["max_abs_dv_mV"] <= a.max_dv)
            res["interpret"][str(L)] = r
            ok &= r["pass"]
            print(json.dumps({"interpret_" + str(L): r}), flush=True)
    res["pass"] = bool(ok)
    return res


def _vs_interpret(L, steps):
    """The double-single kernel alone (no XLA soma part), this backend against interpret mode on the CPU
    device, chained ``steps`` steps from the same state: how many values differ, and by how much."""
    jax = _jax()
    import jax.numpy as jnp
    from fleming_twin import kernels
    s, i_s, gA, gG, ve = _random_state(L, seed=2)
    rng = np.random.default_rng(4)
    i0, g0 = jnp.asarray(rng.normal(0, 0.5, L)), jnp.asarray(rng.uniform(0.1, 0.3, L))
    consts, tab = kernels._consts_ds(0.01), kernels._tab_ds()
    keys = ("v", "m", "h", "n", "mk", "hk")
    cpu = jax.devices("cpu")[0]

    def run(interpret, device):
        call = kernels._call_ds(L, 0.01, interpret)
        put = lambda x: jax.device_put(jnp.asarray(x), device)
        f = jax.jit(lambda st, ve, i0, g0, c, t: tuple(call(*st, ve, i0, g0, c, t)[:6]))
        st = tuple(put(s[k]) for k in keys)
        args = [put(x) for x in (ve, i0, g0, consts, tab)]
        for _ in range(steps):
            st = f(st, *args)
        return [np.asarray(x) for x in st]

    here = run(kernels._interpret(), jax.devices()[0])
    ref = run(True, cpu)
    out = dict(steps=steps, backend=jax.default_backend())
    out["values_differing"] = int(sum(np.sum(x != y) for x, y in zip(here, ref)))
    out["max_abs_dv_mV"] = float(np.max(np.abs(here[0] - ref[0])))
    out["max_abs_gate"] = float(max(np.max(np.abs(x - y)) for x, y in zip(here[1:], ref[1:])))
    out["bit_identical"] = out["values_differing"] == 0
    return out


# -- the network ---------------------------------------------------------------------------------------
def network(a):
    jax = _jax()
    from fleming_twin import batch, dbs, network as net
    import build_ab
    mods = dict(batch=batch, dbs=dbs)
    topo = net.load()
    ra = build_ab.network_run(mods, a.copies, a.steps, a.amps, "pallas", "f64", topo)
    rb = build_ab.network_run(mods, a.copies, a.steps, a.amps, "pallas", "f64+cableds", topo)
    la, lb = jax.tree_util.tree_flatten_with_path(ra[0])[0], jax.tree_util.tree_flatten_with_path(rb[0])[0]
    assert [p for p, _ in la] == [p for p, _ in lb]
    diff = {jax.tree_util.keystr(p): build_ab.maxdiff(x, y) for (p, x), (_, y) in zip(la, lb)}
    res = dict(backend=jax.default_backend(), copies=a.copies, steps=a.steps, amps=a.amps, state_max_abs_diff=diff)
    res["max_abs_dv_mV"] = max(v for k, v in diff.items() if k.endswith("['v']"))
    res["max_abs_ctx_dv_mV"] = diff["['ctx']['v']"]
    res["max_abs_state_diff"] = max(diff.values())
    res["lfp_max_rel_diff"] = build_ab.maxdiff(ra[1], rb[1]) / max(float(np.abs(ra[1]).max()), 1e-300)
    res["spikes_total"] = ra[2].sum(axis=0).tolist()
    res["spikes_identical"] = bool(ra[3].shape == rb[3].shape and np.array_equal(ra[3], rb[3]))
    res["pass"] = bool(res["spikes_identical"] and res["max_abs_dv_mV"] <= a.max_dv)
    return res


# -- operation counts ----------------------------------------------------------------------------------
def _lower_ttir(ds_kernel, lanes=64):
    """The kernel's Triton IR as Pallas lowers it for an sm_86 GPU (works on a machine without one)."""
    jax = _jax()
    import jax.numpy as jnp
    from jax._src import gpu_info
    from jax._src.pallas.triton import pallas_call_registration as reg
    from fleming_twin import kernels as K
    reg.gpu_info_lib.get_gpu_info = lambda: gpu_info.GpuInfo(gpu_version=None, arch_name="8.6", compute_capability=86)
    cap = []
    orig = reg.lowering.lower_jaxpr_to_triton_module

    def keep(*args, **kw):
        r = orig(*args, **kw)
        cap.append(r.module.operation.get_asm())
        return r
    reg.lowering.lower_jaxpr_to_triton_module = keep
    try:
        S, f64, f32 = jax.ShapeDtypeStruct, jnp.float64, jnp.float32
        if ds_kernel:
            call = K._call_ds(lanes, 0.01, False)
            cs, ts = S((K.NN, 16), f32), S((8 * K.NT * 4,), f32)
        else:
            call = K._call(lanes, jnp.dtype(f64), 0.01, False)
            cs, ts = S((K.NN, 8), f64), S((8 * K.NT * 2,), f64)
        args = [S((K.NN, lanes), f64)] * 6 + [S((K.NCOL, lanes), f64), S((lanes,), f64), S((lanes,), f64), cs, ts]
        jax.jit(call).trace(*args).lower(lowering_platforms=("cuda",))
    finally:
        reg.lowering.lower_jaxpr_to_triton_module = orig
    return cap[0]


_DEF = re.compile(r"^\s*(%[\w#]+)(?::\d+)? = (\S+)(.*)$")
_TY = re.compile(r"([fi](?:1|8|16|32|64))(?=>|\s|$|,)")


def count_ops(ttir):
    """Operations executed per lane in one step: each op line weighted by the trip counts of the
    scf.for loops around it. Keys: 'op dtype' (e.g. 'arith.addf f32'), inline asm by instruction,
    extern calls by symbol, loads and stores by element type."""
    env, stack, counts = {}, [1], collections.Counter()
    for line in ttir.splitlines():
        body = line.strip()
        if body.startswith("}"):
            stack.pop()
            if body.endswith("{"):  # } else {
                stack.append(stack[-1])
            continue
        m = _DEF.match(line)
        w = stack[-1]
        trip = None
        if m:
            name, op, rest = m.groups()
            c = re.match(r"\s*(-?\d+) : i\d+", rest)
            if op == "arith.constant" and c:
                env[name] = int(c.group(1))
            elif op in ("arith.addi", "arith.subi") and re.match(r"\s*(%\w+), (%\w+) : i\d+$", rest):
                x, y = re.match(r"\s*(%\w+), (%\w+)", rest).groups()
                if x in env and y in env:
                    env[name] = env[x] + env[y] if op == "arith.addi" else env[x] - env[y]
            if op == "scf.for":
                lb, ub, st = re.search(r"= (%\w+) to (%\w+) step (%\w+)", rest).groups()
                trip = max(0, (env[ub] - env[lb]) // env[st])
            elif op == "tt.elementwise_inline_asm":
                counts["asm " + re.search(r'"([\w.]+) ', rest).group(1)] += w
            elif op == "tt.extern_elementwise":
                counts["extern " + re.search(r'symbol = "(\w+)"', rest).group(1)] += w
            elif op == "tt.load":
                t = re.findall(r"ptr<(\w+)>", rest)
                counts["tt.load %s" % (t[-1] if t else "?")] += w
            elif op.startswith(("arith.", "math.")) and op != "arith.constant":
                counts["%s %s" % (op, "->".join(_TY.findall(rest.split(" : ")[-1])))] += w
        elif body.startswith("tt.store "):
            t = re.findall(r"ptr<(\w+)>", line)
            counts["tt.store %s" % (t[-1] if t else "?")] += w
        if body.endswith("{"):
            stack.append(w * trip if trip is not None else w)
    assert len(stack) == 1, "unbalanced regions"
    return counts


def estimate(c64, cds, rows, cvt_rate=16):
    """Issue cycles per lane-row on an RTX 3070 (sm_86) per SM, from the throughputs in the CUDA C
    programming guide (results per clock per SM): float32 add/mul/fma 128, float64 add/mul/fma 2,
    conversions to and from 64-bit types 16, int32 add/compare/select 64, float32 division as ``div.rn``
    (one SFU reciprocal at 16 plus ~8 float32 FMAs). Library calls counted in float64 operations:
    ``__nv_expm1`` ~25 (reduction, a degree-11 polynomial, reconstruction), ``__nv_floor`` 1; a float64
    division ~10 (reciprocal seed and Newton steps). Memory: bytes per lane-row loaded and stored (the
    tables and constants among them sit in cache). ``serial``: the pipes one after another; ``overlapped``:
    only the busiest pipe counts. ``cvt_rate``: 16 per the guide; ``ops`` also reports 2 (conversions at the
    float64 rate), the pessimistic case for the double-single kernel's loads and stores. Not modelled:
    latency, occupancy, register spills, and DRAM (both kernels move the same state bytes, about 176 per
    lane-row: ~1.4 ms a step at 256 copies on the 3070's 448 GB/s, which caps the kernel's speedup near 3x)."""
    def cyc(c):
        fp64 = fp32 = cvt = intg = 0.0
        mem = 0
        for k, n in c.items():
            op, _, ty = k.partition(" ")
            if k.startswith("asm "):
                ins = k[4:]
                if ins.startswith("div"):
                    fp32 += 8 * n
                    cvt += n  # SFU reciprocal at 16 per clock, like a conversion
                else:
                    fp32 += n
            elif k.startswith("extern "):
                fp64 += {"__nv_expm1": 25, "__nv_floor": 1}.get(k[7:], 1) * n
                if k[7:] == "__nv_floorf":
                    fp32 += n
                    fp64 -= n
            elif op in ("tt.load", "tt.store"):
                mem += n * {"f64": 8, "f32": 4, "i32": 4}.get(ty, 8)
            elif op in ("arith.extf", "arith.truncf", "arith.fptosi", "arith.sitofp"):
                cvt += n
            elif "f64" in ty and op.startswith("arith."):
                fp64 += (10 if op == "arith.divf" else 1) * n
            elif "f32" in ty and op.startswith("arith."):
                fp32 += (9 if op == "arith.divf" else 1) * n
            elif op.startswith("arith."):
                intg += n
        clk = dict(fp64=fp64 * 32 / 2, fp32=fp32 * 32 / 128, cvt=cvt * 32 / cvt_rate, int=intg * 32 / 64)
        return dict(ops=dict(fp64=fp64 / rows, fp32=fp32 / rows, cvt=cvt / rows, int=intg / rows),
                    bytes_per_row=mem / rows, warp_clk_per_row={k: v / rows for k, v in clk.items()},
                    serial=sum(clk.values()) / rows, overlapped=max(clk.values()) / rows)
    a, b = cyc(c64), cyc(cds)
    out = dict(f64=a, ds=b)
    for mode in ("serial", "overlapped"):
        s = a[mode] / b[mode]
        out["kernel_speedup_" + mode] = s
        # the kernel is ~75 % of a float64 step at 256 copies (PARITY.md § Speed push, round 2)
        out["step_speedup_" + mode] = 1.0 / (0.25 + 0.75 / s)
    return out


def ops(a):
    from fleming_twin import kernels as K
    res = {}
    counts = {}
    for name, flag in (("f64", False), ("ds", True)):
        t = _lower_ttir(flag)
        counts[name] = count_ops(t)
        res[name + "_ttir_lines"] = len(t.splitlines())
    res["counts_per_lane_step"] = {k: dict(sorted(v.items())) for k, v in counts.items()}
    res["estimate"] = estimate(counts["f64"], counts["ds"], K.NN)
    res["estimate_cvt_at_fp64_rate"] = estimate(counts["f64"], counts["ds"], K.NN, cvt_rate=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prims")
    p.add_argument("--n", type=int, default=200000)
    p.add_argument("--exact", type=int, default=2000)
    p = sub.add_parser("kernel")
    p.add_argument("--lanes", type=int, nargs="*", default=[100, 300])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--interpret-steps", type=int, default=0)
    p.add_argument("--max-dv1", type=float, default=1e-11, help="ds vs f64 after one step, mV")
    p.add_argument("--max-gate1", type=float, default=1e-13, help="ds vs f64 after one step, gates")
    p.add_argument("--max-dv", type=float, default=3.5e-6,
                   help="ds vs f64 at the end, mV (the float64 twin's distance from NEURON in step (b)); also "
                        "the bound for --interpret-steps, where the expectation is bit-identical")
    p = sub.add_parser("network")
    p.add_argument("--copies", type=int, default=3)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--amps", type=float, nargs="*", default=[0.0, 1.5, 2.5])
    p.add_argument("--max-dv", type=float, default=1e-6)
    sub.add_parser("ops")
    for p in sub.choices.values():
        p.add_argument("--json", default="")
    a = ap.parse_args()
    res = dict(cmd=a.cmd, **{"prims": prims, "kernel": kernel, "network": network, "ops": ops}[a.cmd](a))
    print(json.dumps(res, indent=1, default=float))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    sys.exit(0 if res.get("pass", True) else 1)


if __name__ == "__main__":
    main()
