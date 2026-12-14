# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""GPU kernel for the cortical cable step (Pallas, Triton backend).

``cable.step`` in plain JAX solves the 137-node tridiagonal system with two ``lax.scan`` sweeps,
which on a GPU become hundreds of tiny kernel launches per step. Here one kernel does the axon's
part of a step for a block of lanes: the Foust currents, the forward sweep, the backward sweep and
the gate updates, row by row. The soma row's Pospischil current and gates (one row) stay in XLA.

The arithmetic is the same as ``cable.step`` (same tables, same formulas) except that each sweep divides
once per row (float64 divisions are the dearest ops on a consumer GPU), so float64 results agree with it
to rounding; ``tests/test_twin.py`` (Pallas vs XLA; off a GPU in interpret mode) checks that.
The one difference: gates that feed no current (the soma row's Foust gates, the myelin's K gates)
aren't integrated here and keep their values (``LIVE``).
"""
from __future__ import annotations

import functools
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pl_triton

from . import cable, mech

# lanes per program and warps per program (default 4: one lane per thread at 128). The environment
# overrides are for timing other shapes (parity/speed_gate.sh); the arithmetic per lane is the same.
BLK = int(os.environ.get("FLEMING_TWIN_BLK", "128"))
WARPS = int(os.environ.get("FLEMING_TWIN_WARPS", "0")) or None
G = cable.GEOM
NN = G.n
C0 = int(G.collateral[0])
assert np.array_equal(G.collateral, np.arange(C0, C0 + len(G.collateral))) and G.collateral[-1] == NN - 1
NCOL = len(G.collateral)
TABLES = (mech.FOUST_NA, mech.FOUST_KV, mech.FOUST_KD)
assert all(t.tmin == -100.0 and t.n == 400 and t.mfac == TABLES[0].mfac for t in TABLES)
NT = 401
# packed table rows: m_inf tau_m h_inf tau_h | n_inf tau_n | mk_inf hk_inf
TAB = np.concatenate([t.data for t in TABLES], axis=0)
K_MINF, K_TAUM, K_HINF, K_TAUH, K_NINF, K_TAUN, K_MKINF, K_HKINF = range(8)


@functools.lru_cache(maxsize=None)
def _tab(dtype):
    """The tables as the kernel reads them: for row k and interval i, (value at i, value at i+1 minus
    it) side by side. The difference is the one the interpolation lo + th * (hi - lo) takes, rounded
    the same way, so precomputing it changes no result and saves an op per table read."""
    t = np.asarray(TAB, dtype)
    d = np.zeros_like(t)
    d[:, :-1] = t[:, 1:] - t[:, :-1]
    return np.stack([t, d], axis=-1).reshape(-1)


def _consts(dtype, dt):
    c = cable._consts(dtype, dt)
    cols = [c[k][:, 0] for k in ("cfac", "cl", "cu", "gl", "gna", "gkv", "gkd")]
    return jnp.stack(cols + [jnp.zeros_like(cols[0])], axis=1)  # (NN, 8)


# Each row is one of three kinds, and the sweeps run each kind's own code:
# - SOMA (row 0): the Pospischil current comes in from XLA; the Foust gates there belong to no channel.
# - NA (the myelin, 110 of 137 rows): gl = gkv = gkd = 0, so the current is gna (v - ENa) alone, and
#   the n, mk, hk gates there feed nothing. NEURON has no K channels on the myelin at all (parity/net.py
#   reads NaN there), and the kernel leaves those gates as they are instead of integrating them.
# - FULL: everything.
# The same row arithmetic as before, minus terms that are exact zeros, so voltages and every gate that
# drives a current come out bit for bit the same; the rows skipped hold their values.
SOMA, NA, FULL = 0, 1, 2
_none = (G.gna == 0) & (G.gkv == 0) & (G.gkd == 0)
KIND = np.where(_none, SOMA, np.where((G.gkv == 0) & (G.gkd == 0), NA, FULL))
assert KIND[0] == SOMA and np.all(KIND[1:] != SOMA)
assert np.all(G.gl[KIND == NA] == 0)
# rows where the kernel integrates each Foust gate; elsewhere it leaves the gate as it is
LIVE = {"m": KIND != SOMA, "h": KIND != SOMA, "n": KIND == FULL, "mk": KIND == FULL, "hk": KIND == FULL}


def _plan():
    """The rows in order as runs of one kind. The ten (myelin, node) units become one loop over a
    unit, so the kernel holds four row bodies instead of one per run."""
    u0 = G.names.index("myelin0_0")
    per = G.names.index("myelin1_0") - u0
    nu = sum(1 for nm in G.names if nm.startswith("myelin") and nm.endswith("_0"))
    nmy = sum(1 for nm in G.names if nm.startswith("myelin0_"))
    tail = u0 + nu * per
    plan = [(SOMA, 0, 1), (FULL, 1, u0 - 1), ("units", u0, nu, per, ((NA, 0, nmy), (FULL, nmy, per - nmy))),
            (FULL, tail, NN - tail)]
    rows = []
    for seg in plan:
        if seg[0] == "units":
            _, s0, n, p, sub = seg
            rows += [(k, s0 + u * p + o + j) for u in range(n) for k, o, m in sub for j in range(m)]
        else:
            rows += [(seg[0], seg[1] + j) for j in range(seg[2])]
    assert [i for _, i in rows] == list(range(NN)) and all(KIND[i] == k for k, i in rows), "geometry changed"
    return plan


PLAN = _plan()


def _sweep(row, load, carry, reverse):
    """carry = row(kind, i, loaded, carry) over every row in order (``reverse``: from the last). Within
    a run of one kind, ``load(kind, i)`` (that row's gates and constants) is done a row ahead: those
    loads don't depend on the recurrence, so their latency hides behind the arithmetic."""
    def run(kind, start, n, c):
        first = start + n - 1 if reverse else start
        g = load(kind, first)
        if n == 1:
            return row(kind, first, g, c)

        def body(j, cg):
            c, g = cg
            i = start + n - 1 - j if reverse else start + j
            g_next = load(kind, jnp.maximum(i - 1, start) if reverse else jnp.minimum(i + 1, start + n - 1))
            return row(kind, i, g, c), g_next
        return jax.lax.fori_loop(0, n, body, (c, g))[0]

    for seg in (PLAN[::-1] if reverse else PLAN):
        if seg[0] == "units":
            _, s0, nu, per, sub = seg

            def unit(u, c, s0=s0, nu=nu, per=per, sub=sub):
                base = s0 + per * (nu - 1 - u if reverse else u)
                for kind, off, n in (sub[::-1] if reverse else sub):
                    c = run(kind, base + off, n, c)
                return c
            carry = jax.lax.fori_loop(0, nu, unit, carry)
        else:
            carry = run(*seg, carry)
    return carry


def _kernel(dt, FAC_KD_M, FAC_KD_H, v_ref, m_ref, h_ref, n_ref, mk_ref, hk_ref, ve_ref, i0_ref, g0_ref, c_ref, tab_ref,
            vo, mo, ho, no, mko, hko, cp_ref, dp_ref):
    dtype = v_ref.dtype
    mfac = TABLES[0].mfac

    def lookup(v):
        xi = jnp.clip((v + 100.0) * mfac, 0.0, 400.0)
        i = jnp.minimum(jnp.floor(xi), 399.0)
        th = xi - i
        i = i.astype(jnp.int32)

        def f(k):
            j = 2 * (k * NT + i)
            return tab_ref[j] + th * tab_ref[j + 1]  # lo + th * (hi - lo)
        return f

    def row_v(i):  # (membrane, intracellular) potential at row i: intracellular adds Ve on the collateral
        v = v_ref[i, :]
        j = jnp.maximum(i - C0, 0)
        return v, v + jnp.where(i >= C0, ve_ref[j, :], 0.0)

    def gates(kind, i):
        refs = {SOMA: (), NA: (m_ref, h_ref), FULL: (m_ref, h_ref, n_ref, mk_ref, hk_ref)}[kind]
        return tuple(r[i, :] for r in refs)

    def fwd_load(kind, i):  # gates and per-row constants: cfac cl cu [gl gna [gkv gkd]]
        cols = {SOMA: (0, 1, 2), NA: (0, 1, 2, 3, 4), FULL: (0, 1, 2, 3, 4, 5, 6)}[kind]
        return gates(kind, i), tuple(c_ref[i, k] for k in cols)

    # The forward sweep also loads the potentials two rows ahead (they don't depend on the recurrence).
    def fwd(kind, i, g, carry):
        vi_prev, (v, vi), (v_nx, vi_nx), cp_prev, dp_prev = carry
        nxt2 = row_v(jnp.minimum(i + 2, NN - 1))
        gt, cs = g
        cfac, cl, cu = cs[:3]
        if kind == SOMA:
            iion, gion = i0_ref[...], g0_ref[...]
        elif kind == NA:  # gkv = gkd = 0 and gl = 0: the dropped terms were exact zeros
            m, h = gt
            gl, gna_b = cs[3:]
            gna = gna_b * m * m * m * h
            # adding gl (a zero) keeps these sums, not bare products: the compiler can't fuse a product
            # into the next sum (an FMA, rounded once), so the rounding stays FULL's
            iion = gna * (v - mech.AXON_ENA) + gl
            gion = gna + gl
        else:
            gl, gna_b, gkv_b, gkd_b = cs[3:]
            m, h, n, mk, hk = gt
            gna = gna_b * m * m * m * h
            gkv = gkv_b * n
            gkd = gkd_b * mk * hk
            iion = gl * (v - mech.AXON_EL) + gna * (v - mech.AXON_ENA) + (gkv + gkd) * (v - mech.AXON_EK)
            gion = gl + gna + gkv + gkd
        rhs = -iion + cu * (vi_nx - vi) + cl * (vi_prev - vi)
        diag = cfac + gion + cl + cu
        mm = diag + cl * cp_prev           # diag - lower * cp, lower = -cl
        # one division instead of two (float64 divisions are the dearest ops on a consumer GPU):
        # cp and dp each pick up one more rounding, ~1e-16 relative
        r = 1.0 / mm
        cp = -cu * r                       # upper / m, upper = -cu
        dp = (rhs + cl * dp_prev) * r
        cp_ref[i, :] = cp
        dp_ref[i, :] = dp
        return vi, (v_nx, vi_nx), nxt2, cp, dp

    z = jnp.zeros(v_ref.shape[1:], dtype)
    _sweep(fwd, fwd_load, (z, row_v(0), row_v(1), z, z), reverse=False)

    def row_b(i):
        return dp_ref[i, :], cp_ref[i, :], v_ref[i, :]

    cn = lambda y, yinf, r: y + (-jnp.expm1(r)) * (yinf - y)  # r = -dt / tau
    ck = lambda y, yinf, fac: y + fac * (yinf - y)  # constant tau: the factor is a constant

    def rates(*taus):
        """-dt / tau for each tau with one division for the row: a = -dt / (t1 t2 ..), then -dt / t_i is a times
        the other taus. Each picks up a few roundings (~1e-16 relative) and the row saves one float64 division
        per gate after the first."""
        if len(taus) == 1:
            return (-dt / taus[0],)
        prod = functools.reduce(lambda p, t: p * t, taus)
        a = -dt / prod
        return tuple(a * functools.reduce(lambda p, t: p * t, taus[:j] + taus[j + 1:]) for j in range(len(taus)))

    # The backward sweep loads the next row's dp, cp, v while it works on this one. Writing the state
    # in place is safe: row i's inputs were all read before row i is written.
    def bwd(kind, i, gt, carry):
        x_next, (dp, cp, v) = carry
        nxt = row_b(jnp.maximum(i - 1, 0))
        x = dp - cp * x_next
        vn = v + x
        vo[i, :] = vn
        if kind != SOMA:
            f = lookup(vn)
            m, h = gt[:2]
            r = rates(*(f(k) for k in ((K_TAUM, K_TAUH, K_TAUN) if kind == FULL else (K_TAUM, K_TAUH))))
            mo[i, :] = cn(m, f(K_MINF), r[0])
            ho[i, :] = cn(h, f(K_HINF), r[1])
            if kind == FULL:
                n, mk, hk = gt[2:]
                no[i, :] = cn(n, f(K_NINF), r[2])
                mko[i, :] = ck(mk, f(K_MKINF), FAC_KD_M)
                hko[i, :] = ck(hk, f(K_HKINF), FAC_KD_H)
        return x, nxt

    _sweep(bwd, gates, (z, row_b(NN - 1)), reverse=True)


@functools.lru_cache(maxsize=None)
def _call(lanes, dtype, dt, interpret=False):
    """The six state arrays are updated in place (outputs 0-5 alias inputs 0-5): the backward sweep
    reads row i before it writes it. Without the aliasing XLA copies each new (NN, lanes) array back
    into the scan carry after every step, 6 x 2 x NN x lanes x 8 bytes (~340 MB a step at 256
    copies). Nothing may read the old arrays after the call, or XLA copies them first instead
    (``network.make_step`` reads the somas it needs before)."""
    row = pl.BlockSpec((NN, BLK), lambda j: (0, j))
    vec = pl.BlockSpec((BLK,), lambda j: (j,))
    col = pl.BlockSpec((NCOL, BLK), lambda j: (0, j))
    full_c = pl.BlockSpec((NN, 8), lambda j: (0, 0))
    full_t = pl.BlockSpec((8 * NT * 2,), lambda j: (0,))
    sds = jax.ShapeDtypeStruct((NN, lanes), dtype)
    fac = [float(-np.expm1(-dt / tau)) for tau in (mech.KD_TAU_M, mech.KD_TAU_H)]
    return pl.pallas_call(functools.partial(_kernel, dt, *fac), grid=(pl.cdiv(lanes, BLK),),
                          in_specs=[row] * 6 + [col, vec, vec, full_c, full_t],
                          out_specs=[row] * 8, out_shape=[sds] * 8, input_output_aliases={k: k for k in range(6)},
                          compiler_params=None if interpret or WARPS is None else pl_triton.CompilerParams(num_warps=WARPS),
                          interpret=interpret)


def _interpret():
    """Off a GPU the kernel runs in Pallas' interpret mode (slow; for checks on the CPU)."""
    return jax.default_backend() != "gpu"


def cable_step(s, i_soma_nA, gA, gG, ve_coll, dt):
    """Same contract as ``cable.step``."""
    v = s["v"]
    dtype, lanes = v.dtype, v.shape[1]
    ks = float(1e2 / G.area[G.soma])
    si, sg = cable.soma_current(s)
    v0 = v[0]
    i0 = si + ks * (gA * (v0 - 0.0) + gG * (v0 + 80.0) - i_soma_nA)
    g0 = sg + ks * (gA + gG)
    ve = jnp.zeros((NCOL, lanes), dtype) if ve_coll is None else ve_coll
    outs = _call(lanes, jnp.dtype(dtype), float(dt), _interpret())(v, s["m"], s["h"], s["n"], s["mk"], s["hk"], ve, i0, g0,
                                                      _consts(dtype, dt), jnp.asarray(_tab(np.dtype(dtype))))
    vn, m, h, n, mk, hk = outs[:6]
    out = dict(v=vn, m=m, h=h, n=n, mk=mk, hk=hk)
    out.update(cable.soma_gates(s, vn[0], dt))
    return out


# -- tridiagonal solve only (currents and gates stay in XLA, fully parallel over rows) ---------------
def _thomas_kernel(lo_ref, up_ref, d_ref, r_ref, x_ref, cp_ref):
    """x = A^-1 r for A = tridiag(lo, d, up) along axis 0; lo/up are per-row constants. Each sweep
    loads the next row while it works on this one (the loads don't depend on the recurrence)."""
    n = d_ref.shape[0]
    z = jnp.zeros(d_ref.shape[1:], d_ref.dtype)

    def fwd(i, carry):
        cp_prev, dp_prev, d, r = carry
        j = jnp.minimum(i + 1, n - 1)
        d_next, r_next = d_ref[j, :], r_ref[j, :]
        a, c = lo_ref[i], up_ref[i]
        m = d - a * cp_prev
        cp = c / m
        dp = (r - a * dp_prev) / m
        cp_ref[i, :] = cp
        x_ref[i, :] = dp
        return cp, dp, d_next, r_next

    jax.lax.fori_loop(0, n, fwd, (z, z, d_ref[0, :], r_ref[0, :]))

    def bwd(k, carry):
        x_next, cp, dp = carry
        i = n - 1 - k
        j = jnp.maximum(i - 1, 0)
        cp_n, dp_n = cp_ref[j, :], x_ref[j, :]
        x = dp - cp * x_next
        x_ref[i, :] = x
        return x, cp_n, dp_n

    jax.lax.fori_loop(0, n, bwd, (z, cp_ref[n - 1, :], x_ref[n - 1, :]))


@functools.lru_cache(maxsize=None)
def _thomas_call(n, lanes, dtype, blk):
    row = pl.BlockSpec((n, blk), lambda j: (0, j))
    const = pl.BlockSpec((n,), lambda j: (0,))
    sds = jax.ShapeDtypeStruct((n, lanes), dtype)
    return pl.pallas_call(_thomas_kernel, grid=(pl.cdiv(lanes, blk),), in_specs=[const, const, row, row],
                          out_specs=[row, row], out_shape=[sds, sds])


def thomas(lower, diag, upper, rhs, blk=BLK):
    """Drop-in for ``cable.thomas`` (lower/upper may be (n,) or (n, 1) per-row constants)."""
    n, lanes = diag.shape
    lo = jnp.reshape(lower[:, 0] if lower.ndim == 2 else lower, (n,))
    up = jnp.reshape(upper[:, 0] if upper.ndim == 2 else upper, (n,))
    x, _ = _thomas_call(n, lanes, jnp.dtype(diag.dtype), blk)(lo, up, diag, rhs)
    return x
