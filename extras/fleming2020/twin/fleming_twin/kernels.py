# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""GPU kernel for the cortical cable step (Pallas, Triton backend).

``cable.step`` in plain JAX solves the 137-node tridiagonal system with two ``lax.scan`` sweeps,
which on a GPU become hundreds of tiny kernel launches per step. Here one kernel does the axon's
part of a step for a block of lanes: the Foust currents, the forward sweep, the backward sweep and
the gate updates, row by row. The soma row's Pospischil current and gates (one row) stay in XLA.

The arithmetic is the same as ``cable.step`` (same tables, same formulas), so float64 results agree
with it to rounding; ``tests/test_twin.py`` (Pallas vs XLA, GPU only) checks that.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import cable, mech

BLK = 128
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

    def row_g(i):  # gates and per-row constants of row i
        return ((m_ref[i, :], h_ref[i, :], n_ref[i, :], mk_ref[i, :], hk_ref[i, :]),
                tuple(c_ref[i, k] for k in range(7)))

    # Both sweeps load the rows they will need next while they work on this one: those loads don't
    # depend on the recurrence, so their latency hides behind its arithmetic.
    def fwd(i, carry):
        vi_prev, (v, vi), (v_nx, vi_nx), (gt, cs), cp_prev, dp_prev = carry
        nxt2 = row_v(jnp.minimum(i + 2, NN - 1))
        nxt_g = row_g(jnp.minimum(i + 1, NN - 1))
        cfac, cl, cu, gl, gna_b, gkv_b, gkd_b = cs
        m, h, n, mk, hk = gt
        gna = gna_b * m * m * m * h
        gkv = gkv_b * n
        gkd = gkd_b * mk * hk
        iax = gl * (v - mech.AXON_EL) + gna * (v - mech.AXON_ENA) + (gkv + gkd) * (v - mech.AXON_EK)
        gax = gl + gna + gkv + gkd
        soma = i == 0
        iion = jnp.where(soma, i0_ref[...], iax)
        gion = jnp.where(soma, g0_ref[...], gax)
        rhs = -iion + cu * (vi_nx - vi) + cl * (vi_prev - vi)
        diag = cfac + gion + cl + cu
        mm = diag + cl * cp_prev           # diag - lower * cp, lower = -cl
        cp = -cu / mm                      # upper / m, upper = -cu
        dp = (rhs + cl * dp_prev) / mm
        cp_ref[i, :] = cp
        dp_ref[i, :] = dp
        return vi, (v_nx, vi_nx), nxt2, nxt_g, cp, dp

    z = jnp.zeros(v_ref.shape[1:], dtype)
    jax.lax.fori_loop(0, NN, fwd, (z, row_v(0), row_v(1), row_g(0), z, z))

    def row_b(i):
        return dp_ref[i, :], cp_ref[i, :], v_ref[i, :], m_ref[i, :], h_ref[i, :], n_ref[i, :], mk_ref[i, :], hk_ref[i, :]

    def bwd(k, carry):
        x_next, cur = carry
        i = NN - 1 - k
        nxt = row_b(jnp.maximum(i - 1, 0))
        dp, cp, v, m, h, n, mk, hk = cur
        x = dp - cp * x_next
        vn = v + x
        f = lookup(vn)
        cn = lambda y, yinf, tau: y + (-jnp.expm1(-dt / tau)) * (yinf - y)
        ck = lambda y, yinf, fac: y + fac * (yinf - y)  # constant tau: the factor is a constant
        vo[i, :] = vn
        mo[i, :] = cn(m, f(K_MINF), f(K_TAUM))
        ho[i, :] = cn(h, f(K_HINF), f(K_TAUH))
        no[i, :] = cn(n, f(K_NINF), f(K_TAUN))
        mko[i, :] = ck(mk, f(K_MKINF), FAC_KD_M)
        hko[i, :] = ck(hk, f(K_HKINF), FAC_KD_H)
        return x, nxt

    jax.lax.fori_loop(0, NN, bwd, (z, row_b(NN - 1)))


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
