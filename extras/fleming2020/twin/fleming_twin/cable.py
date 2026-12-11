# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The cortical pyramidal cell: Pospischil soma + Foust axon cable with the extracellular collateral.

Morphology (Cortical_Neuron in Cortical_Basal_Ganglia_Cell_Classes.py, default_parameters): an
unbranched chain soma(1) - AIS(5) - 10 x [myelin(11) - node(1)] - collateral(11), Ra 150 ohm cm,
137 segment nodes. NEURON also has a zero-area node at every section's 1-end; one joining two
sections carries no membrane current, so it's eliminated exactly here (the two half-segment
resistances in series), and the collateral's free 1-end node, which nothing reads, is dropped.
Each segment's area is pi*diam*L/nseg, as NEURON's nrn_area_ri computes it without 3-d points.

The collateral's ``extracellular`` mechanism (default 2 layers, xg = 1e9 S/cm2, xraxial = 1e9
MOhm/cm, xc = 0) pins vext to e_extracellular to ~1e-9 mV, and ``xtra`` sets that to
is * rx * 1e6 (mV) at the middle of the step. So the stimulus enters as the activating
function: an axial current G * (Ve_j - Ve_i) between neighbours, Ve = 0 off the collateral, with
the same tridiagonal matrix NEURON has for the membrane potential.

Layout: every per-node array is (NNODE, lanes); a lane is one neuron of one copy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

from . import mech

RA = 150.0
SOMA = dict(L=35.0, diam=25.0, nseg=1, cm=1.0)
AIS = dict(L=20.0, diam=1.2, nseg=5, cm=0.8, gl=3.3e-5, gna=4000e-4, gkv=20e-4, gkd=0.015)
MYELIN = dict(L=500.0, diam=1.4, nseg=11, cm=0.04, gl=0.0, gna=10e-4, gkv=0.0, gkd=0.0)
NODE = dict(L=2.0, diam=1.2, nseg=1, cm=0.8, gl=0.02, gna=2800e-4, gkv=5e-4, gkd=0.0072)
COLLATERAL = dict(L=500.0, diam=0.5, nseg=11, cm=0.8, gl=3.33333e-5, gna=1333.33333e-4, gkv=10e-4, gkd=0.006)
N_AXON_SECTIONS = 10
SOMA_G = dict(gl=0.1e-3, el=-70.0, gna=50e-3, ena=50.0, gk=5e-3, ek=-100.0, gm=7e-5)


@dataclass(frozen=True)
class Geometry:
    names: tuple          # node labels
    area: np.ndarray      # um2
    cm: np.ndarray        # uF/cm2
    G: np.ndarray         # uS between node i and i+1 (len NNODE-1)
    gl: np.ndarray
    gna: np.ndarray
    gkv: np.ndarray
    gkd: np.ndarray
    soma: int
    middle_node: int      # node[5](0.5): spike source to the interneurons
    collateral: np.ndarray  # the 11 collateral nodes
    collateral_mid: int   # collateral(0.5): spike source to the STN

    @property
    def n(self):
        return len(self.names)


def build_geometry(num_axon=N_AXON_SECTIONS) -> Geometry:
    secs = [("soma", SOMA)]
    for i in range(num_axon):
        if i == 0:
            secs.insert(1, ("ais", AIS))
        secs += [("myelin%d" % i, MYELIN), ("node%d" % i, NODE)]
    secs.append(("collateral", COLLATERAL))
    names, area, cm, gl, gna, gkv, gkd, G = [], [], [], [], [], [], [], []
    prev_half_r = None  # half-segment resistance on the parent side of the next connection
    for name, s in secs:
        dx = s["L"] / s["nseg"]
        half_r = 1e-2 * RA * (dx / 2) / (math.pi * s["diam"] ** 2 / 4)  # MOhm
        for j in range(s["nseg"]):
            if prev_half_r is not None:
                G.append(1.0 / (prev_half_r + half_r))
            prev_half_r = half_r
            names.append("%s_%d" % (name, j))
            area.append(math.pi * s["diam"] * dx)
            cm.append(s["cm"])
            for lst, key in ((gl, "gl"), (gna, "gna"), (gkv, "gkv"), (gkd, "gkd")):
                lst.append(s.get(key, 0.0))
    names = tuple(names)
    coll = np.array([i for i, n in enumerate(names) if n.startswith("collateral_")])
    return Geometry(names=names, area=np.array(area), cm=np.array(cm), G=np.array(G), gl=np.array(gl),
                    gna=np.array(gna), gkv=np.array(gkv), gkd=np.array(gkd), soma=0,
                    middle_node=names.index("node%d_0" % int(num_axon / 2.0)), collateral=coll,
                    collateral_mid=int(coll[len(coll) // 2]))


GEOM = build_geometry()
NNODE = GEOM.n


def init(v_axon, v_soma, lanes, dtype=jnp.float64):
    """INITIAL blocks: Foust gates at their steady state for each node's v; Pospischil soma
    m = h = n = 0 and p = p_inf(v). ``v_axon`` sets every node but the soma."""
    v = jnp.full((NNODE, lanes), v_axon, dtype).at[GEOM.soma].set(v_soma)
    na, kv, kd = mech.FOUST_NA(v), mech.FOUST_KV(v), mech.FOUST_KD(v)
    z = jnp.zeros((lanes,), dtype)
    return dict(v=v, m=na["m_inf"], h=na["h_inf"], n=kv["n_inf"], mk=kd["m_inf"], hk=kd["h_inf"],
                sm=z, sh=z, sn=z, sp=mech.POSP_M(v[GEOM.soma])["p_inf"])


def _consts(dtype, dt):
    g = GEOM
    k = 1e2 / g.area
    cl = np.zeros(g.n); cu = np.zeros(g.n)
    cl[1:] = k[1:] * g.G       # coupling to node i-1, in node i's row (mA/cm2 per mV)
    cu[:-1] = k[:-1] * g.G     # coupling to node i+1
    f = lambda x: jnp.asarray(x, dtype)[:, None]
    return dict(cfac=f(1e-3 * g.cm / dt), cl=f(cl), cu=f(cu), gl=f(g.gl), gna=f(g.gna), gkv=f(g.gkv), gkd=f(g.gkd),
                k_soma=float(1e2 / g.area[g.soma]))


def thomas(lower, diag, upper, rhs):
    """Tridiagonal solve along axis 0 (reference implementation: lax.scan over nodes)."""
    def fwd(carry, x):
        cp, dp = carry
        a, b, c, r = x
        m = b - a * cp
        cn = c / m
        dn = (r - a * dp) / m
        return (cn, dn), (cn, dn)
    z = jnp.zeros_like(diag[0])
    _, (cp, dp) = jax.lax.scan(fwd, (z, z), (lower, diag, upper, rhs))

    def bwd(xn, x):
        c, d = x
        xi = d - c * xn
        return xi, xi
    _, xs = jax.lax.scan(bwd, z, (cp, dp), reverse=True)
    return xs


def soma_current(s):
    """Pospischil soma: ionic current density (mA/cm2) and its conductance at v_n (lanes,)."""
    vs, P = s["v"][0], SOMA_G
    sgna = P["gna"] * s["sm"] ** 3 * s["sh"]
    sgk = P["gk"] * s["sn"] ** 4
    sgm = P["gm"] * s["sp"]
    si = P["gl"] * (vs - P["el"]) + sgna * (vs - P["ena"]) + (sgk + sgm) * (vs - P["ek"])
    return si, P["gl"] + sgna + sgk + sgm


def currents(s, c):
    """Ionic current density (mA/cm2) and its conductance at v_n for every node."""
    v = s["v"]
    gna = c["gna"] * s["m"] ** 3 * s["h"]
    gkv = c["gkv"] * s["n"]
    gkd = c["gkd"] * s["mk"] * s["hk"]
    i = c["gl"] * (v - mech.AXON_EL) + gna * (v - mech.AXON_ENA) + (gkv + gkd) * (v - mech.AXON_EK)
    g = c["gl"] + gna + gkv + gkd
    # the soma node carries the Pospischil channels instead
    si, sg = soma_current(s)
    return i.at[0].set(si), g.at[0].set(sg)


def step(s, i_soma_nA, gA, gG, ve_coll, dt, solve=thomas):
    """One step. i_soma_nA: electrode current into the soma (lanes,); gA, gG: soma synaptic
    conductances (uS); ve_coll: (11, lanes) extracellular potential at the collateral nodes (mV),
    or None without DBS."""
    dtype = s["v"].dtype
    c = _consts(dtype, dt)
    v = s["v"]
    i_ion, g_ion = currents(s, c)
    ks = c["k_soma"]
    i_ion = i_ion.at[0].add(ks * (gA * (v[0] - 0.0) + gG * (v[0] + 80.0) - i_soma_nA))
    g_ion = g_ion.at[0].add(ks * (gA + gG))
    vi = v if ve_coll is None else v.at[GEOM.collateral].add(ve_coll)  # intracellular potential
    dvi_dn = jnp.zeros_like(v).at[:-1].set(vi[1:] - vi[:-1])  # v_{i+1} - v_i
    dvi_up = jnp.zeros_like(v).at[1:].set(vi[:-1] - vi[1:])   # v_{i-1} - v_i
    rhs = -i_ion + c["cu"] * dvi_dn + c["cl"] * dvi_up
    diag = c["cfac"] + g_ion + c["cl"] + c["cu"]
    dv = solve(jnp.broadcast_to(-c["cl"], v.shape), diag, jnp.broadcast_to(-c["cu"], v.shape), rhs)
    vn = v + dv
    return gates(s, vn, dt)


def gates(s, vn, dt):
    na, kv, kd = mech.FOUST_NA(vn), mech.FOUST_KV(vn), mech.FOUST_KD(vn)
    out = dict(v=vn, m=mech.cnexp(s["m"], na["m_inf"], na["tau_m"], dt), h=mech.cnexp(s["h"], na["h_inf"], na["tau_h"], dt),
               n=mech.cnexp(s["n"], kv["n_inf"], kv["tau_n"], dt), mk=mech.cnexp(s["mk"], kd["m_inf"], mech.KD_TAU_M, dt),
               hk=mech.cnexp(s["hk"], kd["h_inf"], mech.KD_TAU_H, dt))
    out.update(soma_gates(s, vn[0], dt))
    return out


def soma_gates(s, vs, dt):
    na_s, k_s, m_s = mech.POSP_NA(vs), mech.POSP_K(vs), mech.POSP_M(vs)
    return dict(sm=mech.cnexp_ab(s["sm"], na_s["am"], na_s["bm"], dt), sh=mech.cnexp_ab(s["sh"], na_s["ah"], na_s["bh"], dt),
                sn=mech.cnexp_ab(s["sn"], k_s["an"], k_s["bn"], dt), sp=mech.cnexp(s["sp"], m_s["p_inf"], m_s["tau_p"], dt))
