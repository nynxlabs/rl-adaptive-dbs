# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The single-compartment cells (interneuron, STN, GPe/GPi, thalamus) and the shared membrane step.

Geometry and channel densities are the authors' (Cortical_Basal_Ganglia_Cell_Classes.py and the
mod files). Each ``*_step`` takes the state at t_n, the electrode current (nA, inward positive:
IClamps, noise, GPe DBS) and the synaptic conductances R (uS) of the AMPA (E = 0 mV) and GABAa
(E = -80 mV) point processes, and returns the state at t_{n+1}, plus what NEURON would have
assigned during the step (for the LFP: the synaptic currents use v_n).
"""
from __future__ import annotations

import math

import jax.numpy as jnp

from . import mech

E_AMPA, E_GABAA = 0.0, -80.0


def area(L, diam):
    return math.pi * L * diam  # um2, one segment


# soma geometry (L, diam, cm) per class default_parameters
INTERNEURON = dict(L=35.0, diam=25.0, cm=1.0)
STN_GEOM = dict(L=60.0, diam=60.0, cm=1.0)
GP_GEOM = dict(L=60.0, diam=60.0, cm=1.0)
THAL_GEOM = dict(L=100.0, diam=100.0, cm=100.0)


def membrane_update(v, i_ion, g_ion, i_inj, gA, gG, geom, dt):
    """Backward Euler for one isopotential segment: NEURON's d*dv = rhs with currents linear in v."""
    A = area(geom["L"], geom["diam"])
    k = 1e2 / A  # nA -> mA/cm2
    i_syn = gA * (v - E_AMPA) + gG * (v - E_GABAA)
    rhs = -i_ion + k * (i_inj - i_syn)
    d = 1e-3 * geom["cm"] / dt + g_ion + k * (gA + gG)
    return v + rhs / d


# -- interneuron (Pospischil 2008 fast-spiking): leak + Na + K ----------------------------------------
IN_G = dict(gl=0.00015, el=-70.0, gna=0.05, ena=50.0, gk=0.01, ek=-100.0)


def interneuron_init(v):
    z = jnp.zeros_like(v)
    return dict(v=v, m=z, h=z, n=z)  # the mod files' INITIAL: m = h = n = 0


def interneuron_step(s, i_inj, gA, gG, dt):
    v, p = s["v"], IN_G
    gna = p["gna"] * s["m"] ** 3 * s["h"]
    gk = p["gk"] * s["n"] ** 4
    i_ion = p["gl"] * (v - p["el"]) + gna * (v - p["ena"]) + gk * (v - p["ek"])
    vn = membrane_update(v, i_ion, p["gl"] + gna + gk, i_inj, gA, gG, INTERNEURON, dt)
    na, k = mech.POSP_NA(vn), mech.POSP_K(vn)
    return dict(v=vn, m=mech.cnexp_ab(s["m"], na["am"], na["bm"], dt), h=mech.cnexp_ab(s["h"], na["ah"], na["bh"], dt),
                n=mech.cnexp_ab(s["n"], k["an"], k["bn"], dt))


# -- STN (Otsuka 2004) ---------------------------------------------------------------------------------
def stn_init(v):
    r = mech.stn_rates(v)
    cai = jnp.full_like(v, mech.CAI0)
    c2 = mech.stn_ca_rates(cai)
    return dict(v=v, m=r["m_inf"], h=r["h_inf"], n=r["n_inf"], p=r["p_inf"], q=r["q_inf"], c=r["c_inf"],
                d1=r["d1_inf"], d2=c2["d2_inf"], cai=cai, a=r["a_inf"], b=r["b_inf"], r=c2["r_inf"])


def stn_step(s, i_inj, gA, gG, dt):
    P, v = mech.STN, s["v"]
    eca = mech.e_ca(s["cai"])
    g_na = P["gnabar"] * s["m"] ** 3 * s["h"]
    g_kd = P["gkdrbar"] * s["n"] ** 4
    g_ka = P["gkabar"] * s["a"] ** 2 * s["b"]
    g_kahp = P["gkcabar"] * s["r"] ** 2
    g_cat = P["gcatbar"] * s["p"] ** 2 * s["q"]
    g_cal = P["gcalbar"] * s["c"] ** 2 * s["d1"] * s["d2"]
    ica = (g_cat + g_cal) * (v - eca)
    i_ion = g_na * (v - mech.E_NA_HH) + (g_kd + g_ka + g_kahp) * (v - mech.E_K_HH) + ica + P["gl"] * (v - P["el"])
    g_ion = g_na + g_kd + g_ka + g_kahp + g_cat + g_cal + P["gl"]
    vn = membrane_update(v, i_ion, g_ion, i_inj, gA, gG, STN_GEOM, dt)
    # DERIVATIVE states, in the mod file's order (cnexp, new v; ica from the BREAKPOINT at v_n)
    r = mech.stn_rates(vn)
    out = dict(v=vn)
    for x in ("h", "m", "n", "p", "q"):
        out[x] = mech.cnexp(s[x], r[x + "_inf"], r["tau_" + x], dt)
    c2 = mech.stn_ca_rates(s["cai"])  # evaluate_fct2(cai) before cai moves
    out["c"] = mech.cnexp(s["c"], r["c_inf"], r["tau_c"], dt)
    out["d1"] = mech.cnexp(s["d1"], r["d1_inf"], r["tau_d1"], dt)
    out["d2"] = mech.cnexp(s["d2"], c2["d2_inf"], P["tau_d2"], dt)
    out["cai"] = _cai_step(s["cai"], ica, area(STN_GEOM["L"], STN_GEOM["diam"]), P, dt)
    out["a"] = mech.cnexp(s["a"], r["a_inf"], r["tau_a"], dt)
    out["b"] = mech.cnexp(s["b"], r["b_inf"], r["tau_b"], dt)
    out["r"] = mech.cnexp(s["r"], c2["r_inf"], P["tau_r"], dt)
    return out


def _cai_step(cai, ica, A, P, dt):
    """cai' = caGain*(-ica*area*1e-11/(2*FARADAY*vol) - kca*cai), cnexp (linear in cai)."""
    src = P["caGain"] * (-ica * A * 1e-11 / (2 * mech.FARADAY * P["vol"]))
    B = -P["caGain"] * P["kca"]
    return cai + (-math.expm1(dt * B)) * (-src / B - cai)  # dt * B is a constant


# -- GPe / GPi (Terman 2002) -----------------------------------------------------------------------------
def gp_init(v):
    cai = jnp.full_like(v, mech.CAI0)
    r = mech.gp_rates(v, cai)
    return dict(v=v, m=r["m_inf"], h=r["h_inf"], n=r["n_inf"], p=r["p_inf"], q=r["q_inf"], cai=cai, r=r["r_inf"])


def gp_step(s, i_inj, gA, gG, dt):
    P, v = mech.GP, s["v"]
    eca = mech.e_ca(s["cai"])
    g_na = P["gnabar"] * s["m"] ** 3 * s["h"]
    g_kd = P["gkdrbar"] * s["n"] ** 4
    g_kahp = P["gkcabar"] * s["r"] ** 2
    g_cat = P["gcatbar"] * s["p"] ** 2 * s["q"]
    ica = g_cat * (v - eca)
    i_ion = g_na * (v - mech.E_NA_HH) + (g_kd + g_kahp) * (v - mech.E_K_HH) + ica + P["gl"] * (v - P["el"])
    g_ion = g_na + g_kd + g_kahp + g_cat + P["gl"]
    vn = membrane_update(v, i_ion, g_ion, i_inj, gA, gG, GP_GEOM, dt)
    r = mech.gp_rates(vn, s["cai"])  # evaluate_fct(v): r_inf from the cai before this step's update
    out = dict(v=vn)
    for x in ("h", "m", "n", "p", "q"):
        out[x] = mech.cnexp(s[x], r[x + "_inf"], r["tau_" + x], dt)
    out["cai"] = _cai_step(s["cai"], ica, area(GP_GEOM["L"], GP_GEOM["diam"]), P, dt)
    out["r"] = mech.cnexp(s["r"], r["r_inf"], P["tau_r"], dt)
    return out


# -- thalamus (Rubin & Terman 2004) -------------------------------------------------------------------------
TH_G = dict(gl=0.005, el=-70.0, gna=0.3, ena=50.0, gk=0.5, ek=-90.0, gt=0.5, et=0.0)


def thalamic_init(v):
    nak, t = mech.THAL_NAK(v), mech.THAL_T(v)
    return dict(v=v, h=nak["h_inf"], r=t["r_inf"], m_inf=nak["m_inf"], p_inf=t["p_inf"])


def thalamic_step(s, i_inj, gA, gG, dt):
    """m_inf and p_inf enter the BREAKPOINT as the values the last state update left (at v_n)."""
    v, p = s["v"], TH_G
    g_na = p["gna"] * s["m_inf"] ** 3 * s["h"]
    g_k = p["gk"] * (0.75 * (1 - s["h"])) ** 4
    g_t = p["gt"] * s["p_inf"] ** 2 * s["r"]
    i_ion = p["gl"] * (v - p["el"]) + g_na * (v - p["ena"]) + g_k * (v - p["ek"]) + g_t * (v - p["et"])
    vn = membrane_update(v, i_ion, p["gl"] + g_na + g_k + g_t, i_inj, gA, gG, THAL_GEOM, dt)
    nak, t = mech.THAL_NAK(vn), mech.THAL_T(vn)
    return dict(v=vn, h=mech.cnexp(s["h"], nak["h_inf"], nak["tau_h"], dt),
                r=mech.cnexp(s["r"], t["r_inf"], t["tau_r"], dt), m_inf=nak["m_inf"], p_inf=t["p_inf"])
