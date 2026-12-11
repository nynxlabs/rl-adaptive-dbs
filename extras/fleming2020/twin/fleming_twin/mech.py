# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Ion channels of the Fleming 2020 network, ported from the authors' NMODL files (.upstream/*.mod).

Integration follows NEURON's fixed-step method exactly as the authors ran it:

- currents are evaluated with the voltage at the start of the step (NEURON's BREAKPOINT), and the
  membrane equation is solved backward Euler with the currents linearised in v (all currents here
  are linear in v once the gates are fixed, so this is the exact implicit step);
- gates are then advanced with NMODL's ``cnexp`` using the new voltage,
  ``x += (1 - exp(-dt/tau)) * (x_inf - x)``, in the order the DERIVATIVE block lists them;
- where a mod file declares ``TABLE ... FROM -100 TO 100 WITH 400`` NEURON uses a 401-point table
  with linear interpolation (clamped to the end values), not the formula: ``Table`` does the same.
  pSTN.mod and pGPeA.mod have no TABLE, so they use the formulas directly.

Units are NEURON's: mV, ms, mA/cm2, S/cm2, uF/cm2, um, nA, uS.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

# -- NEURON TABLE emulation ------------------------------------------------------------------------


class Table:
    """NMODL ``TABLE a, b, ... FROM tmin TO tmax WITH n``: values at tmin + i*(tmax-tmin)/n,
    i = 0..n, linear interpolation between them, the end values outside the range."""

    def __init__(self, fns: dict, tmin: float = -100.0, tmax: float = 100.0, n: int = 400):
        self.names = list(fns)
        self.tmin, self.n = float(tmin), int(n)
        dx = (tmax - tmin) / n
        self.mfac = 1.0 / dx
        x = tmin + dx * np.arange(n + 1)
        self.data = np.stack([np.asarray(fns[k](x), dtype=np.float64) for k in self.names])  # (k, n+1)

    def __call__(self, v):
        dtype = v.dtype
        data = jnp.asarray(self.data, dtype)
        xi = (v - self.tmin) * self.mfac
        i = jnp.clip(jnp.floor(xi), 0, self.n - 1).astype(jnp.int32)
        theta = xi - i.astype(dtype)
        out = {}
        for k, name in enumerate(self.names):
            t = data[k]
            lo, hi = t[i], t[i + 1]
            val = lo + theta * (hi - lo)
            val = jnp.where(xi <= 0.0, t[0], jnp.where(xi >= self.n, t[self.n], val))
            out[name] = val
        return out


def vtrap(x, y):
    """The mod files' vtrap(x, y) = x / (exp(x/y) - 1), with its small-|x/y| branch."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x / y) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        big = x / (np.exp(x / y) - 1.0)
    return np.where(small, y * (1.0 - x / y / 2.0), big)


def cnexp(x, x_inf, tau, dt):
    """NMODL cnexp for x' = (x_inf - x)/tau. NEURON computes 1 - exp(-dt/tau); -expm1 is the same
    number in float64 (to rounding) and keeps the slow gates (tau up to 1500 ms) exact in float32."""
    return x + (-jnp.expm1(-dt / tau)) * (x_inf - x)


def cnexp_ab(x, a, b, dt):
    """NMODL cnexp for x' = a(1-x) - b x."""
    s = a + b
    return x + (-jnp.expm1(-dt * s)) * (a / s - x)


# -- Pospischil 2008 cortical pyramidal soma (Cortical_Soma_I_*.mod) and interneuron (Interneuron_I_*.mod)
V_T = -55.0


def _posp_na_tab():
    return Table({
        "am": lambda v: 0.32 * vtrap(-(v - V_T - 13), 4),
        "bm": lambda v: 0.28 * vtrap((v - V_T - 40), 5),
        "ah": lambda v: 0.128 * np.exp(-(v - V_T - 17) / 18),
        "bh": lambda v: 4 / (1 + np.exp(-(v - V_T - 40) / 5)),
    })


def _posp_k_tab():
    return Table({
        "an": lambda v: 0.032 * vtrap(-(v - V_T - 15), 5),
        "bn": lambda v: 0.5 * np.exp(-(v - V_T - 10) / 40),
    })


POSP_NA = _posp_na_tab()   # cortical_soma_i_na and interneuron_i_na share these rate functions
POSP_K = _posp_k_tab()     # cortical_soma_i_k and interneuron_i_k
TAU_MAX_M = 1000.0
POSP_M = Table({           # cortical_soma_i_m
    "p_inf": lambda v: 1 / (1 + np.exp(-(v + 35) / 10)),
    "tau_p": lambda v: TAU_MAX_M / (3.3 * np.exp((v + 35) / 20) + np.exp(-(v + 35) / 20)),
})

# -- Foust 2011 cortical axon (Cortical_Axon_I_*.mod)
Q_S = 3.209
FOUST_NA = Table({
    "m_inf": lambda v: (lambda a, b: a / (a + b))(Q_S * 0.182 * vtrap(-(v + 30), 8), Q_S * 0.124 * vtrap((v + 30), 8)),
    "tau_m": lambda v: (lambda a, b: 1 / (a + b))(Q_S * 0.182 * vtrap(-(v + 30), 8), Q_S * 0.124 * vtrap((v + 30), 8)),
    "h_inf": lambda v: 1 / (1 + np.exp((v + 60) / 6.2)),
    "tau_h": lambda v: (lambda a, b: 1 / (a + b))(Q_S * 0.028 * vtrap(-(v + 45), 6), Q_S * 0.0091 * vtrap((v + 70), 6)),
})
FOUST_KV = Table({
    "n_inf": lambda v: (lambda a, b: a / (a + b))(Q_S * 0.01 * vtrap(-(v - 30), 9), Q_S * 0.002 * vtrap((v - 30), 9)),
    "tau_n": lambda v: (lambda a, b: 1 / (a + b))(Q_S * 0.01 * vtrap(-(v - 30), 9), Q_S * 0.002 * vtrap((v - 30), 9)),
})
FOUST_KD = Table({
    "m_inf": lambda v: 1 - (1 / (1 + np.exp((v - (-43)) / 8))),
    "h_inf": lambda v: 1 - (1 / (1 + np.exp((v - (-67)) / 7.3))),
})
KD_TAU_M, KD_TAU_H = 1.0, 1500.0
AXON_ENA, AXON_EK, AXON_EL = 60.0, -90.0, -70.0

# -- Rubin & Terman 2004 thalamus (Thalamic_I_*.mod)
THAL_NAK = Table({
    "h_inf": lambda v: 1 / (1 + np.exp((v + 41) / 4)),
    "m_inf": lambda v: 1 / (1 + np.exp(-(v + 37) / 7)),
    "tau_h": lambda v: 1 / ((0.128 * np.exp(-(v + 46) / 18)) + (4 / (1 + np.exp(-(v + 23) / 5)))),
})
THAL_T = Table({
    "r_inf": lambda v: 1 / (1 + np.exp((v + 84) / 4)),
    "p_inf": lambda v: 1 / (1 + np.exp(-(v + 60) / 6.2)),
    "tau_r": lambda v: (28 + np.exp(-(v + 25) / 10.5)),
})

# -- Otsuka 2004 STN (pSTN.mod) and Terman 2002 GP (pGPeA.mod), as Hahn & McIntyre implemented them
R_GAS = 8.31441
FARADAY = 96485.3     # what nocmodl compiled into pSTN/pGPeA (NEURON 7.8 units; hoc h.FARADAY is 96485.309): the cell checks pin it
CELSIUS = 6.3         # NEURON's default; neither the authors' scripts nor PyNN change it
T_ABS = 273 + CELSIUS - 9.5
NAI, NAO, KI, KO, CAO = 10.0, 108.0, 105.0, 3.0, 2.0   # the classes' h("nai0_na_ion = 10") etc.
CAI0 = 5e-6
E_NA_HH = float(-(R_GAS * T_ABS) / FARADAY * np.log(NAI / NAO) * 1000)  # Python floats: NumPy scalars would promote float32
E_K_HH = float((R_GAS * T_ABS) / FARADAY * np.log(KO / KI) * 1000)


def e_ca(cai):
    return -(R_GAS * T_ABS) / FARADAY * jnp.log(cai / CAO) * 1000 / 2


def _sig(v, th, k):
    return 1.0 / (1.0 + jnp.exp((v - th) / k))


def _tau2(v, t0, t1, th1, th2, s1, s2):
    return t0 + t1 / (jnp.exp(-(v - th1) / s1) + jnp.exp(-(v - th2) / s2))


def stn_rates(v):
    return dict(
        h_inf=_sig(v, -45.5, 6.4), m_inf=_sig(v, -40, -8),
        tau_h=_tau2(v, 0, 24.5, -50, -50, -15, 16), tau_m=0.2 + 3 / (1 + jnp.exp(-(v + 53) / -0.7)),
        n_inf=_sig(v, -41, -14), tau_n=_tau2(v, 0, 11, -40, -40, -40, 50),
        p_inf=_sig(v, -56, -6.7), q_inf=_sig(v, -85, 5.8),
        tau_p=_tau2(v, 5, 0.33, -27, -102, -10, 15), tau_q=_tau2(v, 0, 400, -50, -50, -15, 16),
        c_inf=_sig(v, -30.6, -5), d1_inf=_sig(v, -60, 7.5),
        tau_c=_tau2(v, 45, 10, -27, -50, -20, 15), tau_d1=_tau2(v, 400, 500, -40, -20, -15, 20),
        a_inf=_sig(v, -45, -14.7), b_inf=_sig(v, -90, 7.5),
        tau_a=1 + 1 / (1 + jnp.exp(-(v + 40) / -0.5)), tau_b=_tau2(v, 0, 200, -60, -40, -30, 10),
    )


def stn_ca_rates(cai):
    return dict(d2_inf=_sig(cai, 0.1e-3, 0.02e-3), r_inf=_sig(cai, 0.17e-3, -0.08e-3))


STN = dict(gnabar=49e-3, gkdrbar=57e-3, gkabar=5e-3, gkcabar=1.0e-3, gcalbar=15e-3, gcatbar=5e-3,
           kca=2.0, gl=0.35e-3, el=-60.0, vol=3.355e-11, caGain=0.1, tau_d2=130.0, tau_r=2.0)


def gp_rates(v, cai):
    return dict(
        h_inf=_sig(v, -45.5, 6.4), m_inf=_sig(v, -38, -7),
        tau_h=_tau2(v, 0, 4.5, -50, -50, -15, 16), tau_m=0.001 + 0.1 / (1 + jnp.exp(-(v + 53) / -0.7)),
        n_inf=_sig(v, -42, -14), tau_n=_tau2(v, 0, 2.4, -40, -40, -40, 50),
        p_inf=_sig(v, -56, -6.7), q_inf=_sig(v, -85, 5.8),
        tau_p=_tau2(v, 5, 0.33, -27, -102, -10, 15), tau_q=_tau2(v, 0, 400, -50, -50, -15, 16),
        r_inf=_sig(cai, 0.17e-3, -0.08e-3),
    )


GP = dict(gnabar=0.04, gkdrbar=0.0042, gkcabar=0.1e-3, gcatbar=6.7e-5, kca=2.0, gl=4e-5, el=-60.0,
          vol=3.355e-11, caGain=0.1, tau_r=2.0)
