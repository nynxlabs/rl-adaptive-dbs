# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Destexhe static AMPA / GABAa synapses (Destexhe_Static_{AMPA,GABAA}_Synapse.mod) as a state machine.

Each cell has one AMPA_S and one GABAa_S point process that every incoming NetCon targets. A spike
arriving at t turns the transmitter pulse on (if off: tLast = t, R0 = R, gmax = that NetCon's
weight; weights don't add) and (re)schedules the end of the pulse at t + Cdur; only the newest
spike's end event turns it off. R relaxes exponentially toward gmax*Rinf while on, to 0 while off,
through the mod file's 2001-point ``exptable`` (exp(x) for -10 < x < 10, else 0). So a synapse is
a handful of numbers per cell; no per-spike kernels.

NEURON fixed-step timing (as measured against the authors' model in the cell checks): events
whose time is <= t_n + dt/2 are delivered before step n; ``SOLVE release`` runs in the state
update at t_{n+1}; the current during step n is R(t_n) * (v_n - Erev).

Times are kept as whole steps (``tlast`` is the step of the last switch), so the elapsed time is
exact in float32 too, however long the run.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .mech import Table

EXPTABLE = Table({"e": lambda x: np.where((x > -10) & (x < 10), np.exp(x), 0.0)}, tmin=-10.0, tmax=10.0, n=2000)


def _kin(Cmax, Alpha, Beta):
    return dict(Rinf=Cmax * Alpha / (Cmax * Alpha + Beta), Rtau=1.0 / (Alpha * Cmax + Beta), Beta=Beta)


AMPA = _kin(0.5, 0.94, 0.18)
GABAA = _kin(0.5, 10.5, 0.166)
CDUR_MS = 0.3


def init(shape, dtype=jnp.float64):
    z = jnp.zeros(shape, dtype)
    return dict(on=jnp.zeros(shape, bool), tlast=jnp.zeros(shape, jnp.int32), R0=z, gmax=z, R=z,
                off=jnp.full(shape, -1, jnp.int32))


def deliver(s, n, count, weight, cdur_steps):
    """Events at step n: the pending end of pulse, then `count` arriving spikes (the first one's
    weight in `weight`)."""
    off_now = s["on"] & (s["off"] == n)
    on = s["on"] & ~off_now
    n = jnp.asarray(n, jnp.int32)
    tlast = jnp.where(off_now, n, s["tlast"])
    R0 = jnp.where(off_now, s["R"], s["R0"])
    gmax = jnp.where(off_now, 0.0, s["gmax"])
    arrive = count > 0
    turn_on = arrive & ~on
    tlast = jnp.where(turn_on, n, tlast)
    R0 = jnp.where(turn_on, s["R"], R0)
    gmax = jnp.where(turn_on, weight, gmax)
    off = jnp.where(arrive, n + cdur_steps, s["off"])
    return dict(on=on | arrive, tlast=tlast, R0=R0, gmax=gmax, R=s["R"], off=off)


def release(s, n, kin, dt, offset=0.0):
    """The mod file's PROCEDURE release(), at step n (+ ``offset`` steps)."""
    el = ((jnp.asarray(n, jnp.int32) - s["tlast"]).astype(s["R"].dtype) + offset) * dt
    e_on = EXPTABLE(-el / kin["Rtau"])["e"]
    e_off = EXPTABLE(-kin["Beta"] * el)["e"]
    ginf = s["gmax"] * kin["Rinf"]
    R = jnp.where(s["on"], ginf + (s["R0"] - ginf) * e_on, s["R0"] * e_off)
    return dict(s, R=R)
