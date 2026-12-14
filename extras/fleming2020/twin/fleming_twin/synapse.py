# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Destexhe static AMPA / GABAa synapses (Destexhe_Static_{AMPA,GABAA}_Synapse.mod) as a state machine.

Each cell has one AMPA_S and one GABAa_S point process that every incoming NetCon targets. A spike
arriving at t turns the transmitter pulse on (if off: tLast = t, R0 = R, gmax = that NetCon's
weight; weights don't add) and (re)schedules the end of the pulse at t + Cdur; only the newest
spike's end event turns it off. R relaxes exponentially toward gmax*Rinf while on, to 0 while off,
through the mod file's 2001-point ``exptable`` (exp(x) for -10 < x < 10, else 0). So a synapse is
a handful of numbers per cell; no per-spike kernels.

NEURON fixed-step timing (as measured against the authors' model): events whose time is <= t_n + dt/2
are delivered before step n, in order of their exact (float64) times; NET_RECEIVE sees t = the
event's time; ``SOLVE release`` runs in the state update at t_{n+1}; the current during step n is
R(t_n) * (v_n - Erev). The order matters when a pulse's end and a new spike fall in the same step:
a spike just before the end keeps the pulse (and its weight) on, one just after starts a new pulse
with its own weight. So we keep NEURON's own times: ``t`` as it accumulates them
(``advance_time``), spike events at t + 1e-10 (what its threshold detection sends) plus the delay,
and the end of a pulse at its last spike's time + Cdur.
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


def advance_time(t, dt):
    """NEURON's fixed step adds dt/2 twice per step (t_{n+1} = (t_n + dt/2) + dt/2), in float64."""
    return (t + 0.5 * dt) + 0.5 * dt


SPIKE_EPS = 1e-10  # NEURON's spike events carry time t + 1e-10 (every recorded spike time does)


def init(shape, dtype=jnp.float64):
    z = jnp.zeros(shape, dtype)
    t = jnp.zeros(shape, jnp.float64)
    return dict(on=jnp.zeros(shape, bool), tlast=t, R0=z, gmax=z, R=z, off=jnp.full(shape, -1, jnp.int32), toff=t)


def deliver(s, n, t_arr, weight, cdur_steps):
    """Events at step n. ``t_arr`` (..., K): float64 times of the spikes arriving now (+inf: none),
    ``weight`` (..., K) their NetCon weights. The pending end of pulse (due at step ``off``, time
    ``toff``) and the arrivals go in time order (an arrival at exactly the end's time first: it was
    queued earlier)."""
    return apply(s, n, arrivals(t_arr, weight), cdur_steps)


def arrivals(t_arr, weight):
    """What ``apply`` needs of a step's arrivals, reduced over the K sources: (any arrived, first time,
    its weight, last time), each (...)."""
    arrive = jnp.any(jnp.isfinite(t_arr), axis=-1)
    k1 = jnp.argmin(t_arr, axis=-1)  # ties: the lowest index (sources in ascending order)
    t_first = jnp.take_along_axis(t_arr, k1[..., None], axis=-1)[..., 0]
    w_first = jnp.take_along_axis(jnp.broadcast_to(weight, t_arr.shape), k1[..., None], axis=-1)[..., 0]
    t_last = jnp.max(jnp.where(jnp.isfinite(t_arr), t_arr, -jnp.inf), axis=-1)
    return arrive, t_first, w_first, t_last


def apply(s, n, arr, cdur_steps):
    """``deliver`` given ``arrivals``: the pulse's state machine, elementwise."""
    arrive, t_first, w_first, t_last = arr
    n = jnp.asarray(n, jnp.int32)
    off_due = s["on"] & (s["off"] == n)
    ends = off_due & ~(arrive & (t_first <= s["toff"]))  # no spike came before the end: the pulse ends
    on = s["on"] & ~ends
    tlast = jnp.where(ends, s["toff"], s["tlast"])
    R0 = jnp.where(ends, s["R"], s["R0"])
    gmax = jnp.where(ends, 0.0, s["gmax"])
    turn_on = arrive & ~on
    tlast = jnp.where(turn_on, t_first, tlast)
    R0 = jnp.where(turn_on, s["R"], R0)
    gmax = jnp.where(turn_on, w_first.astype(gmax.dtype), gmax)
    off = jnp.where(arrive, n + cdur_steps, s["off"])
    toff = jnp.where(arrive, t_last + CDUR_MS, s["toff"])
    return dict(on=on | arrive, tlast=tlast, R0=R0, gmax=gmax, R=s["R"], off=off, toff=toff)


def release(s, t, kin):
    """The mod file's PROCEDURE release(), at time t (float64, NEURON's accumulated time)."""
    el = (t - s["tlast"]).astype(s["R"].dtype)
    e_on = EXPTABLE(-el / kin["Rtau"])["e"]
    e_off = EXPTABLE(-kin["Beta"] * el)["e"]
    ginf = s["gmax"] * kin["Rinf"]
    R = jnp.where(s["on"], ginf + (s["R0"] - ginf) * e_on, s["R0"] * e_off)
    return dict(s, R=R)
