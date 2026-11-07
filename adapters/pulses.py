"""A pulse clock plants can use to turn a stimulation state into delivered pulse times.

Pulses come at 1/frequency spacing while stimulation is delivering. The clock keeps its phase
across steps (the next pulse is one period after the last one, or at the step start if that's
later), and restarts when stimulation stops, so turning on fires a pulse straight away. A plant
with other pulse timing reports its own `Pulses` instead.
"""
from __future__ import annotations

import math

import numpy as np

from .interface import Pulses, StimState

_EPS = 1e-12


class PulseClock:
    def __init__(self) -> None:
        self._last: float | None = None

    def reset(self) -> None:
        self._last = None

    def pulses(self, t0_s: float, t1_s: float, stim: StimState) -> Pulses:
        """Pulses in [t0_s, t1_s) under `stim`."""
        if not stim.delivering:
            self._last = None
            return Pulses.empty()
        period = 1.0 / stim.frequency_hz
        first = t0_s if self._last is None else max(self._last + period, t0_s)
        n = max(0, math.ceil((t1_s - first) / period - _EPS))
        times = first + period * np.arange(n)
        times = times[times < t1_s - _EPS]
        if len(times):
            self._last = float(times[-1])
        k = len(times)
        return Pulses(times, np.full(k, float(stim.amplitude)), np.full(k, float(stim.pulse_width_ms)))
