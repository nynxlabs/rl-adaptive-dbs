# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The DBS waveform as the authors' amplitude-modulation script builds it
(run_CBG_Model_Amplitude_Modulation_Controller.py: generate_DBS_Signal and the per-call segments).

The script keeps one sample vector on the dt grid for the cortical collaterals (cathodic, -amp)
and one per GPe neuron (100 nA where the collateral pulse is on, for the neurons the amplitude
entrains), plays them into ``is_xtra`` / the GPe DBS IClamps with ``Vector.play(..., continuous)``
(linear interpolation, read at the middle of each step), and at each controller call writes the
next segment, from the next pulse time to the next call, at the new amplitude. Pulse timing never
depends on the amplitude, so we build the unit pulse pattern once and scale it per segment.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

DT = 0.01
FREQ_HZ = 130.0
PULSE_MS = 0.06
WINDOW_MS = 2000.0      # controller_window_length
PERIOD_MS = 20.0        # controller_sampling_time
ONSET_AFTER_SS_MS = WINDOW_MS + PERIOD_MS
# GPe DBS: the script's precalculated share of collaterals entrained per amplitude
INTERP_MA = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2, 2.25, 2.50, 3, 4, 5])
INTERP_ENTRAINED = np.array([0, 0, 0, 1, 4, 8, 19, 30, 43, 59, 82, 100, 100, 100])


def generate_dbs_signal(start_time, stop_time, dt, amplitude, frequency, pulse_width, offset):
    """The script's generate_DBS_Signal (monophasic square wave), unchanged."""
    times = np.round(np.arange(start_time, stop_time, dt), 2)
    tmp = np.arange(0, stop_time - start_time, dt) / 1000.0
    T = (1.0 / frequency) * 1000.0
    duty_cycle = ((pulse_width) / T)
    DBS_Signal = offset + 1.0 * (1.0 + signal.square(2.0 * np.pi * frequency * tmp, duty=duty_cycle)) / 2.0
    DBS_Signal[-1] = 0.0
    last_pulse_index = np.where(np.diff(DBS_Signal) < 0)[0][-1]
    next_pulse_time = times[last_pulse_index] + T - pulse_width
    DBS_Signal *= amplitude
    return DBS_Signal, times, next_pulse_time


def n_entrained(amp_mA):
    return np.interp(amp_mA, INTERP_MA, INTERP_ENTRAINED).astype(int)


class PulsePlan:
    """Unit pulse samples on the step grid for a run of ``runtime_ms`` after a ``ss_ms`` steady state.

    ``unit[j]`` is 1 where the script's vector holds a pulse sample at time j*dt, ``seg[j]`` the
    controller call whose amplitude it carries (-1: no segment). Call k happens once the model has
    run to ``call_ms[k] - dt`` (``call_step[k]``) and sets the amplitude of segment k.
    """

    def __init__(self, ss_ms=6000.0, runtime_ms=32000.0, dt=DT):
        self.dt = dt
        duration = ss_ms + runtime_ms + dt
        self.call_ms = np.arange(ss_ms + WINDOW_MS + PERIOD_MS, duration, PERIOD_MS)
        times = np.hstack(([0.0, ss_ms + 10], np.round(np.arange(ss_ms + 10 + dt, duration, dt), 2)))
        nsamp = int(round(duration / dt)) + 2
        self.unit = np.zeros(nsamp)
        self.seg = np.full(nsamp, -1, dtype=np.int32)
        nxt = self.call_ms[0]
        for k in range(len(self.call_ms) - 1):
            if nxt < self.call_ms[k + 1]:
                sig, st, nxt = generate_dbs_signal(nxt, self.call_ms[k + 1], dt, 1.0, FREQ_HZ, PULSE_MS, 0)
                i0 = int(np.where(times == st[0])[0][0])  # the script's window_start_index
                j0 = int(round(times[i0] / dt))
                self.unit[j0:j0 + len(sig)] = sig
                self.seg[j0:j0 + len(sig)] = k
        self.call_step = np.round((self.call_ms - dt) / dt).astype(np.int64)
        self.ss_steps = int(round(ss_ms / dt))
