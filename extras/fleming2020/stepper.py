# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Step the authors' DBS script from outside, and keep long runs bounded in memory.

Runs inside the model process (``.venv``, Python 3.8), imported by the DBS script through
``patches/0003-external-stepping.patch`` when ``FLEMING_STEP_FDS`` or ``FLEMING_BOUNDED_MEMORY``
is set; without them the script runs as published. ``runner.py step`` sets both.

**Stepping** (``FLEMING_STEP_FDS=<in>,<out>``): at each controller call (every 20 ms of simulated
time, the script's ``controller_sampling_time``) the script's controller is our
``ExternalController``. It writes one JSON line to fd ``<out>`` (the observation) and blocks on
one JSON line from fd ``<in>`` (the next amplitude). Protocol (``PROTOCOL`` = 1):

    child -> parent   {"type": "hello", "protocol": 1, ...}        once, after the network is built
    child -> parent   {"type": "obs", "k": k, "t_s": ..., ...}     at every controller call k
    parent -> child   {"type": "cmd", "k": k, "amplitude_mA": a, "drive": "high"|"low"|<nA>|null}
    parent -> child   {"type": "stop"}                             ends the process (exit 0)
    child -> parent   {"type": "error", "message": ...}            then exit 2

``t_s`` is seconds from the first controller call (DBS onset, 2.02 s after the steady state).
``obs`` k carries the beta ARV the script computes at that call, the LFP recorded since the
previous call, the mean cortical firing rate over the same stretch, and what was delivered over
the previous period (pulse onsets, widths, amplitude, GPe neurons entrained). ``cmd`` k sets the
amplitude (and drive) for the period from call k to call k+1.

**Bounded memory** (``FLEMING_BOUNDED_MEMORY=1``): the script builds DBS vectors at dt resolution
for the whole run (one for the cortical collaterals and one per GPe neuron, plus their time
vectors: about 21 GB at 130 s). With this flag they span a ``WINDOW_MS`` window that slides
forward at every controller call (``slide_window``), and the soma-voltage recordings the script
never reads are cleared at every call (``clear_recordings``). The STN soma voltages the script
writes to one file per call are cleared instead of written.

The windowed vectors hold the same samples on the dt grid as the full ones, but NEURON reads them
differently: ``Vector.play(..., continuous=1)`` advances through a full vector by one queued event
per sample and extrapolates from the last sample reached, while our windows are played with an
empty discontinuity vector (no events) and interpolated between the two samples around ``t``.
That could differ by about 1e-9 of the pulse amplitude at pulse edges (``t`` drifts slightly off
the grid); in our check a bounded 2.5 mA run still matched the unbounded one sample for sample over
360 ms of DBS (README § Closed-loop plant). Before DBS starts the two are bit-identical.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

PROTOCOL = 1
PERIOD_MS = 20.0           # the script's controller_sampling_time
WINDOW_MS = 40.0           # sliding DBS vector span: holds a 20 ms segment with margin on both sides
WINDOW_LEAD_MS = 1.0       # the window starts this long before the controller call
MAX_MA = 3.0               # the script's controllers clip to MaxValue=3.0 mA
SPIKE_THRESHOLD_MV = -20.0  # upward crossings of the cortical soma voltage (sampled at 2 kHz) count as spikes

# Cortical bias current per drive level (nA, on every cortical neuron's soma IClamp). "high" is the
# script's own bias (0.245 nA, read from the cells at start, not set here). "low" is our
# calibration for a mean cortical rate of about 14 spikes/s: see README § Drive levels.
LOW_BIAS_NA = 0.218


def _drive_bias(drive, script_bias: float) -> float:
    if drive == "high":
        return script_bias
    if drive == "low":
        return LOW_BIAS_NA
    if isinstance(drive, (int, float)) and not isinstance(drive, bool) and 0.0 <= float(drive) <= 1.0:
        return float(drive)  # a bias in nA (calibration runs)
    raise ValueError("drive must be 'high', 'low' or a bias in nA (0..1), got %r" % (drive,))


# -- bounded memory ------------------------------------------------------------------------------
def slide_window(call_time_ms: float, dt: float, vectors) -> None:
    """Move every DBS window to start ``WINDOW_LEAD_MS`` before this controller call.

    ``vectors``: (time vector, signal vector) pairs of h.Vectors, all on the same grid. Samples
    the old window held for times inside the new one are kept; the rest start at 0, as in the
    script's full-length vectors (it only ever writes a 20 ms segment ahead of the current time).
    """
    start = round(call_time_ms - WINDOW_LEAD_MS, 2)
    for tv, yv in vectors:
        t, y = tv.as_numpy(), yv.as_numpy()
        n = t.size
        new_t = np.round(start + dt * np.arange(n), 2)
        i = int(np.searchsorted(t, start - dt / 2))
        keep = y[i:].copy() if i < n and abs(t[i] - start) < dt / 2 else np.zeros(0)
        t[:] = new_t
        y[:] = 0.0
        y[:keep.size] = keep


def clear_recordings(populations) -> None:
    """Drop recorded data the script never reads (PyNN Recorder.clear: every variable of a population)."""
    for pop in populations:
        pop.recorder.clear()


# -- stepping -----------------------------------------------------------------------------------
class Stepper:
    """The parent link: one per run. ``connect`` builds it from the environment."""

    def __init__(self, fd_in: int, fd_out: int, cortical_pop, call0_ms: float, dt: float,
                 drive0, rec_interval_ms: float, bounded: bool):
        self._in = os.fdopen(fd_in, "r", buffering=1)
        self._out = os.fdopen(fd_out, "w", buffering=1)
        self.cortical = list(cortical_pop)
        self.call0_ms = float(call0_ms)
        self.dt = float(dt)
        self.rec_interval_ms = float(rec_interval_ms)
        self.bounded = bounded
        self.script_bias = float(self.cortical[0]._cell.stim.amp)
        self.bias = self.script_bias
        self.drive = "high"
        self._lfp = None         # this call's chunk
        self._ctx_off = 0        # cortical soma samples already counted
        self._ctx_prev = None    # each neuron's last counted sample (crossings across chunks)
        self._delivered = None   # the segment written after the previous call
        self.k = 0
        self.set_drive(drive0)
        self.send({"type": "hello", "protocol": PROTOCOL, "pid": os.getpid(), "call0_ms": self.call0_ms,
                   "controller_period_ms": PERIOD_MS, "fs_hz": 1000.0 / self.rec_interval_ms, "dt_ms": self.dt,
                   "dbs": {"frequency_hz": 130.0, "pulse_width_ms": 0.06, "max_mA": MAX_MA},
                   "cortical_bias_nA": {"script": self.script_bias, "low": LOW_BIAS_NA, "now": self.bias},
                   "drive": self.drive, "bounded": bounded, "beta": BETA_DESCRIPTION})

    # wire
    def send(self, msg: dict) -> None:
        self._out.write(json.dumps(msg) + "\n")
        self._out.flush()

    def fail(self, message: str) -> None:
        try:
            self.send({"type": "error", "message": message})
        finally:
            sys.stdout.flush()
            os._exit(2)

    def receive(self) -> dict:
        line = self._in.readline()
        if not line:  # the parent closed the pipe or died: nothing to wait for
            sys.stdout.flush()
            os._exit(3)
        msg = json.loads(line)
        if msg.get("type") == "stop":
            sys.stdout.flush()
            os._exit(0)
        return msg

    # drive
    def set_drive(self, drive) -> None:
        try:
            bias = _drive_bias(drive, self.script_bias)
        except ValueError as e:
            self.fail(str(e))
        if bias != self.bias:
            for cell in self.cortical:
                cell._cell.stim.amp = bias
            self.bias = bias
        self.drive = drive

    # the script's hooks
    def lfp_chunk(self, chunk) -> None:
        """The LFP piece the script appended at this call (its STN_LFP_1 - STN_LFP_2).

        PyNN pads every chunk with a copy of its own last sample, and the first chunk also starts
        with a placeholder (README § LFP time stretch): we drop both, so the samples sent sit at
        i / fs_hz after the steady state, as runner.drop_boundary_repeats leaves them.
        """
        x = np.asarray(chunk, dtype=float)
        if x.size < 2 or x[-1] != x[-2]:
            self.fail("LFP chunk %d doesn't end with the padding copy of its last sample" % self.k)
        x = x[1:-1] if self.k == 0 else x[:-1]
        self._lfp = x

    def cortical_rate(self) -> float:
        """Mean cortical soma spike rate (spikes/s per neuron) since the previous call."""
        try:
            vs = [np.asarray(c._cell.traces["soma(0.5).v"]) for c in self.cortical]
        except (AttributeError, KeyError):
            return float("nan")
        n = min(v.size for v in vs)
        off = self._ctx_off if self._ctx_off <= n else 0
        v = np.vstack([x[off:n] for x in vs])
        if self._ctx_prev is not None and v.shape[1]:
            v = np.hstack((self._ctx_prev[:, None], v))
        if v.shape[1] < 2:
            return float("nan")
        crossings = int(np.sum((v[:, :-1] < SPIKE_THRESHOLD_MV) & (v[:, 1:] >= SPIKE_THRESHOLD_MV)))
        span_s = (n - off) * self.rec_interval_ms / 1000.0
        self._ctx_prev = v[:, -1].copy()
        self._ctx_off = n
        return crossings / len(vs) / span_s if span_s > 0 else float("nan")

    def recordings_cleared(self) -> None:
        self._ctx_off = 0

    def delivered(self, segment, times, gpe_entrained: int) -> None:
        """The DBS segment the script wrote after this call (cortical collaterals; cathodic, mA)."""
        seg = np.asarray(segment, dtype=float)
        on = seg != 0.0
        starts = np.flatnonzero(on & ~np.concatenate(([False], on[:-1])))
        ends = np.flatnonzero(on & ~np.concatenate((on[1:], [False])))
        t = np.asarray(times, dtype=float)
        self._delivered = {"amplitude_mA": float(-seg.min()) if starts.size else 0.0,
                           "onsets_s": [round((x - self.call0_ms) / 1000.0, 8) for x in t[starts]],
                           "widths_ms": [round((e - s + 1) * self.dt, 6) for s, e in zip(starts, ends)],
                           "gpe_entrained": int(gpe_entrained)}

    def exchange(self, beta: float, sim_t_ms: float) -> float:
        msg = {"type": "obs", "k": self.k, "t_s": round(self.k * PERIOD_MS / 1000.0, 9),
               "sim_t_ms": sim_t_ms, "beta_arv": float(beta),
               "lfp_mV": [] if self._lfp is None else self._lfp.tolist(),
               "cortical_rate_pps": self.cortical_rate(), "drive": self.drive, "bias_nA": self.bias,
               "delivered": self._delivered}
        self._lfp, self._delivered = None, None
        self.send(msg)
        cmd = self.receive()
        if cmd.get("type") != "cmd" or cmd.get("k") != self.k:
            self.fail("expected a cmd for call %d, got %r" % (self.k, cmd))
        amp = cmd.get("amplitude_mA")
        if not isinstance(amp, (int, float)) or isinstance(amp, bool) or not 0.0 <= float(amp) <= MAX_MA:
            self.fail("amplitude_mA must be a number in 0..%g, got %r" % (MAX_MA, amp))
        if cmd.get("drive") is not None:
            self.set_drive(cmd["drive"])
        self.k += 1
        return float(amp)


# What the script computes as its biomarker, for the hello message and the README.
BETA_DESCRIPTION = {
    "what": "average rectified value (ARV) of the beta-band-filtered bipolar STN LFP",
    "filter": "4th-order Chebyshev type I band-pass, 0.5 dB ripple, 21-29 Hz, designed at the LFP "
              "sampling rate (b/a form), applied forward-backward (scipy filtfilt)",
    "window": "the last 2000 ms of the script's LFP stream (4000 samples at 2 kHz, chunk-boundary repeats included)",
    "epoch": "mean of |filtered LFP| over samples [-400, -200) of that window: a 100 ms epoch ending 100 ms before the call",
    "units": "mV, as the script labels its LFP (synaptic currents in nA over distances in m, times 1e-6)",
}


class ExternalController:
    """Stands in for the script's controller object: the script calls ``update`` at each
    controller call and the history getters at the end of the run."""

    def __init__(self, stepper: Stepper):
        self.stepper = stepper
        self.state_history, self.output_history, self.sample_times = [], [], []

    def update(self, state_value, current_time):
        self.state_history.append(state_value)
        self.sample_times.append(current_time)
        amp = self.stepper.exchange(state_value, current_time)
        self.output_history.append(amp)
        return amp

    def get_label(self):
        return "External_Controller"

    def get_state_history(self):
        return self.state_history

    def get_error_history(self):
        return [float("nan")] * len(self.state_history)

    def get_output_history(self):
        return self.output_history

    def get_sample_times(self):
        return self.sample_times


def connect(cortical_pop, controller_call_times, dt: float, rec_interval_ms: float, bounded: bool) -> Stepper:
    """Build the stepper from ``FLEMING_STEP_FDS`` / ``FLEMING_STEP_DRIVE0`` (applied now, before
    the steady state loads). The script uses ``stepper.controller`` as its controller."""
    fd_in, fd_out = (int(x) for x in os.environ["FLEMING_STEP_FDS"].split(","))
    drive0 = json.loads(os.environ.get("FLEMING_STEP_DRIVE0", '"high"'))
    if abs(float(controller_call_times[1]) - float(controller_call_times[0]) - PERIOD_MS) > 1e-9:
        raise RuntimeError("the script's controller period isn't %g ms" % PERIOD_MS)
    stepper = Stepper(fd_in, fd_out, cortical_pop, float(controller_call_times[0]), dt, drive0,
                      rec_interval_ms, bounded)
    stepper.controller = ExternalController(stepper)
    # NEURON's ParallelContext watchdog (default 20 s) aborts the process when simulated time
    # hasn't moved for that long, which also counts the time we block on the parent for the next
    # command; a slow or briefly starved parent then kills the model ("nrn_timeout t=..." and exit
    # -11). The parent already bounds every exchange (plant.py ``timeout_s_per_sim_ms``), so the
    # watchdog only adds false kills here.
    from neuron import h
    h.ParallelContext().timeout(0)
    return stepper
