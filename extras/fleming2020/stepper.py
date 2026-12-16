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

    parent -> child   {"type": "cmd", ..., "checkpoint": "<dir>"}       also save a checkpoint (below)
    child -> parent   {"type": "checkpoint", "k": k, ...}          the checkpoint is written, before obs k+1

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

**Checkpoints** (bounded runs only): a ``cmd`` with ``"checkpoint": <dir>`` makes the model save
its state into ``<dir>`` at the end of that controller call, after the call's DBS segment is
written and its recordings cleared, before it simulates on: NEURON's own ``SaveState`` (every
section's and mechanism's state, the whole parameter array of every mechanism with a NET_RECEIVE
block, and the event queue with spikes in flight) in ``neuron.bin``, plus what NEURON doesn't
hold: the script's LFP streams and loop variables, the sliding DBS vectors, the cortical bias
(an IClamp parameter, so outside SaveState), the controller histories and this module's own
counters (``model.json``, ``model.npz``). ``runner.py step --resume <dir>`` restarts from it:
the script builds the network as usual, loads ``neuron.bin`` where it would load the steady state,
skips the controller calls already done, and ``resume_loop`` puts the rest back before the next
call, so the run continues as if never stopped. RNG: the model draws all its random numbers while
it builds the network (numpy's global RNG, seeded by ``_boot.py``), never while stepping, so a
rebuilt network with the same seed holds the same numbers; nothing else needs saving.
NEURON's SaveState indexes play items by position, so their list must look the same when a
checkpoint loads as when it was saved: stepped runs play each current source once
(``play_current_sources_once``), and a resume first gives the step sources the breakpoints the
stopped run had added (``resume_current_sources``).
The spike sources (PyNN's VecStim) are put back where they were in their spike trains after the
script re-plays them (``resume_loop``; install.sh adds the accessors), and recorders keep their
0.5 ms grid across a restore (the sample ``stdinit`` adds at t = 0 is cleared, as the script
clears every call's recordings). The thalamic cells' sodium and T-type currents carry one value
each from step to step outside SaveState (``CARRIED_ASSIGNED``); ``resume_loop`` recomputes it
from the restored voltage. The cells' ``SynNoise`` draws from NEURON's random generator, whose
state SaveState doesn't hold, but only from 50 to 250 ms of the steady-state build.

The windowed vectors hold the same samples on the dt grid as the full ones, but NEURON reads them
differently: ``Vector.play(..., continuous=1)`` advances through a full vector by one queued event
per sample and extrapolates from the last sample reached, while our windows are played with an
empty discontinuity vector (no events) and interpolated between the two samples around ``t``.
That could differ by about 1e-9 of the pulse amplitude at pulse edges (``t`` drifts slightly off
the grid); in our check a bounded 2.5 mA run still matched the unbounded one sample for sample over
360 ms of DBS (README § Closed-loop plant). Before DBS starts the two are bit-identical.
"""
from __future__ import annotations

import hashlib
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


# Checkpoint files (save_checkpoint / resume_loop)
CKPT_FORMAT = "fleming2020-model-checkpoint/1"
CKPT_NEURON = "neuron.bin"   # NEURON SaveState (fwrite)
CKPT_NPZ = "model.npz"       # arrays: the script's LFP streams, DBS windows, controller histories
CKPT_JSON = "model.json"     # small state: call index, drive, loop scalars, our counters
# The script's loop state outside NEURON (module globals of the script; see the loop in
# run_CBG_Model_Amplitude_Modulation_Controller.py). Arrays grow by one chunk per call.
LOOP_ARRAYS = ("STN_LFP", "STN_LFP_AMPA", "STN_LFP_GABAa")
LOOP_SCALARS = ("next_DBS_pulse_time", "GPe_next_DBS_pulse_time", "last_write_time")


def _h():
    from neuron import h
    return h


def _fill(vec, values) -> None:
    """Write ``values`` into an h.Vector in place (same length: numpy views of it stay valid)."""
    a = vec.as_numpy()
    if a.size != np.size(values):
        raise RuntimeError("vector holds %d samples, the checkpoint %d" % (a.size, np.size(values)))
    a[:] = values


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


def _current_sources():
    from pyNN.neuron import simulator
    return list(simulator.state.current_sources)


def play_current_sources_once() -> None:
    """Stop PyNN re-playing every current source at every ``run_until``.

    PyNN's ``_update_iclamp`` (the authors' overlay of PyNN 0.9.4) calls ``Vector.play`` for every
    injected noise and step source each time the simulation runs on, and NEURON 7.8's
    ``Vector.play`` never removes an earlier play of the same vector: each call adds a play item
    (about 300 per controller call here, 2 million over a 130 s run). Only plays that exist at
    ``finitialize`` are ever started, so the added ones never fire: they change nothing in the
    simulation, but NEURON's play list grows without end (memory, and a walk of the whole list
    after every ``run_until``), and ``SaveState`` writes their never-set play index, which makes a
    checkpoint unrestorable (README § Checkpoints). So after a source's first play we do only the
    rest of what ``_update_iclamp`` does: the IClamp reset to amplitude 0, and for step sources the
    ``tstop`` breakpoint it inserts into the times (that one moves the source's play index, so it
    stays). Checked bit for bit against the unchanged path (README § Checkpoints);
    ``FLEMING_PLAY_EVERY_RUN=1`` keeps PyNN's behaviour for that check (checkpoints refuse it)."""
    if os.environ.get("FLEMING_PLAY_EVERY_RUN") == "1":
        return
    from pyNN.neuron.standardmodels import electrodes
    cls = electrodes.NeuronCurrentSource
    if getattr(cls, "_fleming_play_once", False):
        return
    original = cls._update_iclamp

    def _update_iclamp(self, iclamp, tstop):
        played = self.__dict__.setdefault("_fleming_played", set())
        if not self._is_playable or id(iclamp) not in played:
            original(self, iclamp, tstop)
            if self._is_playable:
                played.add(id(iclamp))
            return
        iclamp.delay = 0.0
        iclamp.dur = 1e12
        iclamp.amp = 0.0
        if not self._is_computed and tstop not in self._h_times.to_python():   # as PyNN does
            ind = self._h_times.indwhere(">=", tstop)
            if ind == -1:
                ind = self._h_times.size()
            amp_val = 0.0 if ind == 0.0 else self._h_amplitudes.x[int(ind) - 1]
            self._h_times.insrt(ind, tstop)
            self._h_amplitudes.insrt(ind, amp_val)

    original_reset = cls._reset

    def _reset(self):   # new vectors: their first play is a real one again
        self.__dict__.pop("_fleming_played", None)
        original_reset(self)

    cls._update_iclamp = _update_iclamp
    cls._reset = _reset
    cls._fleming_play_once = True


def _current_source_state():
    """The step sources' vectors (they gain a breakpoint at every run) and a hash of the rest."""
    arrays, digest, steps = {}, hashlib.sha256(), []
    for i, src in enumerate(_current_sources()):
        if not src._is_playable:
            continue
        t, y = src._h_times.as_numpy(), src._h_amplitudes.as_numpy()
        if src._is_computed:
            digest.update(np.ascontiguousarray(t).tobytes())
            digest.update(np.ascontiguousarray(y).tobytes())
        else:
            arrays["cs_t%d" % i], arrays["cs_y%d" % i] = t.copy(), y.copy()
            steps.append(i)
    return arrays, {"n": len(_current_sources()), "step": steps, "computed_sha256": digest.hexdigest()}


def checkpoint_problem(bounded: bool):
    """Why this model process couldn't save a checkpoint, or None: told to the plant at hello, so
    a run that wants checkpoints stops at the start instead of running hours without any."""
    if not bounded:
        return "an unbounded run can't be checkpointed (bounded=True)"
    if os.environ.get("FLEMING_PLAY_EVERY_RUN") == "1":
        return "FLEMING_PLAY_EVERY_RUN=1 runs can't be checkpointed (stepper.play_current_sources_once)"
    sources = _vecstims()   # the network is built by hello; never create one here (it would join the model)
    if sources and not hasattr(sources[0], "set_state"):
        return "PyNN's VecStim has no checkpoint accessors: re-run extras/fleming2020/install.sh"
    return None


def _vecstims():
    return list(_h().List("VecStim"))


def _vecstim_state() -> np.ndarray:
    """Each spike source's place in its spike train (index, etime): (n, 2)."""
    try:
        return np.array([[v.get_index(), v.get_etime()] for v in _vecstims()], dtype=float).reshape(-1, 2)
    except AttributeError:
        raise RuntimeError("PyNN's VecStim has no checkpoint accessors: re-run extras/fleming2020/install.sh") from None


# SaveState keeps only the STATE variables of a mechanism without a NET_RECEIVE block. These two
# (the thalamic cells') also carry a value from one step to the next in a plain ASSIGNED one: the
# state update sets it from the new voltage (``settables(v)``) and the next step's current reads it.
# Python can't reach it (not RANGE), so after a restore we recompute it the way the state update
# does, from the restored voltage. tests/test_fleming2020_glue.py scans the authors' .mod files so a
# new one of these can't go unnoticed.
CARRIED_ASSIGNED = {"thalamic_i_na_k": ("settables", ("m_inf",)), "thalamic_i_t": ("settables", ("p_inf",))}


def recompute_carried_assigned() -> int:
    """Set every ``CARRIED_ASSIGNED`` value from its segment's (restored) voltage; returns the count."""
    h, n = _h(), 0
    for sec in h.allsec():
        for seg in sec:
            for mech in seg:
                proc = CARRIED_ASSIGNED.get(mech.name())
                if proc is None:
                    continue
                getattr(h, "setdata_" + mech.name())(seg.x, sec=sec)
                getattr(h, "%s_%s" % (proc[0], mech.name()))(seg.v)
                n += 1
    return n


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
        self._ckpt_dir = None    # where to save a checkpoint at the end of this call (a cmd asked)
        self._resume = None      # the checkpoint this run continues from (runner.py step --resume)
        self.resumed_k = None
        self._resume_loaded = False  # resume_loop has run (then every later call runs as usual)
        resume_dir = os.environ.get("FLEMING_RESUME_DIR")
        if resume_dir:
            if not bounded:
                self.fail("a checkpoint resumes bounded runs only")
            with open(os.path.join(resume_dir, CKPT_JSON)) as fh:
                self._resume = dict(json.load(fh), dir=resume_dir)
            if self._resume.get("format") != CKPT_FORMAT:
                self.fail("checkpoint %s: format %r, expected %r" % (resume_dir, self._resume.get("format"), CKPT_FORMAT))
            self.resumed_k = int(self._resume["call_index"])
        self.set_drive(drive0)
        self.send({"type": "hello", "protocol": PROTOCOL, "pid": os.getpid(), "call0_ms": self.call0_ms,
                   "controller_period_ms": PERIOD_MS, "fs_hz": 1000.0 / self.rec_interval_ms, "dt_ms": self.dt,
                   "dbs": {"frequency_hz": 130.0, "pulse_width_ms": 0.06, "max_mA": MAX_MA},
                   "cortical_bias_nA": {"script": self.script_bias, "low": LOW_BIAS_NA, "now": self.bias},
                   "drive": self.drive, "bounded": bounded, "beta": BETA_DESCRIPTION,
                   "resumed_from_call": self.resumed_k, "checkpoint_problem": checkpoint_problem(bounded)})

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
        if cmd.get("checkpoint") is not None:
            if not self.bounded:
                self.fail("checkpoints need a bounded run (the full-length DBS vectors are tens of GB)")
            self._ckpt_dir = str(cmd["checkpoint"])
        self.k += 1
        return float(amp)

    # checkpoints (the script calls these: patches/0004-checkpoints.patch)
    def skip_call(self, index: int, g: dict) -> bool:
        """At the top of the script's loop: True for the calls a resumed run already made. Before
        the first call after the checkpoint, puts the run's state back (``resume_loop``)."""
        if self._resume is None or self._resume_loaded:
            return False
        if index <= self.resumed_k:
            return True
        if index != self.resumed_k + 1:
            self.fail("resumed at call %d, expected %d" % (index, self.resumed_k + 1))
        self.resume_loop(g)
        self._resume_loaded = True
        return False

    def end_of_call(self, index: int, g: dict) -> None:
        """At the bottom of the script's loop: save a checkpoint if this call's cmd asked for one."""
        if self._ckpt_dir is None:
            return
        path, self._ckpt_dir = self._ckpt_dir, None
        import time
        t0 = time.monotonic()
        try:
            files = self.save_checkpoint(path, index, g)
        except Exception as e:  # noqa: BLE001 - a checkpoint that can't be written (disk full, ...):
            # the parent drops it and the run goes on; the simulation state is untouched
            self.send({"type": "checkpoint", "k": index, "path": path,
                       "error": "%s: %s" % (type(e).__name__, e)})
            return
        self.send({"type": "checkpoint", "k": index, "path": path, "files": files,
                   "save_s": round(time.monotonic() - t0, 3), "sim_t_ms": float(_h().t)})

    def save_checkpoint(self, path: str, index: int, g: dict) -> dict:
        if os.environ.get("FLEMING_PLAY_EVERY_RUN") == "1":
            raise RuntimeError("FLEMING_PLAY_EVERY_RUN=1 runs can't be checkpointed (stepper.play_current_sources_once)")
        h = _h()
        os.makedirs(path, exist_ok=True)
        ss = h.SaveState()
        ss.save()
        f = h.File(os.path.join(path, CKPT_NEURON))
        ss.fwrite(f)
        f.close()
        ctl = self.controller
        arrays = {name: np.asarray(g[name], dtype=float) for name in LOOP_ARRAYS}
        arrays["dbs_t"] = g["DBS_times_neuron"].as_numpy().copy()
        arrays["dbs_y"] = g["DBS_Signal_neuron"].as_numpy().copy()
        arrays["gpe_t"] = np.vstack([v.as_numpy() for v in g["GPe_DBS_times_neuron"]])
        arrays["gpe_y"] = np.vstack([v.as_numpy() for v in g["GPe_DBS_Signal_neuron"]])
        arrays["ctx_prev"] = np.zeros(0) if self._ctx_prev is None else self._ctx_prev
        arrays["state_history"] = np.asarray(ctl.state_history, dtype=float)
        arrays["output_history"] = np.asarray(ctl.output_history, dtype=float)
        arrays["sample_times"] = np.asarray(ctl.sample_times, dtype=float)
        arrays["vecstim"] = _vecstim_state()
        cs_arrays, cs_meta = _current_source_state()
        arrays.update(cs_arrays)
        np.savez(os.path.join(path, CKPT_NPZ), **arrays)
        meta = {"current_sources": cs_meta, "format": CKPT_FORMAT, "call_index": int(index), "k": self.k, "t_ms": float(h.t),
                "drive": self.drive, "bias_nA": self.bias, "ctx_off": self._ctx_off,
                "ctx_prev_none": self._ctx_prev is None, "delivered": self._delivered,
                "lfp_pending": self._lfp is not None,
                "scalars": {name: (float(g[name]) if name in g else None) for name in LOOP_SCALARS}}
        if meta["lfp_pending"]:
            raise RuntimeError("an LFP chunk is pending at the end of the call")
        with open(os.path.join(path, CKPT_JSON), "w") as fh:
            json.dump(meta, fh)
        return {name: os.path.getsize(os.path.join(path, name)) for name in (CKPT_NEURON, CKPT_NPZ, CKPT_JSON)}

    def resume_current_sources(self) -> None:
        """Before the checkpoint loads (in place of the steady state): give the step sources the
        breakpoints the stopped run had added, so the play positions NEURON restores index the
        same samples, and check the noise sources hold the same numbers."""
        r = self._resume
        want = r["current_sources"]
        have = _current_sources()
        if len(have) != want["n"]:
            self.fail("%d current sources, the checkpoint had %d" % (len(have), want["n"]))
        z = np.load(os.path.join(r["dir"], CKPT_NPZ), allow_pickle=False)
        for i in want["step"]:
            have[i]._h_times.from_python(z["cs_t%d" % i])
            have[i]._h_amplitudes.from_python(z["cs_y%d" % i])
        if _current_source_state()[1]["computed_sha256"] != want["computed_sha256"]:
            self.fail("the noise sources hold other numbers than the checkpoint's run (seed or code changed)")

    def resume_loop(self, g: dict) -> None:
        """Put back what ``save_checkpoint`` wrote that NEURON's SaveState doesn't hold (the script
        has already loaded ``neuron.bin`` in place of the steady state)."""
        h = _h()
        r = self._resume
        if float(h.t) != float(r["t_ms"]):
            self.fail("restored t = %r ms, the checkpoint was at %r ms" % (float(h.t), r["t_ms"]))
        z = np.load(os.path.join(r["dir"], CKPT_NPZ), allow_pickle=False)
        for name in LOOP_ARRAYS:
            g[name] = z[name].copy()
        for name, v in r["scalars"].items():
            if v is not None:
                g[name] = v
        _fill(g["DBS_times_neuron"], z["dbs_t"])
        _fill(g["DBS_Signal_neuron"], z["dbs_y"])
        for vt, vy, t, y in zip(g["GPe_DBS_times_neuron"], g["GPe_DBS_Signal_neuron"], z["gpe_t"], z["gpe_y"]):
            _fill(vt, t)
            _fill(vy, y)
        # The script re-plays every spike source after loading the state (the restored vector
        # pointers belong to the stopped process), and PyNN's VecStim takes a play as a new train:
        # at its next 1 ms ping it would restart at the first spike after now and queue it again
        # next to the restored pending one. Put each back where it was instead.
        vs, saved = _vecstims(), z["vecstim"]
        if len(vs) != len(saved):
            self.fail("%d spike sources, the checkpoint had %d" % (len(vs), len(saved)))
        try:
            for v, (index, etime) in zip(vs, saved):
                v.set_state(float(index), float(etime))
        except AttributeError:
            self.fail("PyNN's VecStim has no checkpoint accessors: re-run extras/fleming2020/install.sh")
        if recompute_carried_assigned() == 0:
            self.fail("no thalamic mechanisms found to recompute after the restore (model changed?)")
        # the restore's stdinit recorded a sample at t = 0 into every recorder; the straight run
        # had just cleared them all at the end of this call: clear them the same way
        g["STN_Pop"].get_data("soma(0.5).v", clear=True)
        clear_recordings([g[name] for name in ("Cortical_Pop", "Interneuron_Pop", "GPe_Pop", "GPi_Pop", "Thalamic_Pop")])
        self.set_drive(r["drive"])
        if self.bias != r["bias_nA"]:
            self.fail("restored cortical bias %r nA, the checkpoint had %r" % (self.bias, r["bias_nA"]))
        self.k = int(r["k"])
        self._ctx_off = int(r["ctx_off"])
        self._ctx_prev = None if r["ctx_prev_none"] else z["ctx_prev"].copy()
        self._delivered = r["delivered"]
        self._lfp = None
        ctl = self.controller
        ctl.state_history = z["state_history"].tolist()
        ctl.output_history = z["output_history"].tolist()
        ctl.sample_times = z["sample_times"].tolist()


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
    play_current_sources_once()
    if stepper._resume is not None:
        stepper.resume_current_sources()
    # NEURON's ParallelContext watchdog (default 20 s) aborts the process when simulated time
    # hasn't moved for that long, which also counts the time we block on the parent for the next
    # command; a slow or briefly starved parent then kills the model ("nrn_timeout t=..." and exit
    # -11). The parent already bounds every exchange (plant.py ``timeout_s_per_sim_ms``), so the
    # watchdog only adds false kills here.
    from neuron import h
    h.ParallelContext().timeout(0)
    return stepper
