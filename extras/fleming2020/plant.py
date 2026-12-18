# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The Fleming, Dunn & Lowery (2020) circuit as a closed-loop amplitude-control ``Plant``.

Runs in the core environment (standard library, numpy and the core's ``adapters.interface``
only; the core never imports this). Each ``reset`` starts the authors' DBS script in the extra's
own environment (``runner.py step`` in ``.venv``) from a saved steady state; each 20 ms ``step``
trades one JSON line with it per controller call (protocol: ``stepper.py``). The model process
sits in its own process group, killed on an error, a timeout, ``close()``, garbage collection or
interpreter exit; it also dies with this process (``runner._parent_death_kills_me``).

    plant = FlemingPlant(seed=0, drive_schedule=((0.0, "high"), (10.0, "low")))
    obs = plant.reset()                                  # t = 0: DBS onset, 2.02 s after the steady state
    res = plant.step(0.02, StimCommand(amplitude=2.5))   # one controller period at 2.5 mA
    plant.close()

Time zero is the script's first controller call, 2.02 s after the steady state: the script
fills its 2 s biomarker window first. The drive level at t = 0 holds from the steady state on.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import select
import signal
import subprocess
import time
import weakref
from pathlib import Path

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENV_PY = HERE / ".venv" / "bin" / "python"
RUNNER = HERE / "runner.py"
STEADY_STATES = ROOT / "runs" / "fleming2020" / "steady-states"

PROTOCOL = 1               # stepper.PROTOCOL
CHECKPOINT_FORMAT = "fleming2020-plant-checkpoint/1"
# What a run's results depend on, besides its settings: our glue (the model process's side and
# this one), the patches we apply and the upstream pin (fetch.py holds the commit)
IDENTITY_FILES = ("stepper.py", "runner.py", "_boot.py", "plant.py", "fetch.py")
# Saved runs made at an earlier plant version that this one reproduces exactly, by model_sha256.
# A run with one of these identities (and the same memory mode) is reused as if it were made now;
# checkpoints never carry over (they must match `identity` exactly).
COMPATIBLE_IDENTITIES = {
    # The identity before checkpoints, which hashed only the patches and stepper.py: it covers the
    # versions from the first stepped driver up to the watchdog fix fbcf3e1, with whatever glue
    # they had then (our saved Biswas & An runs were made with that fix). Since then: checkpoint
    # save/resume, which `pawtrace resume-check` shows is bit-identical after a kill and resume on
    # both runners (dec 17 2026: Biswas & An onoff-lif and Table 2 s2 self-tuning, every series at
    # rtol 0), and each current source played once instead of on every call. Checked dec 17 2026:
    # 1 s runs of the Biswas & An panel on this version (seed 0; off, open loop, on-off LIF; high
    # drive) match the first 50 steps of the 30 s runs saved with it in all 20 per-step series,
    # bit for bit. Not checked: later steps, other seeds, the dual LIF labels, drive switches.
    "b5b12a8777c7559acc9a93bafeb966b4971946d18c0dc9090b52ac641b14751a":
        "before checkpoints (up to fbcf3e1); same dynamics (resume-check + 50-step match, dec 17 2026)",
}
PERIOD_S = 0.02            # the script's controller_sampling_time (20 ms)
FS_HZ = 2000.0             # the script's LFP sampling (rec_sampling_interval 0.5 ms)
DBS_ONSET_AFTER_SS_MS = 2020.0  # first controller call: steady state + 2000 ms window + 20 ms
FREQUENCY_HZ = 130.0       # fixed in the script
PULSE_WIDTH_MS = 0.06      # fixed in the script (60 us, cathodic, monophasic)
# The script's controllers (and its GPe entrainment table up to full entrainment) work in 0..3 mA:
# every controller it defines clips its output to MaxValue=3.0.
AMPLITUDE_RANGE_MA = (0.0, 3.0)
DRIVES = ("high", "low")

BETA_UNITS = "mV"
LFP_UNITS = "mV"
SIGNALS = (
    SignalSpec("beta_arv", BETA_UNITS, 1.0 / PERIOD_S,
               "the script's own biomarker, computed at each 20 ms controller call: the average rectified "
               "value of the bipolar STN LFP after a 4th-order Chebyshev type I band-pass (0.5 dB ripple, "
               "21-29 Hz, filtfilt) over its last 2 s, averaged over a 100 ms epoch ending 100 ms before the "
               "call. Units: mV as the script labels its LFP (nA / m * 1e-6); times 1e3 for uV."),
    SignalSpec("lfp", LFP_UNITS, FS_HZ,
               "the script's bipolar STN LFP (Eq. 4 of Fleming et al. 2020), chunk-boundary repeats dropped; "
               "a step from t0 holds the samples at t0 + i/2000 s, i = 0, 1, ..."),
    SignalSpec("cortical_rate", "spikes/s", 1.0 / PERIOD_S,
               "mean firing rate of the 100 cortical neurons over each 20 ms period (upward crossings of "
               "-20 mV in the soma voltage sampled at 2 kHz)"),
)


class ProtocolError(RuntimeError):
    """The model process sent something unexpected, failed, or broke an invariant."""


def check_drive_schedule(schedule) -> tuple:
    """``((t_start_s, "high"|"low"), ...)`` from t = 0, strictly increasing, on the 20 ms grid."""
    try:
        items = tuple((float(t), level) for t, level in schedule)
    except (TypeError, ValueError) as e:
        raise ValueError(f"drive_schedule must be (t_start_s, level) pairs, got {schedule!r}") from e
    if not items or items[0][0] != 0.0:
        raise ValueError("drive_schedule must start at t = 0 (the level before DBS onset)")
    for (t0, _), (t1, _) in zip(items, items[1:]):
        if not t1 > t0:
            raise ValueError(f"drive_schedule times must increase, got {t0} then {t1}")
    for t, level in items:
        if level not in DRIVES:
            raise ValueError(f"drive level must be 'high' or 'low', got {level!r}")
        if not math.isfinite(t) or t < 0 or (t > 0 and whole_steps(t, PERIOD_S) is None):
            raise ValueError(f"drive switch at {t} s is not on the {PERIOD_S} s controller grid")
    return items


def drive_at(schedule: tuple, t_s: float) -> str:
    level = schedule[0][1]
    for t, lv in schedule:
        if t <= t_s + 1e-9:
            level = lv
    return level


def _kill_group(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _clean_env() -> dict:
    # the extra's venv must not see the core env's Python settings
    return {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}


class _Link:
    """The parent end: a running model process and its two pipes."""

    poll_s = 5.0  # how often recv() rechecks the model's CPU time and the wall clock

    def __init__(self, cmd: list, log: Path):
        c_in, p_out = os.pipe()    # we write commands -> model reads
        p_in, c_out = os.pipe()    # model writes observations -> we read
        self.log = log
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            self.proc = subprocess.Popen(cmd + ["--fds", f"{c_in},{c_out}"], pass_fds=(c_in, c_out),
                                         stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                         start_new_session=True, env=_clean_env())
        os.close(c_in)
        os.close(c_out)
        self.w, self.r = p_out, p_in
        self._buf = b""
        self._finalizer = weakref.finalize(self, _Link._cleanup, self.proc, self.w, self.r)

    @staticmethod
    def _cleanup(proc, w, r) -> None:
        _kill_group(proc)
        for fd in (w, r):
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        self._finalizer()

    def kill(self) -> None:
        _kill_group(self.proc)

    def tail(self, n: int = 20) -> str:
        try:
            return "\n".join(self.log.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def send(self, msg: dict) -> None:
        data = (json.dumps(msg) + "\n").encode()
        try:
            while data:
                data = data[os.write(self.w, data):]
        except BrokenPipeError as e:
            raise self._died("while sending a command") from e

    def _cpu_s(self) -> float | None:
        """The model process's CPU seconds (utime + stime) from /proc, or None if unreadable."""
        try:
            with open(f"/proc/{self.proc.pid}/stat") as fh:
                stat = fh.read()
            fields = stat[stat.rindex(")") + 2:].split()  # after the "(comm)" field: fields[0] is field 3
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")  # fields 14 and 15
        except (OSError, ValueError, IndexError):
            return None

    def recv(self, timeout_s: float, hang_s: float | None = None) -> dict:
        """The next message. ``timeout_s`` is the exchange's budget in the model's CPU seconds (wall
        seconds if the CPU clock is unreadable), so a frozen or stalled machine doesn't use it up;
        ``hang_s`` is the wall-clock backstop for a model that never answers (default: ``timeout_s``).
        """
        hang_s = timeout_s if hang_s is None else hang_s
        cpu0 = self._cpu_s()
        t0 = time.monotonic()
        while b"\n" not in self._buf:
            wall = time.monotonic() - t0
            cpu = self._cpu_s()
            if wall >= hang_s:
                used = "?" if cpu0 is None or cpu is None else f"{cpu - cpu0:.0f}"
                self.kill()
                raise TimeoutError(f"no message from the model in {hang_s:.0f} s of wall time (it used {used} CPU-s); "
                                   f"hung, killed it; log {self.log}")
            if cpu0 is None or cpu is None:
                if wall >= timeout_s:
                    self.kill()
                    raise TimeoutError(f"no message from the model in {timeout_s:.0f} s (killed it); log {self.log}")
            elif cpu - cpu0 >= timeout_s:
                self.kill()
                raise TimeoutError(f"the model used {cpu - cpu0:.0f} CPU-s on one exchange without answering "
                                   f"(budget {timeout_s:.0f}); killed it; log {self.log}")
            ready, _, _ = select.select([self.r], [], [], min(self.poll_s, max(0.0, hang_s - wall)))
            if ready:
                chunk = os.read(self.r, 1 << 20)
                if not chunk:
                    raise self._died("before its next message")
                self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        msg = json.loads(line)
        if msg.get("type") == "error":
            self.kill()
            raise ProtocolError(f"the model reported: {msg.get('message')}")
        return msg

    def _died(self, when: str) -> ProtocolError:
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.kill()
            code = self.proc.returncode
        return ProtocolError(f"the model process exited ({code}) {when}; log {self.log}:\n{self.tail()}")


class FlemingPlant:
    """Fleming, Dunn & Lowery (2020)'s network as a ``Plant``: DBS amplitude in, beta ARV and LFP out.

    - ``seed``: seeds numpy's global RNG in the model process (``_boot.py``), and picks the steady
      state: one per seed, made (about 23 min) or reused by ``runner.py steady-state``.
    - ``drive_schedule``: ``((t_start_s, "high"|"low"), ...)`` from t = 0 (DBS onset). "high" is
      the script's own cortical bias (26 Hz LFP beta peak); "low" is our calibrated bias for about
      14 spikes/s (README § Drive levels). Switches must lie on the 20 ms controller grid.
    - ``max_duration_s``: how long after DBS onset the run may go (sets the script's runtime).
    - ``steady_state``: a steady-state file to use as is (no key check); default: per seed in
      ``ss_root`` (``runs/fleming2020/steady-states/ss<seed>``).
    - ``bounded``: memory stays flat (stepper.py; not guaranteed bit-identical to an unbounded run,
      though it matched one sample for sample over 360 ms of DBS).
    - ``out``: the model's work folder (its log is ``out/model.log``).
    - Timeouts: ``startup_timeout_s`` to build the network, then ``timeout_s_per_sim_ms`` seconds
      per simulated ms (plus ``timeout_slack_s``) for every exchange. Those budgets count the
      model's CPU time, so a frozen or stalled machine doesn't use them up; ``hang_timeout_s`` of
      wall time with no message kills a hung model.
    """

    def __init__(self, seed: int = 0, drive_schedule=((0.0, "high"),), *, max_duration_s: float = 130.0,
                 steady_state: str | Path | None = None, ss_root: str | Path | None = None,
                 out: str | Path | None = None, bounded: bool = True, startup_timeout_s: float = 900.0,
                 timeout_s_per_sim_ms: float = 3.0, timeout_slack_s: float = 120.0,
                 hang_timeout_s: float = 7200.0, ss_timeout_s: float = 4 * 3600.0):
        self.seed = int(seed)
        self.drive_schedule = check_drive_schedule(drive_schedule)
        self.max_duration_s = float(max_duration_s)
        if whole_steps(self.max_duration_s, PERIOD_S) is None:
            raise ValueError(f"max_duration_s must be a whole number of {PERIOD_S} s periods")
        if self.drive_schedule[-1][0] >= self.max_duration_s:
            raise ValueError("drive_schedule switches after max_duration_s")
        self._steady_state = Path(steady_state) if steady_state else None
        self.ss_root = Path(ss_root) if ss_root else STEADY_STATES
        self._out = Path(out) if out else None
        self.bounded = bool(bounded)
        self.startup_timeout_s = float(startup_timeout_s)
        self.timeout_s_per_sim_ms = float(timeout_s_per_sim_ms)
        self.timeout_slack_s = float(timeout_slack_s)
        self.hang_timeout_s = float(hang_timeout_s)
        self.ss_timeout_s = float(ss_timeout_s)
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=AMPLITUDE_RANGE_MA, amplitude_units="mA"),
            signals=SIGNALS, min_step_s=PERIOD_S,
            initial_stim=StimState(frequency_hz=FREQUENCY_HZ, amplitude=0.0, pulse_width_ms=PULSE_WIDTH_MS, on=True))
        self._link: _Link | None = None
        self._k = 0
        self._stim = self._caps.initial_stim
        self._drive = self.drive_schedule[0][1]
        self.hello: dict | None = None
        self.pre_dbs_lfp = np.zeros(0)   # the 2.02 s before DBS onset (samples at i/2000 s after the steady state + 0.5 ms)
        self.history: list[dict] = []    # one record per controller call: t, beta, rate, drive, commanded, delivered
        self._ckpt_req: Path | None = None   # checkpoint_next_step: where the next step's model checkpoint goes
        self._ckpt_ack: dict | None = None   # the model's report of the checkpoint it wrote
        self.resumed_from: dict | None = None

    # -- Plant ------------------------------------------------------------------------------------
    @property
    def identity(self) -> dict:
        """What a saved closed-loop run (or a checkpoint of one) depends on beyond its controller
        and scenario: the model changes we apply (patches), our glue on both sides of the pipe
        (``IDENTITY_FILES``, with the upstream pin in fetch.py) and the memory mode. The core
        scenario runner refuses to reuse a run, or resume a checkpoint, whose plant identity differs."""
        h = hashlib.sha256()
        for f in sorted((HERE / "patches").glob("*.patch")) + [HERE / name for name in IDENTITY_FILES]:
            h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
        return {"model_sha256": h.hexdigest(), "bounded": self.bounded}

    def accepts_identity(self, old: dict | None) -> bool:
        """Whether a saved run made at plant identity ``old`` can be reused as if made now: this
        version's identity, or an earlier one in ``COMPATIBLE_IDENTITIES`` with the same memory mode."""
        if not isinstance(old, dict):
            return False
        if old == self.identity:
            return True
        return set(old) == {"model_sha256", "bounded"} and old["bounded"] == self.bounded \
            and old["model_sha256"] in COMPATIBLE_IDENTITIES

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    @property
    def t_s(self) -> float:
        return self._k * PERIOD_S

    def reset(self, seed: int | None = None) -> Observation:
        self.close()
        if seed is not None:
            self.seed = int(seed)
        steady = self._steady_state or self.steady_state_file()
        out = self._out or (ROOT / "runs" / "fleming2020" / "plant" / f"seed{self.seed}-{os.getpid()}-{id(self):x}")
        self._drive = self.drive_schedule[0][1]
        self._link = _Link(self.driver_command(Path(out), Path(steady)), Path(out) / "model.log")
        try:
            hello = self._link.recv(self.startup_timeout_s, max(self.hang_timeout_s, self.startup_timeout_s))
            if hello.get("type") != "hello" or hello.get("protocol") != PROTOCOL:
                raise ProtocolError(f"expected hello (protocol {PROTOCOL}), got {hello!r}")
            self.hello = hello
            obs = self._recv_obs(0, DBS_ONSET_AFTER_SS_MS)
        except BaseException:
            self.close()
            raise
        self._k = 0
        self._stim = self._caps.initial_stim
        self.pre_dbs_lfp = np.asarray(obs["lfp_mV"], dtype=float)
        self.history = [self._record(obs, None, None)]
        return Observation(0.0, 0.0, {"beta_arv": np.array([obs["beta_arv"]]), "lfp": np.zeros(0),
                                      "cortical_rate": np.array([obs["cortical_rate_pps"]])},
                           {s.name: s for s in SIGNALS})

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        if self._link is None:
            raise RuntimeError("reset() the plant first")
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        n = whole_steps(duration_s, PERIOD_S)
        if n is None:
            raise ValueError(f"duration {duration_s} s is not a whole number of {PERIOD_S} s steps")
        if (self._k + n) * PERIOD_S > self.max_duration_s + 1e-9:
            raise ValueError(f"stepping to {(self._k + n) * PERIOD_S:g} s passes max_duration_s={self.max_duration_s:g}")
        stim = self._stim.apply(command)
        t0 = self.t_s
        beta, rate, lfp, pulses = [], [], [], []
        try:
            for i in range(n):
                k = self._k
                drive = drive_at(self.drive_schedule, k * PERIOD_S)
                msg = {"type": "cmd", "k": k, "amplitude_mA": float(stim.amplitude),
                       "drive": drive if drive != self._drive else None}
                ckpt = self._ckpt_req if i == n - 1 else None
                if ckpt is not None:
                    (ckpt / "model").mkdir(parents=True, exist_ok=True)
                    msg["checkpoint"] = str((ckpt / "model").resolve())
                self._link.send(msg)
                self._drive = drive
                if ckpt is not None:
                    self._ckpt_ack = self._recv_checkpoint(k, ckpt)
                    self._ckpt_req = None
                obs = self._recv_obs(k + 1, PERIOD_S * 1000.0)
                got = obs["delivered"]
                if got is None:
                    raise ProtocolError(f"call {k}: the script wrote no DBS segment for the next period")
                if got["onsets_s"] and got["amplitude_mA"] != float(stim.amplitude):
                    self._link.kill()
                    raise ProtocolError(f"call {k}: commanded {stim.amplitude} mA, the script delivered {got['amplitude_mA']} mA")
                self._k = k + 1
                beta.append(obs["beta_arv"])
                rate.append(obs["cortical_rate_pps"])
                lfp.append(np.asarray(obs["lfp_mV"], dtype=float))
                m = len(got["onsets_s"])
                pulses.append(Pulses(np.asarray(got["onsets_s"], dtype=float), np.full(m, got["amplitude_mA"]),
                                     np.asarray(got["widths_ms"], dtype=float)) if got["amplitude_mA"] > 0 else Pulses.empty())
                self.history.append(self._record(obs, float(stim.amplitude), drive))
        except BaseException:
            self.close()
            raise
        self._stim = stim
        values = {"beta_arv": np.asarray(beta, dtype=float), "lfp": np.concatenate(lfp),
                  "cortical_rate": np.asarray(rate, dtype=float)}
        return StepResult(Observation(t0, self.t_s, values, {s.name: s for s in SIGNALS}), Pulses.concat(pulses), stim)

    # -- checkpoints (pawtrace.checkpoint.Checkpointable; the scenario runner drives them) -------------
    @property
    def checkpoint_problem(self) -> str | None:
        """Why this plant can't save checkpoints, or None (the model process says so at hello)."""
        if not self.bounded:
            return "checkpoints need a bounded plant (bounded=True)"
        return (self.hello or {}).get("checkpoint_problem")

    def checkpoint_next_step(self, path: str | Path) -> None:
        """Have the next ``step`` end with a checkpoint in ``path``: the model process saves its
        state into ``path/model`` at the end of the step's last controller call (stepper.py
        § Checkpoints); ``save_checkpoint(path)`` adds this side's after the step returns."""
        if not self.bounded:
            raise ValueError("checkpoints need a bounded plant (bounded=True)")
        if self._link is None:
            raise RuntimeError("reset() the plant first")
        self._ckpt_req = Path(path)
        self._ckpt_ack = None

    def save_checkpoint(self, path: str | Path) -> dict:
        """This side's state, next to the model's (``checkpoint_next_step(path)`` must have come
        before the last step). Writes ``plant.json`` and ``plant.npz``; returns a summary."""
        path = Path(path)
        ack = self._ckpt_ack
        if ack is None or Path(ack["path"]) != (path / "model").resolve():
            raise RuntimeError(f"no model checkpoint in {path}: call checkpoint_next_step({str(path)!r}) before the step")
        self._ckpt_ack = None
        if ack.get("error"):
            raise RuntimeError(f"the model couldn't save its checkpoint in {path / 'model'}: {ack['error']}")
        np.savez(path / "plant.npz", pre_dbs_lfp=self.pre_dbs_lfp)
        state = {"format": CHECKPOINT_FORMAT, "k": self._k, "seed": self.seed, "identity": self.identity,
                 "drive_schedule": [list(x) for x in self.drive_schedule], "max_duration_s": self.max_duration_s,
                 "stim": dict(vars(self._stim)), "drive": self._drive, "hello": self.hello, "history": self.history,
                 "model": {x: ack.get(x) for x in ("k", "files", "save_s", "sim_t_ms")}}
        tmp = path / "plant.json.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(path / "plant.json")
        return {"k": self._k, "model_call": ack["k"], "model_save_s": ack.get("save_s"), "model_files": ack.get("files")}

    def load_checkpoint(self, path: str | Path, state: dict | None = None) -> Observation:
        """In place of ``reset``: start the model from the checkpoint in ``path`` and carry on.

        The model re-simulates the controller period that ended at the checkpoint (it saved its
        state before simulating it); that observation must equal the saved one to the last bit, or
        this raises ``ProtocolError``. Returns it, as ``step`` returned it (one call)."""
        path = Path(path)
        st = json.loads((path / "plant.json").read_text())
        if st.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: not a Fleming plant checkpoint ({st.get('format')!r})")
        mine = {"seed": self.seed, "identity": self.identity, "max_duration_s": self.max_duration_s,
                "drive_schedule": [list(x) for x in self.drive_schedule]}
        theirs = {x: st.get(x) for x in mine}
        if theirs != mine:
            raise ValueError(f"{path} was saved by a plant with other settings or code:\n  then {theirs}\n  now  {mine}")
        self.close()
        k = int(st["k"])
        self._drive = st["drive"]
        out = self._out or (ROOT / "runs" / "fleming2020" / "plant" / f"seed{self.seed}-{os.getpid()}-{id(self):x}")
        model = (path / "model").resolve()
        cmd = self.driver_command(Path(out), model / "neuron.bin") + ["--resume", str(model)]
        self._link = _Link(cmd, Path(out) / "model.log")
        try:
            hello = self._link.recv(self.startup_timeout_s, max(self.hang_timeout_s, self.startup_timeout_s))
            if hello.get("type") != "hello" or hello.get("protocol") != PROTOCOL:
                raise ProtocolError(f"expected hello (protocol {PROTOCOL}), got {hello!r}")
            if hello.get("resumed_from_call") != k - 1:
                raise ProtocolError(f"the model resumed from call {hello.get('resumed_from_call')}, expected {k - 1}")
            obs = self._recv_obs(k, PERIOD_S * 1000.0)
            last = st["history"][-1]
            again = self._record(obs, last["commanded_mA"], last["drive"])
            if again != last:
                diff = {x: (last.get(x), again.get(x)) for x in last if last.get(x) != again.get(x)}
                raise ProtocolError(f"the resumed model doesn't reproduce call {k} (saved, now): {diff}")
        except BaseException:
            self.close()
            raise
        self._k = k
        self._stim = StimState(**st["stim"])
        self.hello = st["hello"]
        self.history = st["history"]
        self.pre_dbs_lfp = np.load(path / "plant.npz", allow_pickle=False)["pre_dbs_lfp"]
        self.resumed_from = {"k": k, "model_call": k - 1, "resumed_hello_pid": hello.get("pid")}
        values = {"beta_arv": np.array([obs["beta_arv"]], dtype=float), "lfp": np.asarray(obs["lfp_mV"], dtype=float),
                  "cortical_rate": np.array([obs["cortical_rate_pps"]], dtype=float)}
        return Observation((k - 1) * PERIOD_S, k * PERIOD_S, values, {s.name: s for s in SIGNALS})

    def _recv_checkpoint(self, k: int, path: Path) -> dict:
        budget = self.timeout_slack_s + self.timeout_s_per_sim_ms * PERIOD_S * 1000.0
        ack = self._link.recv(budget, max(self.hang_timeout_s, budget))
        if ack.get("type") != "checkpoint" or ack.get("k") != k:
            self._link.kill()
            raise ProtocolError(f"expected the checkpoint of call {k}, got {str(ack)[:200]}")
        if Path(ack.get("path", "")) != (path / "model").resolve():
            self._link.kill()
            raise ProtocolError(f"the model saved call {k}'s checkpoint to {ack.get('path')}, not {path / 'model'}")
        return ack

    # -- the rest -------------------------------------------------------------------------------------
    def close(self) -> None:
        """Stop the model process (``stop``, then its process group is killed)."""
        self._ckpt_req = self._ckpt_ack = None
        link, self._link = self._link, None
        if link is None:
            return
        try:
            if link.proc.poll() is None:
                link.send({"type": "stop"})
                link.proc.wait(timeout=30)
        except (ProtocolError, OSError, subprocess.TimeoutExpired):
            pass
        finally:
            link.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def driver_command(self, out: Path, steady: Path) -> list:
        """The model process's command line, without ``--fds`` (the plant adds it)."""
        if not VENV_PY.exists():
            raise RuntimeError("Fleming 2020 module not installed: run `bash extras/fleming2020/install.sh`")
        # whole periods past max_duration_s, so every call up to it writes its DBS segment
        runtime_ms = DBS_ONSET_AFTER_SS_MS + self.max_duration_s * 1000.0 + 2 * PERIOD_S * 1000.0
        cmd = [str(VENV_PY), "-I", str(RUNNER), "step", "--out", str(out), "--steady-state", str(steady),
               "--seed", str(self.seed), "--runtime-ms", repr(runtime_ms), "--drive0", json.dumps(self._drive)]
        return cmd if self.bounded else cmd + ["--unbounded"]

    def model_memory(self) -> dict:
        """The model process's resident memory now and its peak (MB, from /proc; empty if not running)."""
        link = self._link
        if link is None or link.proc.poll() is not None:
            return {}
        try:
            text = Path(f"/proc/{link.proc.pid}/status").read_text()
        except OSError:
            return {}
        out = {}
        for line in text.splitlines():
            key, _, val = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                out[key] = int(val.split()[0]) / 1024.0
        return out

    def steady_state_file(self) -> Path:
        """This seed's steady state: reused when its key matches, else simulated (about 23 min)."""
        ss_dir = self.ss_root / f"ss{self.seed}"
        # Plants run side by side (one process per run): one lock per seed, so only one of them
        # checks or rebuilds the steady state at a time and none reads a half-written file.
        self.ss_root.mkdir(parents=True, exist_ok=True)
        with open(self.ss_root / f".ss{self.seed}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._steady_state_locked(ss_dir)

    def _steady_state_locked(self, ss_dir: Path) -> Path:
        cmd = [str(VENV_PY), "-I", str(RUNNER), "steady-state", "--out", str(ss_dir), "--seed", str(self.seed),
               "--timeout-s", repr(self.ss_timeout_s)]
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True, env=_clean_env(), text=True)
        try:
            text, _ = proc.communicate(timeout=self.ss_timeout_s + 300.0)
        except BaseException:
            _kill_group(proc)
            raise
        if proc.returncode:
            raise RuntimeError(f"steady state for seed {self.seed} failed (exit {proc.returncode}):\n{text[-2000:]}")
        return ss_dir / "steady_state.bin"

    def _recv_obs(self, k: int, sim_ms: float) -> dict:
        budget = self.timeout_slack_s + self.timeout_s_per_sim_ms * sim_ms
        obs = self._link.recv(budget, max(self.hang_timeout_s, budget))
        if obs.get("type") != "obs" or obs.get("k") != k:
            self._link.kill()
            raise ProtocolError(f"expected the observation of call {k}, got {str(obs)[:200]}")
        if not math.isclose(obs["t_s"], k * PERIOD_S, abs_tol=1e-9):
            self._link.kill()
            raise ProtocolError(f"call {k} came at t={obs['t_s']} s")
        n = len(obs["lfp_mV"])
        if k > 0 and n != int(round(PERIOD_S * FS_HZ)):
            self._link.kill()
            raise ProtocolError(f"call {k}: {n} LFP samples, expected {int(round(PERIOD_S * FS_HZ))}")
        return obs

    @staticmethod
    def _record(obs: dict, commanded: float | None, drive: str | None) -> dict:
        d = obs.get("delivered") or {}
        return {"k": obs["k"], "t_s": obs["t_s"], "beta_arv": obs["beta_arv"],
                "cortical_rate_pps": obs["cortical_rate_pps"], "drive": drive, "bias_nA": obs["bias_nA"],
                "commanded_mA": commanded, "delivered_mA": d.get("amplitude_mA"),
                "pulses": len(d.get("onsets_s", [])), "gpe_entrained": d.get("gpe_entrained")}
