# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Run Fleming, Dunn & Lowery (2020)'s model, as the authors published it, from our glue.

Runs inside the extra's own environment (``extras/fleming2020/.venv``, Python 3.8; see
install.sh). The model is the authors' scripts in ``.upstream/``, patched only by
``patches/0001-runnable-dbs-off.patch``. Each run gets its own work folder of symlinks to
``.upstream/``, so ``steady_state.bin`` and outputs never collide.

    python runner.py --check
    python runner.py steady-state --out DIR [--seed 0] [--timeout-s S]
    python runner.py run --dbs-mA 0|2.5 --out DIR --steady-state FILE [--seed 0] [--runtime-ms 32000] [--timeout-s S]
    python runner.py pair --out DIR [--seed 0] [--runtime-ms 32000] [--dbs-mA 2.5] [--timeout-s S] [--reuse]
    python runner.py pulses --out DIR --schedule FILE [--seed 0] [--runtime-ms MS] [--rec-interval-ms 0.1] [--timeout-s S] [--reuse]
    python runner.py step --out DIR --steady-state FILE --fds IN,OUT [--seed 0] [--runtime-ms MS] [--drive0 high] [--unbounded] [--resume CKPT]

``pair`` = the authors' steady state (6 s), then DBS off and open-loop DBS from it, side by
side, same seed. The network is the published (parkinsonian) one; the authors' code has no
healthy network (README.md § Healthy condition).

Beta drive: ``constant`` (default) holds the cortical bias at its beta level throughout (the
modulation signal is all zeros, i.e. what the authors' steady-state run does); ``bursts:<k>``
uses the authors' beta-burst modulation signal ``burst_times_<k>/burst_level_<k>.txt``.

``pulses`` = the steady state, then one run that plays a pulse schedule (a JSON file: onsets
in ms after the steady state, amplitude, phase widths) instead of the controller's 130 Hz train
(patches/0002-pulse-schedule.patch), with the LFP sampled every ``--rec-interval-ms``.

``step`` = one run from a steady state whose controller is the caller: the model process (this
process, after ``exec``) trades one JSON line per 20 ms controller call over the file descriptors
``--fds`` (patches/0003-external-stepping.patch, stepper.py; plant.py is the caller's side).
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch  # noqa: E402

UPSTREAM = fetch.UPSTREAM
BOOT = HERE / "_boot.py"
SS_SCRIPT = "run_CBG_Model_to_SS.py"
DBS_SCRIPT = "run_CBG_Model_Amplitude_Modulation_Controller.py"
OVERLAY = ("common/control.py", "neuron/__init__.py", "neuron/simulator.py", "neuron/standardmodels/electrodes.py")

# Fixed in the authors' scripts: steady state 6000 ms; LFP sampled every 0.5 ms; DBS 130 Hz,
# 60 us pulses (amplitude set by the controller); first controller call (DBS onset) at
# steady state + 2000 ms window + 20 ms.
STEADY_STATE_MS = 6000.0
FS_HZ = 2000.0
DBS_FREQUENCY_HZ = 130.0
DBS_PULSE_WIDTH_US = 60.0
DBS_ONSET_AFTER_SS_MS = 2020.0
BURST_START_MS = 6100.0  # first step time in the authors' modulation files
CONTROLLER_TS_MS = 20.0  # the DBS script's controller_sampling_time
# The patched script's Constant_Controller clips its output to MaxValue=3.0 mA (like the authors'
# PI controller), so a larger request would run at 3 mA while we'd record the request.
MAX_DBS_MA = 3.0
BETA_DRIVES = ("constant",) + tuple(f"bursts:{k}" for k in range(1, 11))

# Our PSD estimator, one setting for every series (the paper doesn't state one)
PSD = {"dedupe_chunk_boundaries": True, "method": "welch", "window": "hann", "nperseg": 2000, "noverlap": 1000, "detrend": "constant",
       "scaling": "density", "onesided": True, "discard_ms": 2100.0, "fmax_hz": 200.0}


# -- environment checks ------------------------------------------------------------------------
def check() -> list[str]:
    problems = []
    if not fetch.is_fetched():
        return [f"upstream not fetched at {fetch.COMMIT[:12]}: run install.sh"]
    if not fetch.patches_current():
        problems.append("patches/ changed since they were applied: run install.sh")
    if not (UPSTREAM / "x86_64" / ".libs" / "libnrnmech.so").exists():
        problems.append("model mechanisms not compiled: run install.sh")
    try:
        import pyNN
    except ImportError:
        return problems + ["PyNN not importable: run this with extras/fleming2020/.venv/bin/python"]
    pynn = Path(pyNN.__file__).parent
    if pyNN.__version__ != "0.9.4":
        problems.append(f"PyNN {pyNN.__version__}, expected 0.9.4")
    for f in OVERLAY:
        if not filecmp.cmp(UPSTREAM / "Updated_PyNN_Files" / f, pynn / f, shallow=False):
            problems.append(f"PyNN overlay missing: {f} (run install.sh)")
    return problems


# -- work folders ------------------------------------------------------------------------------
def workdir(path: Path) -> Path:
    """A folder whose entries are symlinks to the upstream checkout (minus .git), as an absolute path:
    the scripts run with this folder as their cwd, so every path handed to them must not be relative."""
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    for src in UPSTREAM.iterdir():
        dst = path / src.name
        if src.name != ".git" and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    return path


def _run_script(script: str, cwd: Path, seed: int, env: dict, log: Path, timeout_s: float | None) -> float:
    """Run one of the authors' scripts; its output goes to ``log`` line by line as it's printed, each
    line stamped with the seconds since start, so a long or killed run still shows how far it got."""
    import threading

    t0 = time.time()
    # The model runs in-process in _boot.py (no children of its own), so killing it stops all of it.
    proc = subprocess.Popen([sys.executable, "-u", str(BOOT), str(int(seed)), script], cwd=cwd,
                            env=dict(os.environ, **env, PYTHONUNBUFFERED="1"), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    with log.open("w") as fh:
        def copy() -> None:
            for line in proc.stdout:
                fh.write(f"[{time.time() - t0:9.1f}s] {line}")
                fh.flush()
        reader = threading.Thread(target=copy, daemon=True)
        reader.start()
        try:
            proc.wait(timeout=timeout_s)
        except BaseException as e:  # timeout, or a signal turned into SystemExit: never leave the model running
            proc.kill()
            proc.wait()
            reader.join(timeout=5)
            why = f"timeout after {timeout_s:g} s" if isinstance(e, subprocess.TimeoutExpired) else f"stopped: {type(e).__name__}"
            fh.write(f"[{time.time() - t0:9.1f}s] runner: killed ({why})\n")
            raise
        reader.join()
    if proc.returncode != 0:
        tail = log.read_text().splitlines()[-20:]
        raise RuntimeError(f"{script} failed (exit {proc.returncode}) in {cwd}:\n" + "\n".join(tail))
    return time.time() - t0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _key(**extra) -> dict:
    """What a DBS run depends on: the pin, every patch's content, the seeding boot script."""
    return {"commit": fetch.COMMIT, "patches_sha256": fetch.patch_digest(), "boot_sha256": _sha256(BOOT), **extra}


# The DBS scripts: the steady-state run never reads them, so patches to them don't touch it.
DBS_SCRIPTS = (DBS_SCRIPT, "run_CBG_Model_Frequency_Modulation_Controller.py")


def _ss_key(seed: int) -> dict:
    """What a steady state depends on: the pin, what the patches changed outside the DBS scripts
    (the steady-state script and anything it could read), the seeding boot script."""
    h = hashlib.sha256(subprocess.run(["git", "diff", "--binary", "HEAD", "--", "."] + [f":!{s}" for s in DBS_SCRIPTS],
                                      cwd=UPSTREAM, capture_output=True, check=True).stdout)
    # `git apply` leaves files a patch creates untracked, outside `git diff`: hash them too
    for name in sorted(_files_patches_create()):
        if name not in DBS_SCRIPTS:
            h.update(b"\0" + name.encode() + b"\0" + (UPSTREAM / name).read_bytes())
    return {"commit": fetch.COMMIT, "patched_sha256": h.hexdigest(), "boot_sha256": _sha256(BOOT), "seed": int(seed)}


def _files_patches_create() -> set:
    """Paths the patches add (a `--- /dev/null` hunk header), relative to the upstream root."""
    created = set()
    for p in fetch.patches():
        lines = p.read_text().splitlines()
        for a, b in zip(lines, lines[1:]):
            if a.startswith("--- /dev/null") and b.startswith("+++ b/"):
                created.add(b[len("+++ b/"):].strip())
    return created


def require_current_patches(unread=()) -> None:
    """Cache keys hash patches/ as it is now, so refuse to simulate unless .upstream/ holds exactly
    those patches; otherwise old-patch output would be stamped with the new patches' hash. A run that
    never reads the files ``unread`` only needs the patches touching anything else to be applied."""
    if not (fetch.patches_current_except(unread) if unread else fetch.patches_current()):
        raise RuntimeError("patches/ changed since they were applied to .upstream/: run install.sh")


SIM_DT_MS = 0.01            # the scripts' integration step
DEFAULT_REC_INTERVAL_MS = 0.5  # the scripts' own LFP sampling (2 kHz)
DBS_GRID_START_MS = 10.0    # the DBS signal's time grid starts 10 ms after the steady state


def check_rec_interval(rec_interval_ms: float) -> None:
    """The recorders sample on the integration grid, and a 20 ms controller period must hold a
    whole number of samples (the LFP is built chunk by chunk, see drop_boundary_repeats)."""
    ok = rec_interval_ms > 0
    if ok:
        n_dt, n_call = rec_interval_ms / SIM_DT_MS, CONTROLLER_TS_MS / rec_interval_ms
        ok = abs(n_dt - round(n_dt)) < 1e-9 and abs(n_call - round(n_call)) < 1e-9
    if not ok:
        raise ValueError(f"rec_interval_ms={rec_interval_ms}: must be a multiple of {SIM_DT_MS} ms dividing {CONTROLLER_TS_MS} ms")


def check_schedule(schedule: dict, runtime_ms: float) -> None:
    """Refuse a pulse schedule the patched script can't play as written."""
    amp = float(schedule["amplitude_mA"])
    if not 0.0 < amp <= MAX_DBS_MA:
        raise ValueError(f"amplitude_mA={amp}: the GPe entrainment table and the controller run 0..{MAX_DBS_MA} mA")
    widths = [float(schedule["phase1_ms"]), float(schedule.get("interphase_ms", 0.0)), float(schedule.get("phase2_ms", 0.0))]
    if widths[0] <= 0 or min(widths) < 0:
        raise ValueError(f"phase widths must be >= 0 with phase1 > 0, got {widths}")
    for w in widths:
        if abs(w / SIM_DT_MS - round(w / SIM_DT_MS)) > 1e-6:
            raise ValueError(f"phase width {w} ms is not a whole number of {SIM_DT_MS} ms steps")
    if not 0.0 <= float(schedule.get("phase2_ratio", 0.0)) <= 1.0:
        raise ValueError("phase2_ratio must be in 0..1")
    onsets = [float(t) for t in schedule["onsets_ms"]]
    if not onsets:
        raise ValueError("empty pulse schedule")
    if any(b - a <= sum(widths) for a, b in zip(onsets, onsets[1:])):
        raise ValueError("onsets must increase, each pulse ending before the next starts")
    if onsets[0] <= DBS_GRID_START_MS or onsets[-1] + sum(widths) >= runtime_ms:
        raise ValueError(f"pulses must lie in ({DBS_GRID_START_MS}, {runtime_ms}) ms after the steady state")


def check_settings(dbs_mA: float, beta_drive: str) -> None:
    """Refuse what the patched script can't run as asked, before any simulation starts."""
    if not 0.0 <= float(dbs_mA) <= MAX_DBS_MA:
        raise ValueError(f"dbs_mA={dbs_mA}: the script's constant controller runs 0..{MAX_DBS_MA} mA")
    if beta_drive not in BETA_DRIVES:
        raise ValueError(f"beta_drive must be 'constant' or 'bursts:1'..'bursts:10', got {beta_drive!r}")


DRIVES = ("high", "low")   # cortical drive levels (stepper.py maps them to bias currents)
STEP_LABEL = "External_Controller"  # stepper.ExternalController.get_label()


def check_drive(drive) -> None:
    """'high', 'low', or a bias current in nA (0..1; calibration runs)."""
    if drive in DRIVES:
        return
    if isinstance(drive, (int, float)) and not isinstance(drive, bool) and 0.0 <= float(drive) <= 1.0:
        return
    raise ValueError(f"drive must be 'high', 'low' or a bias in nA (0..1), got {drive!r}")


# -- runs --------------------------------------------------------------------------------------
def steady_state(out: Path, seed: int = 0, timeout_s: float | None = None) -> Path:
    """The authors' steady-state run (6 s, constant beta-level bias, no DBS) -> out/steady_state.bin."""
    out = Path(out)
    ss, stamp = out / "steady_state.bin", out / "steady_state.json"
    # the key reads .upstream/ as patched, minus the DBS scripts a steady state never runs: only
    # trust it when everything else is at the current patches
    require_current_patches(unread=DBS_SCRIPTS)
    key = _ss_key(seed)
    if ss.exists() and stamp.exists() and json.loads(stamp.read_text()).get("key") == key:
        return ss
    workdir(out)
    ss.unlink(missing_ok=True)  # a run that writes nothing must not pass on the old file
    stamp.unlink(missing_ok=True)
    wall = _run_script(SS_SCRIPT, out, seed, {}, out / "steady_state.log", timeout_s)
    if not ss.exists():
        raise RuntimeError(f"{SS_SCRIPT} finished but wrote no steady_state.bin in {out}")
    stamp.write_text(json.dumps({"key": key, "wall_s": round(wall, 1)}))
    return ss


def _write_row(path: Path, values) -> None:
    path.write_text(",".join(f"{v:g}" for v in values) + "\n")


def run(out: Path, steady: Path, dbs_mA: float, seed: int = 0, runtime_ms: float = 32000.0,
        beta_drive: str = "constant", timeout_s: float | None = None, schedule: dict | None = None,
        rec_interval_ms: float = DEFAULT_REC_INTERVAL_MS) -> dict:
    """One run from the steady state with constant-amplitude DBS (0 = DBS off); raw outputs.

    With ``schedule`` the controller's train is replaced by the scheduled pulses (``dbs_mA`` must
    then be 0: the controller still runs, at 0 mA, and its output is ignored).
    """
    check_settings(dbs_mA, beta_drive)
    if schedule is not None:
        check_schedule(schedule, runtime_ms)
        if dbs_mA != 0.0:
            raise ValueError("a pulse schedule replaces the controller: run it with dbs_mA=0")
    check_rec_interval(rec_interval_ms)
    if schedule is None and rec_interval_ms != DEFAULT_REC_INTERVAL_MS:
        # the scripts design their beta filter (4th-order Chebyshev, b/a form) at the recording rate;
        # at 10 kHz it's numerically unstable (beta estimates ~1e59). Only pulse runs, which ignore
        # the controller, may change the rate.
        raise ValueError(f"rec_interval_ms={rec_interval_ms}: only pulse-schedule runs may leave the scripts' "
                         f"{DEFAULT_REC_INTERVAL_MS} ms (the controller's beta filter is unstable at other rates)")
    require_current_patches()
    out = workdir(out)
    shutil.copyfile(steady, out / "steady_state.bin")
    env = {"FLEMING_CONTROLLER": "constant", "FLEMING_CONSTANT_AMPLITUDE": repr(float(dbs_mA)),
           "FLEMING_RUNTIME_MS": repr(float(runtime_ms)), "FLEMING_OUTPUT_DIR": str(out / "output"),
           "FLEMING_REC_INTERVAL_MS": repr(float(rec_interval_ms))}
    if schedule is not None:
        (out / "pulse_schedule.json").write_text(json.dumps(schedule))
        env["FLEMING_PULSE_SCHEDULE"] = str(out / "pulse_schedule.json")
    if beta_drive == "constant":
        _write_constant_drive(out, env)
    else:  # bursts:<k>, checked above
        k = beta_drive.split(":")[1]
        env["FLEMING_BURST_TIMES"], env["FLEMING_BURST_LEVELS"] = f"burst_times_{k}.txt", f"burst_level_{k}.txt"
    # the authors' script writes under the controller's label but doesn't create the folders
    res = out / "output" / "Controller_Simulations" / "Amp" / ("Constant_Controller/%f%s" % (float(dbs_mA), "mA"))
    (res / "STN_Pop").mkdir(parents=True, exist_ok=True)
    wall = _run_script(DBS_SCRIPT, out, seed, env, out / "run.log", timeout_s)
    shutil.rmtree(res / "STN_Pop", ignore_errors=True)  # per-call soma voltages; unused, ~1600 files
    raw = {"wall_s": wall, **read_outputs(res)}
    if rec_interval_ms != DEFAULT_REC_INTERVAL_MS:  # the beta filter is unstable here (see above): unused, drop it
        raw["beta_arv"] = raw["beta_arv"] * float("nan")
    if schedule is not None:  # the patch prints how many GPe neurons the amplitude entrains
        import re
        m = re.search(r"Pulse schedule: (\d+) pulses, \S+ mA, (\d+) GPe neurons entrained", (out / "run.log").read_text())
        if not m or int(m.group(1)) != len(schedule["onsets_ms"]):
            raise RuntimeError("the script didn't report playing the pulse schedule")
        raw["gpe_entrained"] = int(m.group(2))
    delivered = sorted(set(raw["dbs_amplitude_mA"].tolist()))
    if delivered != [float(dbs_mA)]:
        raise RuntimeError(f"asked for {dbs_mA} mA, the controller delivered {delivered}")
    return raw


def _write_constant_drive(out: Path, env: dict) -> None:
    """All-zero modulation: the cortical bias stays at its beta level (the steady-state setting)."""
    _write_row(out / "burst_times_constant.txt", [BURST_START_MS, BURST_START_MS + 100.0])
    _write_row(out / "burst_level_constant.txt", [0.0, 0.0])
    env["FLEMING_BURST_TIMES"], env["FLEMING_BURST_LEVELS"] = "burst_times_constant.txt", "burst_level_constant.txt"


def _parent_death_kills_me() -> None:
    """Linux: SIGKILL this process when the process that started it dies (kept across exec), so a
    caller killed without cleanup never leaves the model running for the rest of its warm-up."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        return


def step(out: Path, steady: Path, fds: tuple, seed: int = 0, runtime_ms: float = 32000.0, drive0="high",
         bounded: bool = True, resume: Path | None = None) -> None:
    """Replace this process with the DBS script, stepped by the caller over ``fds`` (never returns).

    ``fds`` = (fd the model reads commands from, fd it writes observations to), both inherited from
    the caller. ``drive0`` holds from the steady state on (through the 2.02 s before the first call).
    ``bounded`` sets FLEMING_BOUNDED_MEMORY (stepper.py): memory stays flat however long the run.
    ``resume``: a checkpoint folder (stepper.py § Checkpoints) to continue from; its NEURON state
    is loaded where the script loads the steady state (``steady`` is then unused).
    The model's own output goes to this process's stdout.
    """
    check_drive(drive0)
    fd_in, fd_out = (int(x) for x in fds)
    require_current_patches()
    out = workdir(out)
    if resume is not None:
        if not bounded:
            raise ValueError("a checkpoint resumes bounded runs only")
        resume = Path(resume).resolve()
        shutil.copyfile(resume / "neuron.bin", out / "steady_state.bin")
    else:
        shutil.copyfile(steady, out / "steady_state.bin")
    env = {"FLEMING_STEP_FDS": f"{fd_in},{fd_out}", "FLEMING_STEP_DRIVE0": json.dumps(drive0),
           "FLEMING_GLUE_DIR": str(HERE), "FLEMING_RUNTIME_MS": repr(float(runtime_ms)),
           "FLEMING_OUTPUT_DIR": str(out / "output")}
    if bounded:
        env["FLEMING_BOUNDED_MEMORY"] = "1"
    if resume is not None:
        env["FLEMING_RESUME_DIR"] = str(resume)
    _write_constant_drive(out, env)
    (out / "output" / "Controller_Simulations" / "Amp" / STEP_LABEL / "STN_Pop").mkdir(parents=True, exist_ok=True)
    for fd in (fd_in, fd_out):
        os.set_inheritable(fd, True)
    os.chdir(out)
    _parent_death_kills_me()
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, "-u", str(BOOT), str(int(seed)), DBS_SCRIPT],
              dict(os.environ, **env, PYTHONUNBUFFERED="1"))


def read_outputs(res: Path) -> dict:
    import numpy as np
    import neo.io

    blk = neo.io.NeoMatlabIO(filename=str(res / "STN_LFP.mat")).read_block()
    lfp = np.asarray(blk.segments[0].analogsignals[0]).ravel()
    arv = np.loadtxt(res / "controller_beta_values.csv", delimiter=",", ndmin=1)
    amp = np.loadtxt(res / "controller_amplitude_values.csv", delimiter=",", ndmin=1)
    return {"lfp_mV": lfp, "beta_arv": arv, "dbs_amplitude_mA": amp}


# -- analysis ----------------------------------------------------------------------------------


def drop_boundary_repeats(lfp_mV, fs_hz: float = FS_HZ):
    """Put the DBS script's LFP stream on a plain time base: (lfp, count of padding samples dropped).

    Returns an array whose sample ``i`` is at ``i / fs_hz`` after the steady state.

    The script builds STN_LFP chunk by chunk. At each 20 ms controller call it reads the STN
    synaptic currents recorded since the last call, then clears the recorder. PyNN pads every chunk
    with a copy of its last sample (its length never matches the whole run's, see pyNN.neuron
    recording ``_get_all_signals``), so the stream holds one extra sample per call (41 per 40 at
    2 kHz). Read as is, that stretches time by 41/40 and pulls every frequency down 2.5%.

    The stream also starts with a placeholder (0.0 at index 0), and its first real sample is 0.5 ms
    after the steady state at any rate. At 2 kHz that's index 1, as it should be. At a faster rate,
    the samples between 0 and 0.5 ms are missing: 4 at 10 kHz (dec 7 2026, found by matching a
    10 kHz run sample for sample against the same run at 2 kHz). We find the first padding sample
    from the data, check every later one sits exactly one chunk apart, drop them, and fill the
    missing start with NaN, so every later sample keeps its true time.
    """
    import numpy as np

    x = np.asarray(lfp_mV, dtype=float)
    first = int(round(DBS_ONSET_AFTER_SS_MS * fs_hz / 1000.0))   # 4040 at 2 kHz: steady state -> first call
    step = int(round(CONTROLLER_TS_MS * fs_hz / 1000.0)) + 1      # 41 at 2 kHz
    max_missing = int(round(0.5 * fs_hz / 1000.0)) - 1             # samples between 0 and 0.5 ms
    for missing in range(max(max_missing, 0) + 1):
        idx = np.arange(first - missing, x.size, step)
        if idx.size and np.all(x[idx] == x[idx - 1]):
            break
    else:
        raise RuntimeError("LFP chunk boundaries don't hold the expected repeated samples")
    y = np.delete(x, idx)
    if missing:
        y = np.concatenate((y[:1], np.full(missing, np.nan), y[1:]))
    return y, int(idx.size)


def psd(lfp_mV, **over) -> dict:
    """One-sided Welch PSD of the bipolar STN LFP in V^2/Hz, from ``discard_ms`` after the steady state.

    The scripts label the LFP mV ("Syn_i is in units of nA -> LFP units are mV"); we convert to V.
    """
    import numpy as np
    from scipy import signal

    cfg = {**PSD, **over}
    x, dropped = drop_boundary_repeats(lfp_mV)
    x = x[int(cfg["discard_ms"] * FS_HZ / 1000.0):] * 1e-3  # V
    f, p = signal.welch(x, fs=FS_HZ, window=cfg["window"], nperseg=int(cfg["nperseg"]),
                        noverlap=int(cfg["noverlap"]), detrend=cfg["detrend"], scaling="density",
                        return_onesided=True)
    keep = f <= cfg["fmax_hz"]
    return {"freq_hz": f[keep].tolist(), "psd_V2_per_hz": p[keep].tolist(), "psd": cfg,
            "segment_s": x.size / FS_HZ, "boundary_repeats_dropped": dropped}


def summary(freq, p) -> dict:
    import numpy as np

    f, p = np.asarray(freq), np.asarray(p)

    def mean(lo, hi):
        return float(p[(f >= lo) & (f <= hi)].mean())

    def peak(lo, hi):
        m = (f >= lo) & (f <= hi)
        return float(f[m][np.argmax(p[m])]), float(p[m].max())

    pk_f, pk = peak(13, 30)
    return {"beta_peak_hz": pk_f, "beta_peak": pk, "max_2_150": peak(2, 150)[1], "argmax_2_150_hz": peak(2, 150)[0],
            "median_5_100": float(np.median(p[(f >= 5) & (f <= 100)])), "mean_22_30": mean(22, 30),
            "max_128_132": peak(128, 132)[1]}


def identity(seed: int, ss_seed: int, runtime_ms: float, dbs_mA: float, beta_drive: str) -> dict:
    """Everything a pair's simulations depend on; a saved pair is reused only if it matches."""
    return {**_key(seed=int(seed), ss_seed=int(ss_seed)), "runner_sha256": _sha256(Path(__file__)),
            "runtime_ms": float(runtime_ms), "dbs_mA": float(dbs_mA), "beta_drive": beta_drive}


# Each `run` child caps its own simulation at timeout_s; the PSD and file writes come after, so
# the wait on the child allows this much more before it's killed.
ANALYSIS_MARGIN_S = 300.0


def _run_children(cmds: dict, parallel: bool, timeout_s: float | None) -> dict:
    """Run ``runner.py run`` children, each in its own process group (it holds the model process),
    and kill every group still alive on a timeout, an error or a signal: no orphaned simulations."""
    procs: dict = {}
    cap = None if timeout_s is None else float(timeout_s) + ANALYSIS_MARGIN_S
    try:
        if parallel:
            for c, cmd in cmds.items():  # one at a time, so a failed second spawn still cleans up the first
                procs[c] = subprocess.Popen(cmd, start_new_session=True)
            deadline = None if cap is None else time.monotonic() + cap
            return {c: p.wait(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
                    for c, p in procs.items()}
        codes = {}
        for c, cmd in cmds.items():
            procs[c] = subprocess.Popen(cmd, start_new_session=True)
            codes[c] = procs[c].wait(timeout=cap)
        return codes
    finally:
        for p in procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()


def pair(out: Path, seed: int = 0, runtime_ms: float = 32000.0, dbs_mA: float = 2.5, beta_drive: str = "constant",
         parallel: bool = True, timeout_s: float | None = None, psd_over: dict | None = None,
         ss_seed: int | None = None, ss_dir: Path | None = None, reuse: bool = False) -> dict:
    """Steady state, then DBS off and DBS on from it (same seed); spectra + summary -> out/result.json.

    ``ss_seed`` seeds the steady-state run (default: ``seed``); ``ss_dir`` lets several seeds share
    one steady state (it's the slow part: about 20 min of a 6 s run on our workstation).
    ``timeout_s`` caps each simulation process. ``reuse`` returns a saved pair whose
    ``identity`` matches (re-analysed from its raw.npz if only the PSD settings differ).
    """
    check_settings(dbs_mA, beta_drive)
    out = Path(out)
    ss_seed = seed if ss_seed is None else ss_seed
    ident = identity(seed, ss_seed, runtime_ms, dbs_mA, beta_drive)
    psd_eff = {**PSD, **(psd_over or {})}
    saved = out / "result.json"
    if reuse and saved.exists():
        r = json.loads(saved.read_text())
        if r.get("identity") == ident:
            return r if r.get("psd") == psd_eff else reanalyse(out, psd_over or {})
    require_current_patches()  # a matching identity was made under current patches; new runs must be too
    ss_dir = Path(ss_dir) if ss_dir else out / "steady_state"
    ss = steady_state(ss_dir, seed=ss_seed, timeout_s=timeout_s)
    conds = {"dbs_off": 0.0, "dbs_on": float(dbs_mA)}
    cmds = {c: [sys.executable, str(Path(__file__)), "run", "--dbs-mA", repr(a), "--out", str(out / c),
                "--steady-state", str(ss), "--seed", str(seed), "--runtime-ms", repr(float(runtime_ms)),
                "--beta-drive", beta_drive, "--psd", json.dumps(psd_over or {})]
                + (["--timeout-s", repr(float(timeout_s))] if timeout_s else []) for c, a in conds.items()}
    saved.unlink(missing_ok=True)  # never leave an old result beside new runs
    codes = _run_children(cmds, parallel, timeout_s)
    if any(codes.values()):
        raise RuntimeError(f"runs failed: {codes}")
    result = {"seed": int(seed), "ss_seed": int(ss_seed), "runtime_ms": float(runtime_ms), "beta_drive": beta_drive,
              "dbs_on": {"amplitude_mA": float(dbs_mA), "frequency_Hz": DBS_FREQUENCY_HZ,
                         "pulse_width_us": DBS_PULSE_WIDTH_US},
              "psd": psd_eff, "commit": fetch.COMMIT,
              "patches": [p.name for p in fetch.patches()], "identity": ident,
              "steady_state_wall_s": json.loads((ss_dir / "steady_state.json").read_text())["wall_s"],
              "conditions": {c: json.loads((out / c / "run.json").read_text()) for c in conds}}
    off, on = result["conditions"]["dbs_off"], result["conditions"]["dbs_on"]
    result["dbs_beta_ratio_22_30"] = on["mean_22_30"] / off["mean_22_30"]
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def pulses_identity(seed: int, ss_seed: int, runtime_ms: float, schedule: dict, rec_interval_ms: float,
                    beta_drive: str) -> dict:
    """Everything a pulse-schedule run depends on; a saved one is reused only if it matches."""
    return {**_key(seed=int(seed), ss_seed=int(ss_seed)), "runner_sha256": _sha256(Path(__file__)),
            "runtime_ms": float(runtime_ms), "rec_interval_ms": float(rec_interval_ms),
            "beta_drive": beta_drive, "schedule": schedule}


def pulses(out: Path, schedule: dict, seed: int = 0, runtime_ms: float = 6000.0, rec_interval_ms: float = 0.1,
           beta_drive: str = "constant", timeout_s: float | None = None, ss_seed: int | None = None,
           ss_dir: Path | None = None, reuse: bool = False) -> dict:
    """Steady state, then one run that plays ``schedule``; the STN LFP -> out/lfp.npz + out/result.json.

    ``lfp.npz`` holds ``lfp_mV`` (the scripts' bipolar STN LFP, chunk-boundary repeats dropped, so
    sample ``i`` is at ``i / fs_hz`` s after the steady state) and ``fs_hz``. Analysis is the
    caller's: this module only simulates.
    """
    check_settings(0.0, beta_drive)
    check_schedule(schedule, runtime_ms)
    check_rec_interval(rec_interval_ms)
    out = Path(out)
    ss_seed = seed if ss_seed is None else ss_seed
    ident = pulses_identity(seed, ss_seed, runtime_ms, schedule, rec_interval_ms, beta_drive)
    saved = out / "result.json"
    if reuse and saved.exists() and (out / "lfp.npz").exists():
        r = json.loads(saved.read_text())
        if r.get("identity") == ident:
            return r
    require_current_patches()
    ss_dir = Path(ss_dir) if ss_dir else out / "steady_state"
    ss = steady_state(ss_dir, seed=ss_seed, timeout_s=timeout_s)
    saved.unlink(missing_ok=True)
    (out / "lfp.npz").unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__)), "run", "--dbs-mA", "0.0", "--out", str(out / "run"),
           "--steady-state", str(ss), "--seed", str(seed), "--runtime-ms", repr(float(runtime_ms)),
           "--beta-drive", beta_drive, "--rec-interval-ms", repr(float(rec_interval_ms)),
           "--schedule", json.dumps(schedule)] + (["--timeout-s", repr(float(timeout_s))] if timeout_s else [])
    codes = _run_children({"run": cmd}, parallel=False, timeout_s=timeout_s)
    if codes["run"]:
        raise RuntimeError(f"pulse run failed: exit {codes['run']}")
    import numpy as np
    raw = np.load(out / "run" / "raw.npz")
    fs = 1000.0 / float(rec_interval_ms)
    lfp, dropped = drop_boundary_repeats(raw["lfp_mV"], fs)
    expect = int(round(float(runtime_ms) * fs / 1000.0))
    if abs(lfp.size - expect) > 2:  # the stream must cover the run at fs, or the time base is off
        raise RuntimeError(f"LFP has {lfp.size} samples after dropping repeats, expected about {expect}")
    np.savez_compressed(out / "lfp.npz", lfp_mV=lfp, fs_hz=fs)
    run_info = json.loads((out / "run" / "run.json").read_text())
    result = {"seed": int(seed), "ss_seed": int(ss_seed), "runtime_ms": float(runtime_ms),
              "rec_interval_ms": float(rec_interval_ms), "fs_hz": fs, "beta_drive": beta_drive,
              "schedule": schedule, "commit": fetch.COMMIT, "patches": [p.name for p in fetch.patches()],
              "identity": ident, "lfp_samples": int(lfp.size), "boundary_repeats_dropped": dropped,
              "wall_s": run_info["wall_s"], "gpe_entrained": run_info.get("gpe_entrained"),
              "steady_state_wall_s": json.loads((ss_dir / "steady_state.json").read_text())["wall_s"]}
    saved.write_text(json.dumps(result, indent=1))
    return result


def reanalyse(out: Path, psd_over: dict) -> dict:
    """Recompute run.json / result.json of a pair folder from its saved raw.npz (no simulation)."""
    import numpy as np

    out = Path(out)
    result = json.loads((out / "result.json").read_text())
    for c in ("dbs_off", "dbs_on"):
        info = json.loads((out / c / "run.json").read_text())
        spec = psd(np.load(out / c / "raw.npz")["lfp_mV"], **psd_over)
        info.update(spec, **summary(spec["freq_hz"], spec["psd_V2_per_hz"]))
        (out / c / "run.json").write_text(json.dumps(info))
        result["conditions"][c] = info
    result["psd"] = {**PSD, **psd_over}
    off, on = result["conditions"]["dbs_off"], result["conditions"]["dbs_on"]
    result["dbs_beta_ratio_22_30"] = on["mean_22_30"] / off["mean_22_30"]
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def _exit_on_signal(signum, frame):
    raise SystemExit(128 + signum)  # unwinds through _run_children's / subprocess.run's cleanup


def main(argv: list[str]) -> int:
    # SIGTERM from a caller or a timeout, SIGHUP from a closed terminal: the `run` children sit in
    # their own process groups, so this process has to stop them on its way out
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("steady-state")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--timeout-s", type=float, default=None)
    r = sub.add_parser("run")
    r.add_argument("--dbs-mA", type=float, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--steady-state", type=Path, required=True)
    r.add_argument("--schedule", type=json.loads, default=None, help="JSON pulse schedule (replaces the controller's train)")
    r.add_argument("--rec-interval-ms", type=float, default=DEFAULT_REC_INTERVAL_MS)
    q = sub.add_parser("pulses", help="steady state, then one run playing a pulse schedule")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--schedule", type=Path, required=True, help="JSON file: onsets_ms, amplitude_mA, phase1_ms, ...")
    q.add_argument("--rec-interval-ms", type=float, default=0.1)
    q.add_argument("--ss-seed", type=int, default=None)
    q.add_argument("--ss-dir", type=Path, default=None)
    q.add_argument("--reuse", action="store_true")
    p = sub.add_parser("pair")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dbs-mA", type=float, default=2.5)
    p.add_argument("--serial", action="store_true")
    p.add_argument("--ss-seed", type=int, default=None, help="seed of the steady-state run (default: --seed)")
    p.add_argument("--ss-dir", type=Path, default=None, help="shared steady-state folder")
    p.add_argument("--reuse", action="store_true", help="return a saved pair with the same identity")
    for x in (r, p, q):
        x.add_argument("--timeout-s", type=float, default=None, help="cap per simulation process")
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--runtime-ms", type=float, default=32000.0)
        x.add_argument("--beta-drive", default="constant")
    for x in (r, p):
        x.add_argument("--psd", type=json.loads, default={}, help="JSON overrides for PSD settings")
    t = sub.add_parser("step", help="one run stepped by the caller over two file descriptors (plant.py)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steady-state", type=Path, required=True)
    t.add_argument("--fds", required=True, help="IN,OUT: the fds the model reads commands from and writes observations to")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--runtime-ms", type=float, required=True)
    t.add_argument("--drive0", type=json.loads, default='"high"', help='JSON: "high", "low" or a bias in nA')
    t.add_argument("--unbounded", action="store_true", help="the script's full-length DBS vectors and recordings")
    t.add_argument("--resume", type=Path, default=None, help="continue from this checkpoint folder (stepper.py)")
    n = sub.add_parser("reanalyse", help="recompute run.json / result.json from saved raw.npz (no simulation)")
    n.add_argument("--out", type=Path, required=True, help="a pair folder")
    n.add_argument("--psd", type=json.loads, default={})
    a = ap.parse_args(argv)
    if a.check:
        bad = check()
        for x in bad:
            print("error ", x)
        if not bad:
            print(f"ok  Fleming 2020 model ready (upstream {fetch.COMMIT[:12]}, PyNN overlay, mechanisms)")
        return 1 if bad else 0
    if a.cmd == "steady-state":
        print(steady_state(a.out, a.seed, timeout_s=a.timeout_s))
    elif a.cmd == "run":
        import numpy as np
        raw = run(a.out, a.steady_state, a.dbs_mA, a.seed, a.runtime_ms, a.beta_drive, timeout_s=a.timeout_s,
                  schedule=a.schedule, rec_interval_ms=a.rec_interval_ms)
        np.savez_compressed(a.out / "raw.npz", lfp_mV=raw["lfp_mV"], beta_arv=raw["beta_arv"],
                            dbs_amplitude_mA=raw["dbs_amplitude_mA"])
        if a.schedule is not None:  # pulse runs: the caller analyses the LFP (pulses())
            info = {"dbs_mA": 0.0, "seed": a.seed, "wall_s": round(raw["wall_s"], 1), "runtime_ms": a.runtime_ms,
                    "rec_interval_ms": a.rec_interval_ms, "lfp_samples": int(raw["lfp_mV"].size),
                    "gpe_entrained": raw.get("gpe_entrained")}
            (a.out / "run.json").write_text(json.dumps(info))
            print(f"pulse schedule: {len(a.schedule['onsets_ms'])} pulses, {info['lfp_samples']} LFP samples")
            return 0
        spec = psd(raw["lfp_mV"], **a.psd)
        info = {"dbs_mA": a.dbs_mA, "seed": a.seed, "wall_s": round(raw["wall_s"], 1), "runtime_ms": a.runtime_ms,
                "lfp_samples": int(raw["lfp_mV"].size), "dbs_amplitude_seen_mA": sorted(set(raw["dbs_amplitude_mA"].tolist())),
                **spec, **summary(spec["freq_hz"], spec["psd_V2_per_hz"])}
        (a.out / "run.json").write_text(json.dumps(info))
        print(f"DBS {a.dbs_mA} mA: beta peak {info['beta_peak_hz']:.0f} Hz, 22-30 Hz mean {info['mean_22_30']:.3g} V^2/Hz")
    elif a.cmd == "step":
        step(a.out, a.steady_state, tuple(a.fds.split(",")), a.seed, a.runtime_ms, a.drive0, bounded=not a.unbounded,
             resume=a.resume)
    elif a.cmd == "reanalyse":
        result = reanalyse(a.out, a.psd)
        off = result["conditions"]["dbs_off"]
        print(f"reanalysed {a.out}: dropped {off['boundary_repeats_dropped']} repeats per run")
    elif a.cmd == "pulses":
        res = pulses(a.out, json.loads(a.schedule.read_text()), a.seed, a.runtime_ms, a.rec_interval_ms, a.beta_drive,
                     timeout_s=a.timeout_s, ss_seed=a.ss_seed, ss_dir=a.ss_dir, reuse=a.reuse)
        print(json.dumps({k: res[k] for k in ("seed", "fs_hz", "lfp_samples", "wall_s", "gpe_entrained")}))
    elif a.cmd == "pair":
        res = pair(a.out, a.seed, a.runtime_ms, a.dbs_mA, a.beta_drive, parallel=not a.serial, psd_over=a.psd,
                   ss_seed=a.ss_seed, ss_dir=a.ss_dir, timeout_s=a.timeout_s, reuse=a.reuse)
        keys = ("beta_peak_hz", "beta_peak", "argmax_2_150_hz", "median_5_100", "mean_22_30", "max_128_132", "wall_s")
        print(json.dumps({c: {k: v[k] for k in keys} for c, v in res["conditions"].items()}, indent=1))
        print("DBS on / off, 22-30 Hz mean PSD:", round(res["dbs_beta_ratio_22_30"], 4))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
