# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Run Fleming, Dunn & Lowery (2020)'s model, as the authors published it, from our glue.

Runs inside the extra's own environment (``extras/fleming2020/.venv``, Python 3.8; see
install.sh). The model is the authors' scripts in ``.upstream/``, patched only by
``patches/0001-runnable-dbs-off.patch``. Each run gets its own work folder of symlinks to
``.upstream/``, so ``steady_state.bin`` and outputs never collide.

    python runner.py --check
    python runner.py steady-state --out DIR [--seed 0]
    python runner.py run --dbs-mA 0|2.5 --out DIR --steady-state FILE [--seed 0] [--runtime-ms 32000]
    python runner.py pair --out DIR [--seed 0] [--runtime-ms 32000] [--dbs-mA 2.5]

``pair`` = the authors' steady state (6 s), then DBS off and open-loop DBS from it, side by
side, same seed. The network is the published (parkinsonian) one; the authors' code has no
healthy network (README.md § Healthy condition).

Beta drive: ``constant`` (default) holds the cortical bias at its beta level throughout (the
modulation signal is all zeros, i.e. what the authors' steady-state run does); ``bursts:<k>``
uses the authors' beta-burst modulation signal ``burst_times_<k>/burst_level_<k>.txt``.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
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

# Our PSD estimator, one setting for every series (the paper doesn't state one)
PSD = {"dedupe_chunk_boundaries": True, "method": "welch", "window": "hann", "nperseg": 2000, "noverlap": 1000, "detrend": "constant",
       "scaling": "density", "onesided": True, "discard_ms": 2100.0, "fmax_hz": 200.0}


# -- environment checks ------------------------------------------------------------------------
def check() -> list[str]:
    problems = []
    if not fetch.is_fetched():
        return [f"upstream not fetched at {fetch.COMMIT[:12]}: run install.sh"]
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
    """A folder whose entries are symlinks to the upstream checkout (minus .git)."""
    path.mkdir(parents=True, exist_ok=True)
    for src in UPSTREAM.iterdir():
        dst = path / src.name
        if src.name != ".git" and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    return path


def _run_script(script: str, cwd: Path, seed: int, env: dict, log: Path, timeout_s: float | None) -> float:
    t0 = time.time()
    with log.open("w") as fh:
        proc = subprocess.run([sys.executable, str(BOOT), str(int(seed)), script], cwd=cwd,
                              env=dict(os.environ, **env), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
    if proc.returncode != 0:
        tail = log.read_text().splitlines()[-20:]
        raise RuntimeError(f"{script} failed (exit {proc.returncode}) in {cwd}:\n" + "\n".join(tail))
    return time.time() - t0


def _key(**extra) -> dict:
    return {"commit": fetch.COMMIT, "patches": [p.name for p in fetch.patches()], **extra}


# -- runs --------------------------------------------------------------------------------------
def steady_state(out: Path, seed: int = 0, timeout_s: float | None = None) -> Path:
    """The authors' steady-state run (6 s, constant beta-level bias, no DBS) -> out/steady_state.bin."""
    out = workdir(out)
    ss, stamp = out / "steady_state.bin", out / "steady_state.json"
    key = _key(seed=int(seed))
    if ss.exists() and stamp.exists() and json.loads(stamp.read_text()).get("key") == key:
        return ss
    wall = _run_script(SS_SCRIPT, out, seed, {}, out / "steady_state.log", timeout_s)
    if not ss.exists():
        raise RuntimeError(f"{SS_SCRIPT} finished but wrote no steady_state.bin in {out}")
    stamp.write_text(json.dumps({"key": key, "wall_s": round(wall, 1)}))
    return ss


def _write_row(path: Path, values) -> None:
    path.write_text(",".join(f"{v:g}" for v in values) + "\n")


def run(out: Path, steady: Path, dbs_mA: float, seed: int = 0, runtime_ms: float = 32000.0,
        beta_drive: str = "constant", timeout_s: float | None = None) -> dict:
    """One run from the steady state with constant-amplitude DBS (0 = DBS off); raw outputs."""
    out = workdir(out)
    shutil.copyfile(steady, out / "steady_state.bin")
    env = {"FLEMING_CONTROLLER": "constant", "FLEMING_CONSTANT_AMPLITUDE": repr(float(dbs_mA)),
           "FLEMING_RUNTIME_MS": repr(float(runtime_ms)), "FLEMING_OUTPUT_DIR": str(out / "output")}
    if beta_drive == "constant":
        # all-zero modulation: the cortical bias stays at its beta level (the steady-state setting)
        _write_row(out / "burst_times_constant.txt", [BURST_START_MS, BURST_START_MS + 100.0])
        _write_row(out / "burst_level_constant.txt", [0.0, 0.0])
        env["FLEMING_BURST_TIMES"], env["FLEMING_BURST_LEVELS"] = "burst_times_constant.txt", "burst_level_constant.txt"
    elif beta_drive.startswith("bursts:") and beta_drive.split(":")[1] in [str(k) for k in range(1, 11)]:
        k = beta_drive.split(":")[1]
        env["FLEMING_BURST_TIMES"], env["FLEMING_BURST_LEVELS"] = f"burst_times_{k}.txt", f"burst_level_{k}.txt"
    else:
        raise ValueError(f"beta_drive must be 'constant' or 'bursts:1'..'bursts:10', got {beta_drive!r}")
    # the authors' script writes under the controller's label but doesn't create the folders
    res = out / "output" / "Controller_Simulations" / "Amp" / ("Constant_Controller/%f%s" % (float(dbs_mA), "mA"))
    (res / "STN_Pop").mkdir(parents=True, exist_ok=True)
    wall = _run_script(DBS_SCRIPT, out, seed, env, out / "run.log", timeout_s)
    shutil.rmtree(res / "STN_Pop", ignore_errors=True)  # per-call soma voltages; unused, ~1600 files
    return {"wall_s": wall, **read_outputs(res)}


def read_outputs(res: Path) -> dict:
    import numpy as np
    import neo.io

    blk = neo.io.NeoMatlabIO(filename=str(res / "STN_LFP.mat")).read_block()
    lfp = np.asarray(blk.segments[0].analogsignals[0]).ravel()
    arv = np.loadtxt(res / "controller_beta_values.csv", delimiter=",", ndmin=1)
    amp = np.loadtxt(res / "controller_amplitude_values.csv", delimiter=",", ndmin=1)
    return {"lfp_mV": lfp, "beta_arv": arv, "dbs_amplitude_mA": amp}


# -- analysis ----------------------------------------------------------------------------------
CONTROLLER_TS_MS = 20.0  # the DBS script's controller_sampling_time


def drop_boundary_repeats(lfp_mV):
    """Undo a time-base stretch in the DBS script's LFP: (lfp without the repeats, count dropped).

    The script builds STN_LFP chunk by chunk: at each controller call it reads the STN synaptic
    currents recorded since the last call, then clears the recorder. Every chunk after the first
    starts with the previous chunk's last sample again, so the stream holds one repeated sample per
    20 ms call (41 samples per 40). Read at 2 kHz, that stretches time by 41/40 and pulls every
    frequency down 2.5% (130 Hz shows at 127 Hz). We drop exactly those samples, after checking
    each one equals its predecessor.
    """
    import numpy as np

    x = np.asarray(lfp_mV, dtype=float)
    first = int((DBS_ONSET_AFTER_SS_MS) * FS_HZ / 1000.0)        # 4040: steady state -> first call
    step = int(CONTROLLER_TS_MS * FS_HZ / 1000.0) + 1             # 41
    idx = np.arange(first, x.size, step)
    if idx.size and not np.all(x[idx] == x[idx - 1]):
        raise RuntimeError("LFP chunk boundaries don't hold the expected repeated samples")
    return np.delete(x, idx), int(idx.size)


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


def pair(out: Path, seed: int = 0, runtime_ms: float = 32000.0, dbs_mA: float = 2.5, beta_drive: str = "constant",
         parallel: bool = True, timeout_s: float | None = None, psd_over: dict | None = None,
         ss_seed: int | None = None, ss_dir: Path | None = None) -> dict:
    """Steady state, then DBS off and DBS on from it (same seed); spectra + summary -> out/result.json.

    ``ss_seed`` seeds the steady-state run (default: ``seed``); ``ss_dir`` lets several seeds share
    one steady state (it's the slow part: about 20 min of a 6 s run on our workstation).
    """
    out = Path(out)
    ss_seed = seed if ss_seed is None else ss_seed
    ss_dir = Path(ss_dir) if ss_dir else out / "steady_state"
    ss = steady_state(ss_dir, seed=ss_seed, timeout_s=timeout_s)
    conds = {"dbs_off": 0.0, "dbs_on": float(dbs_mA)}
    cmds = {c: [sys.executable, str(Path(__file__)), "run", "--dbs-mA", repr(a), "--out", str(out / c),
                "--steady-state", str(ss), "--seed", str(seed), "--runtime-ms", repr(float(runtime_ms)),
                "--beta-drive", beta_drive, "--psd", json.dumps(psd_over or {})] for c, a in conds.items()}
    if parallel:
        procs = {c: subprocess.Popen(cmd) for c, cmd in cmds.items()}
        codes = {c: p.wait(timeout=timeout_s) for c, p in procs.items()}
    else:
        codes = {c: subprocess.run(cmd, timeout=timeout_s).returncode for c, cmd in cmds.items()}
    if any(codes.values()):
        raise RuntimeError(f"runs failed: {codes}")
    result = {"seed": int(seed), "ss_seed": int(ss_seed), "runtime_ms": float(runtime_ms), "beta_drive": beta_drive,
              "dbs_on": {"amplitude_mA": float(dbs_mA), "frequency_Hz": DBS_FREQUENCY_HZ,
                         "pulse_width_us": DBS_PULSE_WIDTH_US},
              "psd": {**PSD, **(psd_over or {})}, "commit": fetch.COMMIT,
              "patches": [p.name for p in fetch.patches()],
              "steady_state_wall_s": json.loads((ss_dir / "steady_state.json").read_text())["wall_s"],
              "conditions": {c: json.loads((out / c / "run.json").read_text()) for c in conds}}
    off, on = result["conditions"]["dbs_off"], result["conditions"]["dbs_on"]
    result["dbs_beta_ratio_22_30"] = on["mean_22_30"] / off["mean_22_30"]
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("steady-state")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--dbs-mA", type=float, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--steady-state", type=Path, required=True)
    p = sub.add_parser("pair")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dbs-mA", type=float, default=2.5)
    p.add_argument("--serial", action="store_true")
    p.add_argument("--ss-seed", type=int, default=None, help="seed of the steady-state run (default: --seed)")
    p.add_argument("--ss-dir", type=Path, default=None, help="shared steady-state folder")
    for x in (r, p):
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--runtime-ms", type=float, default=32000.0)
        x.add_argument("--beta-drive", default="constant")
        x.add_argument("--psd", type=json.loads, default={}, help="JSON overrides for PSD settings")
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
        print(steady_state(a.out, a.seed))
    elif a.cmd == "run":
        import numpy as np
        raw = run(a.out, a.steady_state, a.dbs_mA, a.seed, a.runtime_ms, a.beta_drive)
        np.savez_compressed(a.out / "raw.npz", lfp_mV=raw["lfp_mV"], beta_arv=raw["beta_arv"],
                            dbs_amplitude_mA=raw["dbs_amplitude_mA"])
        spec = psd(raw["lfp_mV"], **a.psd)
        info = {"dbs_mA": a.dbs_mA, "seed": a.seed, "wall_s": round(raw["wall_s"], 1), "runtime_ms": a.runtime_ms,
                "lfp_samples": int(raw["lfp_mV"].size), "dbs_amplitude_seen_mA": sorted(set(raw["dbs_amplitude_mA"].tolist())),
                **spec, **summary(spec["freq_hz"], spec["psd_V2_per_hz"])}
        (a.out / "run.json").write_text(json.dumps(info))
        print(f"DBS {a.dbs_mA} mA: beta peak {info['beta_peak_hz']:.0f} Hz, 22-30 Hz mean {info['mean_22_30']:.3g} V^2/Hz")
    elif a.cmd == "reanalyse":
        import numpy as np
        result = json.loads((a.out / "result.json").read_text())
        for c in ("dbs_off", "dbs_on"):
            info = json.loads((a.out / c / "run.json").read_text())
            spec = psd(np.load(a.out / c / "raw.npz")["lfp_mV"], **a.psd)
            info.update(spec, **summary(spec["freq_hz"], spec["psd_V2_per_hz"]))
            (a.out / c / "run.json").write_text(json.dumps(info))
            result["conditions"][c] = info
        result["psd"] = {**PSD, **a.psd}
        off, on = result["conditions"]["dbs_off"], result["conditions"]["dbs_on"]
        result["dbs_beta_ratio_22_30"] = on["mean_22_30"] / off["mean_22_30"]
        (a.out / "result.json").write_text(json.dumps(result, indent=1))
        print(f"reanalysed {a.out}: dropped {off['boundary_repeats_dropped']} repeats per run")
    elif a.cmd == "pair":
        res = pair(a.out, a.seed, a.runtime_ms, a.dbs_mA, a.beta_drive, parallel=not a.serial, psd_over=a.psd,
                   ss_seed=a.ss_seed, ss_dir=a.ss_dir)
        keys = ("beta_peak_hz", "beta_peak", "argmax_2_150_hz", "median_5_100", "mean_22_30", "max_128_132", "wall_s")
        print(json.dumps({c: {k: v[k] for k in keys} for c, v in res["conditions"].items()}, indent=1))
        print("DBS on / off, 22-30 Hz mean PSD:", round(res["dbs_beta_ratio_22_30"], 4))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
