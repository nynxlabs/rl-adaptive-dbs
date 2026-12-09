"""PESD, the Parkinson's Electrophysiological Signal Dataset (Brain-Inspired AI Lab, Michigan
Tech; CC0 1.0): model STN LFP and beta ARV, healthy and parkinsonian, from the Fleming, Dunn &
Lowery 2020 circuit. Linked, never vendored: clone it yourself (about 770 MB),

    git clone https://github.com/Brain-Inspired-AI-Lab/Parkinson-Electrophysiological-Signal-Dataset-PESD.git

and point `root` at the clone (default `~/.cache/rl-adaptive-dbs/pesd/repo`, or `$PESD_ROOT`).

Layout (as found at commit f976b8b, 2025-05-29): `Parkinson_Data/seed_<n>/` and
`Healthy_Data/seed_<n>/`, each with `STN_LFP.mat` (a neo Block saved by PyNN: one analog signal,
mV, 2 kHz, t_start 0) and `controller_beta_values.csv` (one beta ARV per controller call, one per
line). A few folders hold a second pair with the seed in the file name
(`STN_LFP_<n>.mat`, `controller_beta_values_<n>.csv`), and 8 parkinsonian folders hold only that
pair; `load_sample` reads the unsuffixed pair when there is one, else the suffixed one.

The LFP stream holds one extra sample per 20 ms chunk (41 per call; found by aligning the
dataset's own ARV with its LFP); the k-th of n ARV values is read from the stream up to sample
`len(lfp) - 41 (n - 1 - k)` (the last call at the end of the stream). `check` measures how well
our readout (`adapters.beta_arv`) reproduces the dataset's ARV from its LFP.

Reading `.mat` needs scipy (the optional `signal` extra). licenses.yaml: `data.pesd`.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adapters.beta_arv import BetaArv, peak_frequency

DEFAULT_ROOT = Path(os.environ.get("PESD_ROOT", Path.home() / ".cache" / "rl-adaptive-dbs" / "pesd" / "repo"))
GROUPS = {"parkinsonian": "Parkinson_Data", "healthy": "Healthy_Data"}
FS_HZ = 2000.0
SAMPLES_PER_CALL = 41      # 40 samples per 20 ms plus the chunk's repeated sample


@dataclass(frozen=True)
class Sample:
    group: str
    seed: int
    lfp_mV: np.ndarray
    arv_mV: np.ndarray

    def call_ends(self) -> np.ndarray:
        n = self.arv_mV.size
        return self.lfp_mV.size - SAMPLES_PER_CALL * (n - 1 - np.arange(n))


def sample_dirs(group: str, root: str | Path = DEFAULT_ROOT) -> list[Path]:
    base = Path(root) / GROUPS[group]
    if not base.is_dir():
        raise FileNotFoundError(f"no PESD clone at {root} (see adapters/datasets/pesd.py)")
    return sorted((p for p in base.iterdir() if p.is_dir() and p.name.startswith("seed_")),
                  key=lambda p: int(p.name.split("_", 1)[1]))


def load_lfp(path: str | Path) -> np.ndarray:
    import scipy.io as sio

    m = sio.loadmat(str(path))
    sig = m["block"]["segments"][0, 0][0, 0]["analogsignals"][0, 0][0, 0]
    units = str(np.asarray(sig["signal_units"][0, 0]).ravel()[0])
    rate = float(np.asarray(sig["sampling_rate"][0, 0]).ravel()[0])
    if units != "mV" or rate != 2.0:
        raise ValueError(f"{path}: expected mV at 2 /ms, got {units} at {rate}")
    return np.asarray(sig["signal"][0, 0], dtype=float).ravel()


def sample_files(d: str | Path) -> tuple[Path, Path]:
    """(LFP .mat, ARV .csv) of a sample folder: the unsuffixed pair, else the seed-suffixed one."""
    d = Path(d)
    seed = d.name.split("_", 1)[1]
    for suffix in ("", f"_{seed}"):
        lfp, arv = d / f"STN_LFP{suffix}.mat", d / f"controller_beta_values{suffix}.csv"
        if lfp.is_file() and arv.is_file():
            return lfp, arv
    raise FileNotFoundError(f"{d}: no STN_LFP / controller_beta_values pair")


def load_sample(d: str | Path, group: str) -> Sample:
    lfp, arv = sample_files(d)
    return Sample(group=group, seed=int(Path(d).name.split("_", 1)[1]), lfp_mV=load_lfp(lfp),
                  arv_mV=np.loadtxt(arv, dtype=float).ravel())


def check_sample(s: Sample, readout: BetaArv | None = None, every: int = 10) -> dict:
    """Our readout vs the dataset's ARV on every `every`-th call (calls whose window fits)."""
    f = readout or BetaArv(FS_HZ, 25.0)
    ends = s.call_ends()
    idx = np.arange(0, ends.size, every)
    idx = idx[ends[idx] >= f.n_window]
    if idx.size == 0:
        raise ValueError(f"{s.group} seed {s.seed}: no call has a full {f.window_s:g} s window")
    ours = f.series(s.lfp_mV, ends[idx])
    ref = s.arv_mV[idx]
    keep = ref != 0  # a zero reference ARV (silent LFP) has no relative error
    rel = np.abs(ours[keep] - ref[keep]) / np.abs(ref[keep])
    if rel.size == 0:
        raise ValueError(f"{s.group} seed {s.seed}: the dataset's ARV is zero on every checked call")
    first = int(np.argmax(s.lfp_mV != 0))
    return {"group": s.group, "seed": s.seed, "n_calls": int(s.arv_mV.size), "n_lfp": int(s.lfp_mV.size),
            "run_s": s.arv_mV.size * 0.02, "pre_s": (int(ends[0]) - SAMPLES_PER_CALL) / FS_HZ,
            "median_rel_err": float(np.median(rel)), "max_rel_err": float(rel.max()),
            "arv_mean_uV": float(s.arv_mV.mean() * 1e3), "arv_p10_uV": float(np.percentile(s.arv_mV, 10) * 1e3),
            "arv_p20_uV": float(np.percentile(s.arv_mV, 20) * 1e3),
            "peak_hz": peak_frequency(s.lfp_mV[first:], FS_HZ, band=(5.0, 45.0)),
            "stim_130_ratio": _band_ratio(s.lfp_mV[first:], 125.0, 135.0)}


def _band_ratio(x: np.ndarray, lo: float, hi: float) -> float:
    """PSD in [lo, hi] over the 100-200 Hz median: a 130 Hz stimulation line stands out."""
    import scipy.signal as ss

    f, p = ss.welch(x, fs=FS_HZ, nperseg=int(FS_HZ), noverlap=int(FS_HZ) // 2)
    ref = np.median(p[(f >= 100) & (f <= 200)])
    return float(p[(f >= lo) & (f <= hi)].max() / ref) if ref > 0 else math.nan


def check(config: dict, seed: int) -> dict:
    """pawtrace entry (panel biswas2024/pesd-beta-arv): readout agreement and dataset facts.

    config: root (default DEFAULT_ROOT), every (10), limit (0 = all samples), readout (BetaArv
    keyword overrides). `seed` is unused (the dataset is fixed)."""
    root = config.get("root") or DEFAULT_ROOT
    every, limit = int(config.get("every", 10)), int(config.get("limit", 0))
    readout = BetaArv(FS_HZ, float(config.get("center_hz", 25.0)), **(config.get("readout") or {}))
    rows, pd_arv = [], []
    for group in GROUPS:
        dirs = sample_dirs(group, root)
        for d in dirs[:limit] if limit else dirs:
            sample = load_sample(d, group)
            rows.append(check_sample(sample, readout, every))
            if group == "parkinsonian":
                pd_arv.append(sample.arv_mV)
    pooled = np.concatenate(pd_arv) if pd_arv else np.array([])

    def stat(group: str, key: str, fn) -> float:
        v = np.array([r[key] for r in rows if r["group"] == group], dtype=float)
        return float(fn(v)) if v.size else math.nan

    groups = list(GROUPS)
    t = lambda key, fn: {"kind": "table", "x": groups, "y": [stat(g, key, fn) for g in groups]}  # noqa: E731
    return {
        "n_samples": t("seed", np.size),
        "median_rel_err": t("median_rel_err", np.median),
        "worst_median_rel_err": t("median_rel_err", np.max),
        "worst_max_rel_err": t("max_rel_err", np.max),
        "run_s_min": t("run_s", np.min), "run_s_max": t("run_s", np.max),
        "pre_s_min": t("pre_s", np.min), "pre_s_max": t("pre_s", np.max),
        "arv_mean_uV": t("arv_mean_uV", np.mean),
        "peak_hz_median": t("peak_hz", np.median),
        "arv_p10_uV_median": t("arv_p10_uV", np.median),
        "arv_p20_uV_median": t("arv_p20_uV", np.median),
        "stim_130_ratio_max": t("stim_130_ratio", np.max),
        "pd_pooled_percentiles_uV": {"kind": "table", "x": ["p10", "p20", "p50"],
                                     "y": [float(np.percentile(pooled, q) * 1e3) if pooled.size else math.nan
                                           for q in (10, 20, 50)]},
    }
