"""Beta ARV readout: the average rectified value of the beta-band LFP, from an LFP stream.

The biomarker of Fleming, Dunn & Lowery 2020 (CC BY), which Biswas & An 2024 reuse word for
word: "full-wave rectifying the filtered LFP signal using a fourth-order Chebyshev band-pass
filter with an 8 Hz bandwidth, centered about the peak in the LFP power spectrum", and (Fleming
2020) "the last 100 ms epoch of the rectified signal was discarded to remove filtering artifact
before taking the mean value of the last 100 ms epoch of the resulting signal".

What the papers leave open is a keyword here, each named in our pawtrace ledgers (fleming2020
beta.arv_details; biswas2024 gap.arv_*): the Chebyshev type and ripple (type I, `ripple_db`),
causal or zero-phase filtering (`zero_phase`), how much LFP history each call filters
(`window_s`), the filter form (`form`: transfer function "ba" or second-order sections "sos";
the same filter, different numerics), and how the PSD peak is found (`peak_frequency`).

- `peak_frequency(lfp, fs)`: the Welch PSD peak inside a search band.
- `BetaArv(fs, center_hz, ...)`: the filter; `.at(lfp, end)` reads the biomarker from the LFP
  up to sample `end` (exclusive), `.series(lfp, ends)` for many calls.
- `call_ends(...)`: sample indices of controller calls on a regular grid.

With the defaults this reproduces the PESD dataset's own ARV values from its LFP (median relative
error about 1e-4; `adapters/datasets/pesd.py`). Note that the averaged epoch ends 100 ms before the
window's end, where the zero-phase filter's edge transient still lowers the output: on a steady
25 Hz sine the readout is about 0.74 x 2A/pi, not 2A/pi. That is the biomarker as specified, not
an error to correct; compare readouts with each other, not with a sine's ARV.

numpy + scipy (the optional `signal` extra). Written from the two papers' text; the settings they
leave open (ripple, window) were fixed by matching PESD's ARV (ledger gap.arv).
licenses.yaml: `core`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# The papers (fleming2020 beta.arv; biswas2024 bio.arv)
ORDER = 4
BANDWIDTH_HZ = 8.0
EPOCH_S = 0.1
DISCARD_S = 0.1
# Ours, open in the papers (ledger)
RIPPLE_DB = 0.5
WINDOW_S = 2.0
SEARCH_BAND_HZ = (13.0, 30.0)   # biswas2024: the beta band, 13-30 Hz


def _signal():
    try:
        import scipy.signal as ss
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("the beta ARV readout needs scipy: install rl-adaptive-dbs[signal]") from e
    return ss


def peak_frequency(lfp: np.ndarray, fs: float, *, band: tuple[float, float] = SEARCH_BAND_HZ,
                   segment_s: float = 1.0) -> float:
    """Frequency (Hz) of the largest Welch PSD bin inside `band` (Hann segments of `segment_s`,
    50% overlap, mean detrend). Ties go to the lower frequency."""
    ss = _signal()
    x = np.asarray(lfp, dtype=float).ravel()
    nper = int(round(segment_s * fs))
    if x.size < nper:
        raise ValueError(f"need at least {segment_s} s of LFP ({nper} samples), got {x.size}")
    f, p = ss.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
    sel = (f >= band[0]) & (f <= band[1])
    if not sel.any():
        raise ValueError(f"no PSD bin in {band} Hz at {fs} Hz / {nper} samples")
    return float(f[sel][int(np.argmax(p[sel]))])


@dataclass
class BetaArv:
    """The beta ARV filter for one sampling rate and centre frequency.

    `at(lfp, end)`: filter the last `window_s` of `lfp[:end]` (zero-phase `filtfilt`, or causal
    `lfilter`), rectify it, drop the last `discard_s` and average the `epoch_s` before that.
    """

    fs: float
    center_hz: float
    bandwidth_hz: float = BANDWIDTH_HZ
    order: int = ORDER
    ripple_db: float = RIPPLE_DB
    window_s: float = WINDOW_S
    epoch_s: float = EPOCH_S
    discard_s: float = DISCARD_S
    zero_phase: bool = True
    form: Literal["ba", "sos"] = "ba"
    _filt: tuple = field(init=False, repr=False)

    def __post_init__(self):
        ss = _signal()
        lo, hi = self.center_hz - self.bandwidth_hz / 2, self.center_hz + self.bandwidth_hz / 2
        if not 0 < lo < hi < self.fs / 2:
            raise ValueError(f"band {lo}-{hi} Hz doesn't fit below Nyquist ({self.fs / 2} Hz)")
        if self.form not in ("ba", "sos"):
            raise ValueError("form is 'ba' or 'sos'")
        # A band-pass designed from an N-th order prototype has order 2N. "Fourth order" is
        # read as the prototype's order, N = 4 (ledger gap.arv_order); order=2 gives the other
        # reading, a 4th-order band-pass.
        self._filt = ss.cheby1(self.order, self.ripple_db, [lo, hi], btype="bandpass", fs=self.fs,
                               output=self.form)
        for name in ("window_s", "epoch_s", "discard_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.epoch_s <= 0 or self.epoch_s + self.discard_s > self.window_s:
            raise ValueError("need 0 < epoch_s and epoch_s + discard_s <= window_s")

    @property
    def n_window(self) -> int:
        return int(round(self.window_s * self.fs))

    def _apply(self, x: np.ndarray) -> np.ndarray:
        ss = _signal()
        if self.form == "sos":
            return ss.sosfiltfilt(self._filt, x) if self.zero_phase else ss.sosfilt(self._filt, x)
        b, a = self._filt
        return ss.filtfilt(b, a, x) if self.zero_phase else ss.lfilter(b, a, x)

    def at(self, lfp: np.ndarray, end: int | None = None) -> float:
        """The biomarker from `lfp[:end]` (all of it when `end` is None)."""
        x = np.asarray(lfp, dtype=float).ravel()
        end = x.size if end is None else int(end)
        n = self.n_window
        if end < n or end > x.size:
            raise ValueError(f"need {n} samples before sample {end} (have {x.size})")
        r = np.abs(self._apply(x[end - n:end]))
        d, e = int(round(self.discard_s * self.fs)), int(round(self.epoch_s * self.fs))
        stop = n - d
        return float(r[stop - e:stop].mean())

    def series(self, lfp: np.ndarray, ends) -> np.ndarray:
        x = np.asarray(lfp, dtype=float).ravel()
        return np.array([self.at(x, int(k)) for k in ends], dtype=float)


def call_ends(n_samples: int, fs: float, period_s: float, *, first_s: float) -> np.ndarray:
    """Sample indices (exclusive ends) of calls at first_s, first_s + period_s, ... that fit."""
    t = np.arange(first_s, n_samples / fs + 1e-12, period_s)
    k = np.round(t * fs).astype(int)
    return k[(k >= 1) & (k <= n_samples)]
