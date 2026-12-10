"""Beta peak-to-peak readout: FIR band-pass, gain compensation, sliding peak-to-peak (streaming).

The biomarker of Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 (CC BY 4.0, §4): from
the STN rate, (1) an FIR band-pass filter keeps the beta band (13-30 Hz), (2) gain compensation
corrects the filter's non-unit gain, (3) the peak-to-peak amplitude is the difference between the
maximum and minimum of the result over a sliding 1/13 s window (the longest beta period).

The paper names neither the FIR design nor the compensation value; those are keywords here, each
a ledger entry in .pawtrace/papers/join2026/ledger.yaml:
- `taps`, `window`: a windowed-sinc band-pass (the textbook FIR design; MATLAB's fir1 method),
  ledger gap.fir;
- `gain_comp`: what the compensation divides by, ledger gap.gain_comp: "band_peak" (the largest
  |H(f)| inside the band, so the passband peaks at 1), "center" (|H| at the band's centre),
  or "none";
- `window_samples`: the 1/13 s window rounded to whole samples, ledger gap.p2p_window.

The filter is causal (a controller can only use the past), and the stream starts from zeros, the
same as the plant's zero history (ledger gap.history).

numpy only. licenses.yaml: `core` (code) and `controller.join2026` (the method).
"""
from __future__ import annotations

import numpy as np


def bandpass_fir(lo_hz: float, hi_hz: float, fs_hz: float, taps: int, window: str = "hamming") -> np.ndarray:
    """Windowed-sinc band-pass FIR (odd `taps`, linear phase), unscaled: the ideal band-pass
    impulse response times the window, so its passband gain is near but not exactly 1."""
    if taps % 2 == 0 or taps < 3:
        raise ValueError("taps must be odd and >= 3 (a type I linear-phase filter)")
    n = np.arange(taps) - (taps - 1) / 2
    f1, f2 = lo_hz / fs_hz, hi_hz / fs_hz
    ideal = 2 * f2 * np.sinc(2 * f2 * n) - 2 * f1 * np.sinc(2 * f1 * n)
    if window == "hamming":
        w = np.hamming(taps)
    elif window == "hann":
        w = np.hanning(taps)
    elif window == "rect":
        w = np.ones(taps)
    else:
        raise ValueError(f"unknown window {window!r}")
    return ideal * w


def gain(h: np.ndarray, f_hz, fs_hz: float) -> np.ndarray:
    """|H(f)| of FIR taps h at frequencies f_hz."""
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    k = np.arange(len(h))
    return np.abs(np.exp(-2j * np.pi * np.outer(f / fs_hz, k)) @ h)


def compensation(h: np.ndarray, lo_hz: float, hi_hz: float, fs_hz: float, mode: str) -> float:
    """The factor multiplying the filtered signal (ledger gap.gain_comp)."""
    if mode == "none":
        return 1.0
    if mode == "center":
        return float(1.0 / gain(h, 0.5 * (lo_hz + hi_hz), fs_hz)[0])
    if mode == "band_peak":
        return float(1.0 / gain(h, np.linspace(lo_hz, hi_hz, 341), fs_hz).max())
    raise ValueError(f"gain_comp must be band_peak, center or none, not {mode!r}")


class BetaP2P:
    """Streaming readout over `lanes` signals sampled every `dt_ms`.

    `push(x)` takes one sample per lane and returns (filtered, ycc): the gain-compensated
    band-passed sample and the peak-to-peak of that signal over the last `window_samples`.
    """

    def __init__(self, dt_ms: float, lanes: int = 1, band_hz: tuple[float, float] = (13.0, 30.0),
                 taps: int = 2001, window: str = "hamming", gain_comp: str = "band_peak",
                 window_s: float = 1.0 / 13.0):
        self.fs = 1000.0 / dt_ms
        self.lanes = lanes
        self.band = band_hz
        self.h = bandpass_fir(band_hz[0], band_hz[1], self.fs, taps, window)
        self.comp = compensation(self.h, band_hz[0], band_hz[1], self.fs, gain_comp)
        self.window_samples = max(1, int(round(window_s * self.fs)))
        self._hr = self.h[::-1].copy()          # newest sample last
        self._x = np.zeros((2 * taps, lanes))    # doubled ring: a contiguous slice every step
        self._xi = 0
        W = self.window_samples
        self._y = np.zeros((2 * W, lanes))
        self._yi = 0
        self.n = 0

    def push(self, x) -> tuple[np.ndarray, np.ndarray]:
        x = np.broadcast_to(np.asarray(x, dtype=float), (self.lanes,))
        N = len(self.h)
        i = self._xi
        self._x[i] = x
        self._x[i + N] = x
        self._xi = (i + 1) % N
        # the last N samples, oldest first, are rows i+1 .. i+N of the doubled ring
        yf = self.comp * (self._hr @ self._x[i + 1:i + 1 + N])
        W = self.window_samples
        j = self._yi
        self._y[j] = yf
        self._y[j + W] = yf
        self._yi = (j + 1) % W
        self.n += 1
        win = self._y[j + 1:j + 1 + W]
        return yf, win.max(0) - win.min(0)
