"""DBS-evoked local potentials (DLEP): the evoked-response measures of Opri et al. (2025).

Written from the paper's text only (Opri et al. 2025, J Neural Eng, doi:10.1088/1741-2552/adf99f,
CC BY 4.0; our spec is ``.pawtrace/papers/opri2025/``, item ids in the comments). No author code
exists or was used. Plain numpy, so a controller can use DLEP as a feedback signal on any plant
that records an LFP.

The pipeline, per the paper's Methods § "DLEP signal analysis and artifact removal":

1. Average the recording over stimulation events (``evoked``): each single pulse for low-frequency
   (LF) stimulation, each burst end for high-frequency (HF) bursts (``dlep.average``).
2. Remove the stimulation artifact (``dlep.artifact_model``). Not done here: a simulated LFP built
   from synaptic currents carries no artifact; a recording needs it first.
3. Remove slow baseline drift with a wide Savitzky-Golay filter, 6.7 ms (``dlep.sg_drift``):
   ``detrend`` subtracts the filtered signal.
4. Amplitude: RMS in 4-20 ms after the pulse or burst end (``dlep.amplitude_window``).
5. Oscillatory frequency: the inverse of the interval between the first two DLEP peaks
   (``dlep.frequency``).

Where the paper leaves a choice open (the filter's polynomial order, what counts as a peak,
whether "RMS of the envelope" means the signal or its envelope), the default here is a
convention recorded in the ledger, and every function takes it as an argument.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DlepSettings:
    window_ms: tuple[float, float] = (4.0, 20.0)   # dlep.amplitude_window
    sg_window_ms: float = 6.7                      # dlep.sg_drift
    sg_order: int = 2                              # not stated: ledger gap.sg_order
    min_prominence: float = 0.2                    # not stated: ledger gap.peak_definition (fraction of the window's peak-to-peak)
    min_distance_ms: float = 0.5                   # not stated: ledger gap.peak_definition (far above the 250-530 Hz DLEP band, so it can't shape it)
    epoch_ms: tuple[float, float] = (-5.0, 95.0)   # ours: around each event, inside a 100 ms LF period


def evoked(lfp, fs_hz: float, events_ms, epoch_ms: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``lfp`` over epochs ``[event + epoch_ms[0], event + epoch_ms[1])``; (t_ms, mean).

    ``events_ms`` are times from the start of ``lfp`` (sample 0 at 0 ms). Events whose epoch runs
    off either end are refused, not dropped, so the event count is always the one asked for.
    """
    x = np.asarray(lfp, dtype=float)
    i0 = int(round(epoch_ms[0] * fs_hz / 1000.0))
    i1 = int(round(epoch_ms[1] * fs_hz / 1000.0))
    starts = np.rint(np.asarray(events_ms, dtype=float) * fs_hz / 1000.0).astype(int) + i0
    if starts.size == 0:
        raise ValueError("no events")
    if starts.min() < 0 or starts.max() + (i1 - i0) > x.size:
        raise ValueError("an epoch runs past the recording")
    epochs = np.stack([x[s:s + i1 - i0] for s in starts])
    t = (np.arange(i0, i1) * 1000.0 / fs_hz)
    return t, epochs.mean(axis=0)


def savgol_coeffs(n: int, order: int) -> np.ndarray:
    """Smoothing coefficients of an ``n``-point (odd) Savitzky-Golay filter of polynomial ``order``."""
    if n % 2 != 1 or n <= order:
        raise ValueError(f"window must be odd and longer than the order, got n={n}, order={order}")
    k = np.arange(n) - n // 2
    vander = np.vander(k, order + 1, increasing=True)
    return np.linalg.pinv(vander)[0]


def detrend(x, fs_hz: float, window_ms: float = 6.7, order: int = 2) -> np.ndarray:
    """``x`` minus its Savitzky-Golay smoothing (window rounded to the nearest odd sample count;
    ends mirrored), i.e. the slow drift removed."""
    x = np.asarray(x, dtype=float)
    n = int(round(window_ms * fs_hz / 1000.0))
    n += 1 - n % 2
    if n > x.size:
        raise ValueError("signal shorter than the filter window")
    h = n // 2
    padded = np.concatenate([x[h:0:-1], x, x[-2:-h - 2:-1]])
    smooth = np.convolve(padded, savgol_coeffs(n, order)[::-1], mode="valid")
    return x - smooth


def rms(t_ms, x, window_ms: tuple[float, float]) -> float:
    t, x = np.asarray(t_ms), np.asarray(x, dtype=float)
    m = (t >= window_ms[0]) & (t <= window_ms[1])
    if not m.any():
        raise ValueError("empty window")
    return float(np.sqrt(np.mean(x[m] ** 2)))


def peaks(t_ms, x, window_ms: tuple[float, float], min_prominence: float = 0.2,
          min_distance_ms: float = 0.5) -> np.ndarray:
    """Times (ms) of the positive peaks of ``x`` inside ``window_ms``, refined by a parabola
    through each peak and its neighbours.

    A peak is a local maximum whose prominence (height above the higher of the lowest points
    between it and the nearest higher sample on each side, within the window) is at least
    ``min_prominence`` times the window's peak-to-peak range. Of two peaks closer than
    ``min_distance_ms``, only the higher is kept.
    """
    t, x = np.asarray(t_ms, dtype=float), np.asarray(x, dtype=float)
    idx = np.flatnonzero((t >= window_ms[0]) & (t <= window_ms[1]))
    if idx.size < 3:
        return np.array([])
    w = x[idx]
    span = float(w.max() - w.min())
    if span == 0.0:
        return np.array([])
    out = []
    for j in range(1, w.size - 1):
        if not (w[j] > w[j - 1] and w[j] >= w[j + 1]):
            continue
        left = w[:j][::-1]
        stop = np.flatnonzero(left > w[j])
        lmin = left[: stop[0]].min() if stop.size else left.min()
        right = w[j + 1:]
        stop = np.flatnonzero(right > w[j])
        rmin = right[: stop[0]].min() if stop.size else right.min()
        if w[j] - max(lmin, rmin) < min_prominence * span:
            continue
        a, b, c = w[j - 1], w[j], w[j + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        dt = t[idx[1]] - t[idx[0]]
        tp = t[idx[j]] + shift * dt
        if out and tp - out[-1][0] < min_distance_ms:
            if b > out[-1][1]:
                out[-1] = (tp, b)
            continue
        out.append((tp, b))
    return np.asarray([p for p, _ in out])


def frequency(t_ms, x, window_ms: tuple[float, float], min_prominence: float = 0.2,
              min_distance_ms: float = 0.5) -> float:
    """DLEP oscillatory frequency (Hz): 1 / interval between the first two peaks in the window;
    NaN with fewer than two peaks."""
    p = peaks(t_ms, x, window_ms, min_prominence, min_distance_ms)
    if p.size < 2:
        return float("nan")
    return float(1000.0 / (p[1] - p[0]))


def measure(lfp, fs_hz: float, events_ms, settings: DlepSettings = DlepSettings()) -> dict:
    """Evoked average, drift removed, and the DLEP amplitude (RMS) and frequency for one set of events."""
    t, avg = evoked(lfp, fs_hz, events_ms, settings.epoch_ms)
    y = detrend(avg, fs_hz, settings.sg_window_ms, settings.sg_order)
    return {
        "t_ms": t, "evoked": avg, "dlep": y, "n_events": int(np.size(events_ms)),
        "rms": rms(t, y, settings.window_ms),
        "frequency_hz": frequency(t, y, settings.window_ms, settings.min_prominence, settings.min_distance_ms),
        "n_peaks": int(peaks(t, y, settings.window_ms, settings.min_prominence, settings.min_distance_ms).size),
    }
