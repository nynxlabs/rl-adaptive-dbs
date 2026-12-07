"""Inner loop of the Bayesian adaptive dual controller (Grado, Johnson & Netoff 2018): a
phase/power-triggered stimulator driven by the alpha-SWIFT, batched over lanes.

Paper facts cite grado2018 spec items; our choices cite the ledger (grado2018 ledger).
"""
from __future__ import annotations

import numpy as np


def wrap(x):
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


class AlphaSwift:
    """alpha-SWIFT (inner.swift): X_n = e^{-1/tau} e^{j omega} X_{n-1} + x[n] for a slow and a
    fast time constant, X_alpha = X_slow - X_fast. tau_slow = 0.240 s, tau_fast = tau_slow / 5
    (inner.swift_params).

    Our choices (ledger gap.swift_norm): the input has its running mean removed first (causal
    exponential mean, time constant `dc_tau_s`), and X_alpha is divided by its steady-state gain
    so a sinusoid of amplitude A at the centre frequency reads |X| = A; power = |X|^2.
    Phase: arg X, 0 at the oscillation's peak, +-pi at its trough (inner.phase_convention).
    """

    def __init__(self, n: int, freq_hz: float, fs: float, tau_slow_s: float = 0.240,
                 tau_fast_ratio: float = 0.2, dc_tau_s: float = 1.0):
        self.n = int(n)
        w = 2 * np.pi * freq_hz / fs
        self.a_s = np.exp(-1.0 / (tau_slow_s * fs))
        self.a_f = np.exp(-1.0 / (tau_slow_s * tau_fast_ratio * fs))
        self.r_s = self.a_s * np.exp(1j * w)
        self.r_f = self.a_f * np.exp(1j * w)
        self.gain = 0.5 * (1.0 / (1.0 - self.a_s) - 1.0 / (1.0 - self.a_f))
        self.k_dc = 1.0 / (dc_tau_s * fs)
        self.reset()

    def reset(self, baseline: np.ndarray | float | None = None) -> None:
        self.xs = np.zeros(self.n, complex)
        self.xf = np.zeros(self.n, complex)
        self.mean = None if baseline is None else np.broadcast_to(np.asarray(baseline, float), (self.n,)).copy()

    def update(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, float)
        if self.mean is None:
            self.mean = x.copy()
        self.mean += self.k_dc * (x - self.mean)
        xd = x - self.mean
        self.xs = self.r_s * self.xs + xd
        self.xf = self.r_f * self.xf + xd
        X = (self.xs - self.xf) / self.gain
        return X.real ** 2 + X.imag ** 2, np.angle(X)


def power_db(p):
    """Power in dB re 1 mV^2 (our reference; inner.power_def is missing in the paper)."""
    return 10.0 * np.log10(np.maximum(p, 1e-30))


class PhasePowerStimulator:
    """Delivers one pulse each time the estimated phase crosses the trigger phase upward, but only
    if the estimated power is above the threshold (inner.policy). A pulse is Delta V =
    amplitude * mv_per_ma added to the STN potential (plant.stimulus; the mA -> mV scale stands for
    pulse width / C_m, which the paper doesn't give: ledger gap.mv_per_ma)."""

    def __init__(self, n: int, freq_hz: float, fs: float, mv_per_ma: float, **swift_kw):
        self.n, self.mv_per_ma = int(n), float(mv_per_ma)
        self.swift = AlphaSwift(n, freq_hz, fs, **swift_kw)
        self.prev_phase = None
        self.pulses = np.zeros(self.n, dtype=np.int64)

    def reset_counts(self) -> None:
        self.pulses[:] = 0

    def step(self, lfp, phase_trigger, threshold_db, amplitude_ma):
        p, ph = self.swift.update(lfp)
        pdb = power_db(p)
        fire = np.zeros(self.n, bool)
        if self.prev_phase is not None:
            d0 = wrap(self.prev_phase - phase_trigger)
            d1 = wrap(ph - phase_trigger)
            fire = (d0 < 0) & (d1 >= 0) & ((d1 - d0) < np.pi) & (pdb > threshold_db)
        self.prev_phase = ph
        self.pulses += fire
        dv = np.where(fire, np.asarray(amplitude_ma, float) * self.mv_per_ma, 0.0)
        return dv, p


class ContinuousStimulator:
    """cDBS: isochronal pulses at `freq_hz` (grado2018 claim.beta_peak: 130 Hz), each Delta V =
    amplitude * mv_per_ma. On a 1 ms grid a 130 Hz train puts a pulse in the step where the
    pulse count increments."""

    def __init__(self, n: int, freq_hz: float, fs: float, mv_per_ma: float):
        self.n, self.f, self.fs, self.mv_per_ma, self.k = n, freq_hz, fs, mv_per_ma, 0

    def step(self, amplitude_ma):
        fire = int((self.k + 1) * self.f / self.fs) > int(self.k * self.f / self.fs)
        self.k += 1
        return np.full(self.n, float(amplitude_ma) * self.mv_per_ma if fire else 0.0)
