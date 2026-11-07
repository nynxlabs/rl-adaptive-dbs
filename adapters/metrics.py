"""Shared metrics, the same for every controller on a plant.

- **Biomarker mean** over all samples of a signal, and **suppression** against a no-stimulation
  run on the same plant and seed: `1 - mean / mean_no_stim`.
- **Time-on fraction:** the share of time stimulation is delivering (on, with frequency,
  amplitude and pulse width above zero).
- **Mean frequency / amplitude / pulse width while delivering** (time-weighted; NaN if never on),
  and the **pulse rate** (delivered pulses per second over the whole run).
- **Energy:** the sum of I²·PW over the pulses actually delivered, per second of run, in the
  plant's (amplitude units)²·ms/s. It uses the plant's own pulse timing (`Pulses`), so a
  controller that switches often or a plant that drops pulses is scored on what was delivered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .interface import Pulses, StimState
from .pairing import Trace


def energy_per_s(pulses: Pulses, duration_s: float) -> float:
    """Σ amplitude² · pulse_width_ms over delivered pulses, divided by `duration_s`."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    return float(np.sum(pulses.amplitude ** 2 * pulses.pulse_width_ms)) / duration_s


def time_on_fraction(segments: list[tuple[float, StimState]]) -> float:
    total = sum(d for d, _ in segments)
    return sum(d for d, s in segments if s.delivering) / total if total > 0 else math.nan


def mean_while_on(segments: list[tuple[float, StimState]], field: str) -> float:
    """Time-weighted mean of a `StimState` field over the time stimulation is delivering."""
    on = [(d, getattr(s, field)) for d, s in segments if s.delivering]
    t = sum(d for d, _ in on)
    return sum(d * v for d, v in on) / t if t > 0 else math.nan


def suppression(mean: float, reference_mean: float) -> float:
    """1 - mean / reference_mean: 0 = no change from no-stimulation, 1 = fully suppressed."""
    return 1.0 - mean / reference_mean


@dataclass(frozen=True)
class RunMetrics:
    biomarker_mean: float
    suppression: float          # NaN without a no-stimulation reference
    time_on_fraction: float
    mean_frequency_hz: float    # while delivering
    mean_amplitude: float       # while delivering, plant units
    mean_pulse_width_ms: float  # while delivering
    pulse_rate_hz: float        # delivered pulses / run length
    energy_per_s: float         # Σ I²·PW / s, (plant amplitude units)²·ms/s


def summarize(trace: Trace, signal: str, reference: Trace | None = None) -> RunMetrics:
    """Metrics for `trace` on plant signal `signal`; `reference` is a no-stimulation run on
    the same plant and seed."""
    mean = float(np.mean(trace.signal(signal)))
    ref = float(np.mean(reference.signal(signal))) if reference is not None else math.nan
    seg, pulses, dur = trace.stim_segments(), trace.pulses(), trace.duration_s
    return RunMetrics(
        biomarker_mean=mean,
        suppression=suppression(mean, ref) if reference is not None else math.nan,
        time_on_fraction=time_on_fraction(seg),
        mean_frequency_hz=mean_while_on(seg, "frequency_hz"),
        mean_amplitude=mean_while_on(seg, "amplitude"),
        mean_pulse_width_ms=mean_while_on(seg, "pulse_width_ms"),
        pulse_rate_hz=len(pulses) / dur,
        energy_per_s=energy_per_s(pulses, dur),
    )
