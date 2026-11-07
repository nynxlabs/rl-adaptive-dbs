"""Reading the biomarker, and calibrating thresholds and setpoints from a no-stimulation run.

Threshold and setpoint baselines take their levels as percentiles of the biomarker with no
stimulation, on the same plant and seed they'll run on: `calibrate(...)` runs `NoStim` and
returns one biomarker value per control period. Which percentile each baseline uses by default
is a labelled testbed convention, not a value from a paper; a paper's own preset comes from its
pawtrace spec, later.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from adapters.interface import Observation, Plant, SignalNeed
from adapters.pairing import Adapter

# Testbed convention (not from a paper): the controllers here act every 10 ms.
DEFAULT_CONTROL_PERIOD_S = 0.01


def read_biomarker(obs: Observation, need: SignalNeed) -> float | None:
    """The biomarker for one control period: the mean of its samples (None if there are none)."""
    return obs.mean(need.name)


@dataclass(frozen=True)
class Calibration:
    """Per-control-period biomarker values from a no-stimulation run."""

    values: np.ndarray
    seed: int
    control_period_s: float

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.values, q))


def calibrate(
    plant: Plant,
    biomarker: SignalNeed,
    *,
    seed: int,
    duration_s: float,
    control_period_s: float = DEFAULT_CONTROL_PERIOD_S,
    discard_s: float = 0.0,
    signal_map: Mapping[str, str] | None = None,
) -> Calibration:
    """Run `NoStim` on `plant` with `seed` and collect the biomarker each control period.

    `discard_s` drops the start of the run (e.g. a settling transient). The plant is left after
    the run; the controller's own run resets it with the same seed.
    """
    from .open_loop import NoStim  # avoid an import cycle

    probe = _Probe(NoStim(control_period_s=control_period_s), biomarker)
    Adapter(probe, plant, signal_map=signal_map).run(duration_s, seed=seed)
    skip = round(discard_s / control_period_s)
    vals = np.array([v for v in probe.seen[1 + skip:] if v is not None])
    if not len(vals):
        raise ValueError("calibration run produced no biomarker samples")
    return Calibration(vals, seed, control_period_s)


class _Probe:
    """NoStim that also reads the biomarker (so the pair is checked for it too)."""

    def __init__(self, inner, need: SignalNeed):
        from dataclasses import replace
        self.inner, self.need, self.seen = inner, need, []
        self.needs = replace(inner.needs, signals=(need,))

    def reset(self, seed):
        self.seen = []
        self.inner.reset(seed)

    def act(self, obs):
        self.seen.append(read_biomarker(obs, self.need))
        return self.inner.act(obs)

    def end(self, obs):
        self.seen.append(read_biomarker(obs, self.need))
