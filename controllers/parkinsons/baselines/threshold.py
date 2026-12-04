"""Threshold baselines: single-threshold on/off, and dual-threshold with a hold band.

The biomarker each control period is the mean of its samples over the last period
(`read_biomarker`). A period with no samples keeps the last decision.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

from .calibration import DEFAULT_CONTROL_PERIOD_S, Calibration, read_biomarker

# Testbed conventions (not from a paper) for calibrated levels, as percentiles of the
# no-stimulation biomarker on the same plant and seed.
SINGLE_THRESHOLD_PERCENTILE = 50.0
DUAL_THRESHOLD_PERCENTILES = (25.0, 75.0)


def _ranges(cmd: StimCommand) -> dict:
    return {p: (getattr(cmd, p.value),) * 2 for p in cmd.params() if p is not StimParam.ON}


class SingleThreshold:
    """On while the biomarker is above `threshold`, off below it.

    `on_settings` are the other stimulation parameters sent with every command (frequency,
    amplitude, pulse width; empty = keep the plant's).

    Source: single-threshold adaptive DBS as described in Bronte-Stewart et al. 2020 (CC BY),
    cited by name only; no values are taken from it. Calibrated default: the median of the
    no-stimulation biomarker (a testbed convention).
    licenses.yaml: `core`; `paper.bronte-stewart2020` (reference).
    """

    def __init__(self, biomarker: SignalNeed, threshold: float, *,
                 on_settings: StimCommand = StimCommand(),
                 control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        if on_settings.on is not None:
            raise ValueError("on_settings sets the other parameters; the controller sets `on`")
        self.biomarker, self.threshold, self.on_settings = biomarker, threshold, on_settings
        self.needs = ControllerNeeds(signals=(biomarker,),
                                     stim_params=frozenset({StimParam.ON}) | on_settings.params(),
                                     stim_ranges=_ranges(on_settings),
                                     control_period_s=control_period_s)
        self.reset(0)

    @classmethod
    def calibrated(cls, cal: Calibration, biomarker: SignalNeed, *,
                   percentile: float = SINGLE_THRESHOLD_PERCENTILE, **kw) -> SingleThreshold:
        return cls(biomarker, cal.percentile(percentile), control_period_s=cal.control_period_s, **kw)

    def reset(self, seed: int) -> None:
        self.on = False

    def act(self, observation: Observation) -> StimCommand:
        b = read_biomarker(observation, self.biomarker)
        if b is not None:
            self.on = b > self.threshold
        return replace(self.on_settings, on=self.on)


class DualThreshold:
    """Dual threshold with a hold band [`lower`, `upper`].

    - `mode="amplitude"`: stimulation stays on; above `upper` the amplitude ramps up at
      `ramp_up_per_s`, below `lower` it ramps down at `ramp_down_per_s`, inside the band it
      holds; always within [`amp_min`, `amp_max`]. Starts at `amp_start` (default `amp_min`).
    - `mode="on_off"`: on above `upper`, off below `lower`, unchanged inside the band.

    Source: dual-threshold adaptive DBS as described in Bronte-Stewart et al. 2020 (CC BY),
    cited by name only; we work from it rather than Velisar 2019 (subscription). No values are
    taken from it. Calibrated default band: the 25th and 75th percentiles of the
    no-stimulation biomarker (a testbed convention).
    licenses.yaml: `core`; `paper.bronte-stewart2020` (reference).
    """

    def __init__(self, biomarker: SignalNeed, lower: float, upper: float, *,
                 mode: Literal["amplitude", "on_off"],
                 amp_min: float | None = None, amp_max: float | None = None,
                 ramp_up_per_s: float | None = None, ramp_down_per_s: float | None = None,
                 amp_start: float | None = None,
                 on_settings: StimCommand = StimCommand(),
                 control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        if lower > upper:
            raise ValueError("lower must be <= upper")
        if on_settings.on is not None or on_settings.amplitude is not None and mode == "amplitude":
            raise ValueError("on_settings may not set what the controller sets")
        self.biomarker, self.lower, self.upper, self.mode = biomarker, lower, upper, mode
        self.on_settings = on_settings
        self.period = control_period_s
        params = frozenset({StimParam.ON}) | on_settings.params()
        ranges = _ranges(on_settings)
        if mode == "amplitude":
            for n, v in dict(amp_min=amp_min, amp_max=amp_max, ramp_up_per_s=ramp_up_per_s,
                             ramp_down_per_s=ramp_down_per_s).items():
                if v is None:
                    raise ValueError(f"mode='amplitude' needs {n}")
            if not amp_min <= amp_max:
                raise ValueError("amp_min must be <= amp_max")
            if ramp_up_per_s < 0 or ramp_down_per_s < 0:
                raise ValueError("ramp rates must be >= 0")
            amp_start = amp_min if amp_start is None else amp_start
            if not amp_min <= amp_start <= amp_max:
                raise ValueError("amp_start must lie in [amp_min, amp_max]")
            self.amp_min, self.amp_max = amp_min, amp_max
            self.ramp_up, self.ramp_down = ramp_up_per_s, ramp_down_per_s
            self.amp_start = amp_start
            params |= {StimParam.AMPLITUDE}
            ranges[StimParam.AMPLITUDE] = (amp_min, amp_max)
        elif mode != "on_off":
            raise ValueError(f"unknown mode {mode!r}")
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=params, stim_ranges=ranges,
                                     control_period_s=control_period_s)
        self.reset(0)

    @classmethod
    def calibrated(cls, cal: Calibration, biomarker: SignalNeed, *,
                   percentiles: tuple[float, float] = DUAL_THRESHOLD_PERCENTILES, **kw) -> DualThreshold:
        lo, hi = (cal.percentile(q) for q in percentiles)
        return cls(biomarker, lo, hi, control_period_s=cal.control_period_s, **kw)

    def reset(self, seed: int) -> None:
        self.on = self.mode == "amplitude"
        if self.mode == "amplitude":
            self.amp = self.amp_start

    def act(self, observation: Observation) -> StimCommand:
        b = read_biomarker(observation, self.biomarker)
        if self.mode == "on_off":
            if b is not None and b > self.upper:
                self.on = True
            elif b is not None and b < self.lower:
                self.on = False
            return replace(self.on_settings, on=self.on)
        if b is not None and b > self.upper:
            self.amp = min(self.amp + self.ramp_up * self.period, self.amp_max)
        elif b is not None and b < self.lower:
            self.amp = max(self.amp - self.ramp_down * self.period, self.amp_min)
        return replace(self.on_settings, on=True, amplitude=self.amp)
