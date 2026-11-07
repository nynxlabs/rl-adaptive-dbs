"""Proportional and proportional-integral (PI) control of one stimulation parameter.

Each control period, with biomarker b and error e = b - setpoint (more biomarker than wanted
means more stimulation):

    u_raw = u0 + kp * e + I + ki * e * dt
    u     = clamp(u_raw, u_min, u_max), then limited to change by at most rate_limit * dt

Anti-windup is conditional integration: the integral term only takes this period's ki * e * dt
if the output isn't saturated in the direction the error pushes it (by the clamps or the rate
limit). Stimulation is on throughout; the controlled parameter goes from u_min to u_max.

Source: closed-loop proportional / PI DBS on models is studied in Su et al. 2019 and Zhu et al.
2021 (both CC BY), cited by name only; no values are taken from them. The control law,
anti-windup, clamps and rate limits are textbook control theory. Gains, limits and u0 have no
defaults: they depend on the plant. Calibrated default setpoint: the 25th percentile of the
no-stimulation biomarker (a testbed convention).
licenses.yaml: `core`; `paper.su2019`, `paper.zhu2021` (reference).
"""
from __future__ import annotations

import math
from dataclasses import replace

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

from .calibration import DEFAULT_CONTROL_PERIOD_S, Calibration, read_biomarker

PI_SETPOINT_PERCENTILE = 25.0  # testbed convention, not from a paper


class PIController:
    """PI control of `param` (amplitude or frequency). See the module docstring."""

    def __init__(self, biomarker: SignalNeed, setpoint: float, *, param: StimParam,
                 kp: float, ki: float, u_min: float, u_max: float, u0: float,
                 rate_limit_per_s: float | None = None,
                 on_settings: StimCommand = StimCommand(),
                 control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        if param not in (StimParam.AMPLITUDE, StimParam.FREQUENCY, StimParam.PULSE_WIDTH):
            raise ValueError("param must be amplitude, frequency or pulse width")
        if not u_min <= u0 <= u_max:
            raise ValueError("need u_min <= u0 <= u_max")
        if on_settings.on is not None or getattr(on_settings, param.value) is not None:
            raise ValueError("on_settings may not set what the controller sets")
        if rate_limit_per_s is not None and rate_limit_per_s <= 0:
            raise ValueError("rate_limit_per_s must be positive")
        self.biomarker, self.setpoint, self.param = biomarker, setpoint, param
        self.kp, self.ki, self.u_min, self.u_max, self.u0 = kp, ki, u_min, u_max, u0
        self.rate_limit, self.on_settings, self.dt = rate_limit_per_s, on_settings, control_period_s
        ranges = {p: (getattr(on_settings, p.value),) * 2 for p in on_settings.params()}
        ranges[param] = (u_min, u_max)
        self.needs = ControllerNeeds(
            signals=(biomarker,),
            stim_params=frozenset({StimParam.ON, param}) | on_settings.params(),
            stim_ranges=ranges, control_period_s=control_period_s)
        self.reset(0)

    @classmethod
    def calibrated(cls, cal: Calibration, biomarker: SignalNeed, *,
                   percentile: float = PI_SETPOINT_PERCENTILE, **kw):
        return cls(biomarker, cal.percentile(percentile), control_period_s=cal.control_period_s, **kw)

    def reset(self, seed: int) -> None:
        self.integral = 0.0
        self.u = self.u0

    def act(self, observation: Observation) -> StimCommand:
        b = read_biomarker(observation, self.biomarker)
        if b is not None:
            self.u = self._update(b - self.setpoint)
        return replace(self.on_settings, on=True, **{self.param.value: self.u})

    def _update(self, e: float) -> float:
        di = self.ki * e * self.dt
        raw = self.u0 + self.kp * e + self.integral + di
        u = min(max(raw, self.u_min), self.u_max)
        if self.rate_limit is not None:
            step = self.rate_limit * self.dt
            u = min(max(u, self.u - step), self.u + step)
        # conditional integration: skip di when the output is held back in di's direction
        if not (u != raw and math.copysign(1.0, raw - u) == math.copysign(1.0, di) and di != 0):
            self.integral += di
        return u


class ProportionalController(PIController):
    """Proportional control (PI with ki = 0). Same source and licenses.yaml entries as PI."""

    def __init__(self, biomarker: SignalNeed, setpoint: float, *, param: StimParam, kp: float,
                 u_min: float, u_max: float, u0: float, **kw):
        super().__init__(biomarker, setpoint, param=param, kp=kp, ki=0.0, u_min=u_min,
                         u_max=u_max, u0=u0, **kw)
