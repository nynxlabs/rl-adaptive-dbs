"""Self-tuning proportional DBS (Fleming, Orłowski, Lowery & Chaillet 2020, Eq. 9), and its
fixed-gain proportional comparators.

Each control period (default 20 ms) the controller reads the beta ARV x1 (plant units, times
`to_uV`), compares it with a target that follows a time schedule (uV, piecewise constant, seconds
from the controller's start), and sets the DBS amplitude:

    mu_k     = clip(theta_k * x1_k, lo, hi)                     (9a; mA at the nominal impedance)
    e_k      = (x1_k - target_k) / target_k                     relative error (or x1_k - target_k in uV)
    theta    : tau_theta dtheta/dt = r(e) - sigma theta         (9b), r = half-wave max(e, 0) (or |e|)

theta is integrated exactly over each period with r(e_k) held (zero-order hold):
theta_{k+1} = theta_k a + (r_k / sigma)(1 - a), a = exp(-sigma dt / tau_theta); `integrator="euler"`
gives theta_k + dt / tau_theta (r_k - sigma theta_k) instead. The output at call k uses theta_k
(errors before t_k), then theta advances with e_k. In fixed-gain mode theta never changes
(the paper's proportional controllers: Eq. 9a with theta constant). `last` holds what happened at
the latest call (`SelfTuningStep`), so a runner can log theta, mu and the error each step.

Source: the paper (CC BY, doi 10.3389/fnins.2020.00639), from its text only; our implementation.
tau_theta = 0.1 s and sigma = 0.00875 are the paper's. The other defaults are gap fills in our
pawtrace ledger (fleming2020selftuning): 20 ms period and the 0-3 mA clip (cited work: Fleming,
Dunn & Lowery 2020), relative error and half-wave rectification (interpretations), theta(0) = 0
(convention). The plant-unit -> uV scale (`to_uV`) is the plant's to state.
licenses.yaml: `controller.fleming2020selftuning`.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

# From the paper (spec ctrl.params).
TAU_THETA_S = 0.1
SIGMA = 0.00875
# Ledger gap fills (fleming2020selftuning ledger: gap.update_period, gap.amplitude_bounds, gap.theta0).
CONTROL_PERIOD_S = 0.02
AMPLITUDE_RANGE_MA = (0.0, 3.0)
THETA0 = 0.0

_EPS_T = 1e-9

Schedule = tuple[tuple[float, float], ...]


def as_schedule(value: float | Sequence[Sequence[float]]) -> Schedule:
    """A piecewise-constant schedule ((t_start_s, value), ...) starting at 0; a number = constant."""
    if isinstance(value, (int, float)):
        return ((0.0, float(value)),)
    out = tuple((float(t), float(v)) for t, v in value)
    if not out or out[0][0] != 0.0:
        raise ValueError("a schedule starts at t = 0")
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise ValueError("schedule start times must increase")
    return out


def schedule_at(schedule: Sequence[tuple[float, float]], t: float):
    """The value of the last segment starting at or before t (to float tolerance)."""
    v = schedule[0][1]
    for start, value in schedule:
        if start <= t + _EPS_T:
            v = value
        else:
            break
    return v


@dataclass(frozen=True)
class SelfTuningStep:
    """One controller call: inputs, the gain used, the output, and the gain after the update."""

    t_s: float                 # controller time (k * period)
    x1: float | None           # beta ARV read (plant units); None before the first sample
    x1_uV: float | None
    target_uV: float
    error: float | None        # e (relative or uV); None without a reading
    drive: float               # r(e) that fed theta's update
    theta: float               # gain used for this output
    theta_next: float          # gain after the update
    mu_raw_mA: float           # theta * x1_uV before the clip
    mu_mA: float               # commanded amplitude (at the nominal impedance)

    def to_dict(self) -> dict:
        return asdict(self)


class SelfTuningController:
    """Eq. (9) of Fleming et al. 2020 (self-tuning), or Eq. (9a) with fixed theta (proportional).

    Use `self_tuning(...)`, `proportional(theta, ...)` or `dbs_off(...)`. Emits
    `StimCommand(amplitude=mu)` in mA at the nominal impedance; a runner applies any impedance
    change (adapters.scenarios.fleming2020_selftuning).
    """

    def __init__(self, target_uV: float | Sequence[Sequence[float]], *,
                 mode: Literal["self_tuning", "fixed"] = "self_tuning",
                 theta0: float = THETA0,
                 tau_theta_s: float = TAU_THETA_S, sigma: float = SIGMA,
                 signal: str = "beta_arv", units: str = "uV", to_uV: float = 1.0,
                 min_rate_hz: float | None = None, read: Literal["latest", "mean"] = "latest",
                 control_period_s: float = CONTROL_PERIOD_S,
                 amplitude_range_mA: tuple[float, float] = AMPLITUDE_RANGE_MA,
                 amplitude_units: str | None = "mA",
                 error: Literal["relative", "absolute"] = "relative",
                 rectify: Literal["half-wave", "full-wave"] = "half-wave",
                 integrator: Literal["exact", "euler"] = "exact",
                 label: str | None = None):
        if mode not in ("self_tuning", "fixed"):
            raise ValueError("mode is 'self_tuning' or 'fixed'")
        if error not in ("relative", "absolute"):
            raise ValueError("error is 'relative' or 'absolute'")
        if rectify not in ("half-wave", "full-wave"):
            raise ValueError("rectify is 'half-wave' or 'full-wave'")
        if integrator not in ("exact", "euler"):
            raise ValueError("integrator is 'exact' or 'euler'")
        if read not in ("latest", "mean"):
            raise ValueError("read is 'latest' or 'mean'")
        if tau_theta_s <= 0 or sigma < 0 or control_period_s <= 0 or to_uV <= 0:
            raise ValueError("need tau_theta_s > 0, sigma >= 0, control_period_s > 0, to_uV > 0")
        lo, hi = amplitude_range_mA
        if not 0 <= lo <= hi:
            raise ValueError("need 0 <= amplitude_range_mA[0] <= amplitude_range_mA[1]")
        if theta0 < 0:
            raise ValueError("theta0 must be >= 0")
        self.target_schedule = as_schedule(target_uV)
        if error == "relative" and any(v <= 0 for _, v in self.target_schedule):
            raise ValueError("a relative error needs targets > 0")
        self.mode, self.theta0 = mode, float(theta0)
        self.tau_theta_s, self.sigma = float(tau_theta_s), float(sigma)
        self.signal, self.to_uV, self.read = signal, float(to_uV), read
        self.dt = float(control_period_s)
        self.amplitude_range_mA = (float(lo), float(hi))
        self.error_mode, self.rectify, self.integrator = error, rectify, integrator
        self.label = label or (mode if mode == "self_tuning" else f"p{theta0:g}")
        self.needs = ControllerNeeds(
            signals=(SignalNeed(signal, units, min_rate_hz),),
            stim_params=frozenset({StimParam.AMPLITUDE}),
            stim_ranges={StimParam.AMPLITUDE: self.amplitude_range_mA},
            amplitude_units=amplitude_units,
            control_period_s=self.dt)
        self.reset(0)

    # -- constructors

    @classmethod
    def self_tuning(cls, target_uV, **kw) -> SelfTuningController:
        return cls(target_uV, mode="self_tuning", **kw)

    @classmethod
    def proportional(cls, theta: float, target_uV, **kw) -> SelfTuningController:
        """Fixed gain: mu = theta * x1 (theta in mA/uV). The target is only logged and scored."""
        return cls(target_uV, mode="fixed", theta0=theta, **kw)

    @classmethod
    def dbs_off(cls, target_uV, **kw) -> SelfTuningController:
        """Always 0 mA (fixed gain 0): the DBS-off reference run."""
        kw.setdefault("label", "off")
        return cls(target_uV, mode="fixed", theta0=0.0, **kw)

    def describe(self) -> dict:
        """Settings as plain data (for run records)."""
        return {
            "class": type(self).__name__, "label": self.label, "mode": self.mode,
            "theta0": self.theta0, "tau_theta_s": self.tau_theta_s, "sigma": self.sigma,
            "signal": self.signal, "units": self.needs.signals[0].units, "to_uV": self.to_uV,
            "read": self.read, "control_period_s": self.dt,
            "amplitude_range_mA": list(self.amplitude_range_mA),
            "error": self.error_mode, "rectify": self.rectify, "integrator": self.integrator,
            "target_uV": [list(s) for s in self.target_schedule],
        }

    # -- Controller protocol

    def reset(self, seed: int) -> None:
        self.k = 0
        self.theta = self.theta0
        self._x1: float | None = None
        self.last: SelfTuningStep | None = None

    def act(self, observation: Observation) -> StimCommand:
        t = self.k * self.dt
        x = observation.latest(self.signal) if self.read == "latest" else observation.mean(self.signal)
        if x is not None:
            self._x1 = float(x)
        x1 = self._x1
        target = schedule_at(self.target_schedule, t)
        theta = self.theta
        if x1 is None:
            x1_uV = err = None
            drive = 0.0
            raw = 0.0
        else:
            x1_uV = x1 * self.to_uV
            err = self.error(x1_uV, target)
            drive = max(err, 0.0) if self.rectify == "half-wave" else abs(err)
            raw = theta * x1_uV
        lo, hi = self.amplitude_range_mA
        mu = min(max(raw, lo), hi)
        if self.mode == "self_tuning" and x1 is not None:
            self.theta = self.advance(theta, drive, self.dt)
        self.last = SelfTuningStep(t, x1, x1_uV, target, err, drive, theta, self.theta, raw, mu)
        self.k += 1
        return StimCommand(amplitude=mu)

    # -- checkpoints (pawtrace.checkpoint.Checkpointable)

    def save_checkpoint(self, path) -> dict:
        """Everything `act` changes, as JSON (plain floats, so exact); nothing goes to `path`.
        The controller draws no random numbers, so there's no RNG state to keep."""
        return {"k": self.k, "theta": self.theta, "x1": self._x1,
                "last": None if self.last is None else self.last.to_dict(), "settings": self.describe()}

    def load_checkpoint(self, path, state: dict) -> None:
        """Back to a saved state (in place of `reset`); refuses one saved with other settings."""
        mine = json.loads(json.dumps(self.describe()))
        if state.get("settings") != mine:
            raise ValueError(f"checkpoint of a controller with other settings:\n  then {state.get('settings')}\n  now  {mine}")
        self.k = int(state["k"])
        self.theta = float(state["theta"])
        self._x1 = None if state["x1"] is None else float(state["x1"])
        self.last = None if state["last"] is None else SelfTuningStep(**state["last"])

    # -- the law

    def error(self, x1_uV: float, target_uV: float) -> float:
        d = x1_uV - target_uV
        return d / target_uV if self.error_mode == "relative" else d

    def advance(self, theta: float, drive: float, dt: float) -> float:
        """theta after dt of (9b) with the rectified error `drive` held constant."""
        if self.integrator == "euler":
            return theta + dt / self.tau_theta_s * (drive - self.sigma * theta)
        if self.sigma == 0:
            return theta + drive * dt / self.tau_theta_s
        a = math.exp(-self.sigma * dt / self.tau_theta_s)
        return theta * a + drive / self.sigma * (1.0 - a)
