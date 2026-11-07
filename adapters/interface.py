"""Shared types for plants, controllers and the adapters that pair them.

A **plant** is a simulated circuit. It declares what it can do (`PlantCapabilities`): which
stimulation parameters it accepts and in what ranges, which signals it records (name, units,
sampling rate), and its shortest step. A **controller** declares what it needs
(`ControllerNeeds`): which signals, which stimulation parameters, and its control period. An
adapter (`adapters.pairing.Adapter`) pairs one controller with one plant only when the needs
fit the capabilities, and refuses the pair with a clear error otherwise. A controller runs only
on plants whose signals and stimulation line up with it, never on "any" plant.

Plain Python: dataclasses for data, `typing.Protocol` for the two roles.
"""
from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

# Relative tolerance for "is this duration a whole number of steps".
_TIME_RTOL = 1e-9


class StimParam(str, enum.Enum):
    """A stimulation parameter a plant may accept and a controller may set."""

    FREQUENCY = "frequency_hz"
    AMPLITUDE = "amplitude"
    PULSE_WIDTH = "pulse_width_ms"
    ON = "on"


# ---------------------------------------------------------------- stimulation


@dataclass(frozen=True)
class StimCommand:
    """A physical stimulation command. `None` in a field means keep the current value.

    Amplitude is in the plant's own units (`StimLimits.amplitude_units`).
    """

    frequency_hz: float | None = None
    amplitude: float | None = None
    pulse_width_ms: float | None = None
    on: bool | None = None

    def params(self) -> frozenset[StimParam]:
        """The parameters this command sets (the fields that aren't None)."""
        return frozenset(StimParam(f.name) for f in fields(self) if getattr(self, f.name) is not None)


@dataclass(frozen=True)
class StimState:
    """The stimulation a plant is delivering: every field concrete."""

    frequency_hz: float
    amplitude: float
    pulse_width_ms: float
    on: bool

    def apply(self, command: StimCommand) -> StimState:
        """This state with the command's non-None fields written over it."""
        changes = {p.value: getattr(command, p.value) for p in command.params()}
        return replace(self, **changes)

    @property
    def delivering(self) -> bool:
        """On with a pulse rate and amplitude above zero."""
        return self.on and self.frequency_hz > 0 and self.amplitude > 0 and self.pulse_width_ms > 0


@dataclass(frozen=True)
class StimLimits:
    """Which stimulation parameters a plant accepts, and their ranges (inclusive).

    A `None` range means the plant does not accept that parameter: a command that sets it is
    refused, and the plant keeps its fixed value from `PlantCapabilities.initial_stim`.
    """

    frequency_hz: tuple[float, float] | None = None
    amplitude: tuple[float, float] | None = None
    amplitude_units: str = ""
    pulse_width_ms: tuple[float, float] | None = None
    on_off: bool = False

    def accepts(self) -> frozenset[StimParam]:
        out = {p for p in (StimParam.FREQUENCY, StimParam.AMPLITUDE, StimParam.PULSE_WIDTH)
               if getattr(self, p.value) is not None}
        if self.on_off:
            out.add(StimParam.ON)
        return frozenset(out)

    def range(self, param: StimParam) -> tuple[float, float] | None:
        return None if param is StimParam.ON else getattr(self, param.value)

    def problems(self, command: StimCommand) -> list[str]:
        """Why this command can't be applied (empty if it can)."""
        out = []
        for p in sorted(command.params(), key=lambda p: p.value):
            if p not in self.accepts():
                out.append(f"stimulation parameter {p.value!r} is not accepted by this plant")
                continue
            r = self.range(p)
            v = getattr(command, p.value)
            if r is not None and not (r[0] <= v <= r[1]):
                out.append(f"{p.value}={v} is outside the plant's range [{r[0]}, {r[1]}]")
        return out


class StimCommandError(ValueError):
    """A command sets a parameter the plant doesn't accept, or a value out of its range."""


@dataclass(frozen=True)
class Pulses:
    """Pulses a plant delivered: one entry per pulse (times in s, from the plant's clock)."""

    times_s: np.ndarray
    amplitude: np.ndarray
    pulse_width_ms: np.ndarray

    @staticmethod
    def empty() -> Pulses:
        z = np.zeros(0)
        return Pulses(z, z.copy(), z.copy())

    @staticmethod
    def concat(parts: list[Pulses]) -> Pulses:
        if not parts:
            return Pulses.empty()
        return Pulses(*(np.concatenate([getattr(p, f) for p in parts])
                        for f in ("times_s", "amplitude", "pulse_width_ms")))

    def __len__(self) -> int:
        return len(self.times_s)


# ---------------------------------------------------------------- signals and observations


@dataclass(frozen=True)
class SignalSpec:
    """A signal a plant records: e.g. a beta-band LFP power or a population firing rate."""

    name: str
    units: str
    rate_hz: float
    description: str = ""


@dataclass(frozen=True)
class Observation:
    """Signal samples over one stretch of time, by signal name.

    `values[name]` holds the samples taken in (t_start_s, t_end_s]; it may be empty (e.g. right
    after a reset, or a slow signal with no sample in a short step).
    """

    t_start_s: float
    t_end_s: float
    values: Mapping[str, np.ndarray]
    specs: Mapping[str, SignalSpec]

    def latest(self, name: str) -> float | None:
        v = self.values[name]
        return float(v[-1]) if len(v) else None

    def mean(self, name: str) -> float | None:
        v = self.values[name]
        return float(np.mean(v)) if len(v) else None


@dataclass(frozen=True)
class StepResult:
    """What one plant step returns."""

    observation: Observation
    pulses: Pulses
    stim: StimState  # the stimulation in force during the step (after the command)


# ---------------------------------------------------------------- plant


@dataclass(frozen=True)
class PlantCapabilities:
    """What a plant declares: stimulation it accepts, signals it records, and its timing.

    `min_step_s` is the shortest step it takes; every step must be a whole number of them.
    """

    stim: StimLimits
    signals: tuple[SignalSpec, ...]
    min_step_s: float
    initial_stim: StimState

    def signal(self, name: str) -> SignalSpec | None:
        return next((s for s in self.signals if s.name == name), None)


@runtime_checkable
class Plant(Protocol):
    """A simulated circuit.

    Construction is seeded: `PlantClass(config, seed)`. Two plants built from the same config
    and seed, driven by the same commands, return the same results.
    """

    seed: int

    @property
    def capabilities(self) -> PlantCapabilities: ...

    def reset(self, seed: int | None = None) -> Observation:
        """Back to the initial state. `seed=None` reuses the construction seed.

        Returns the observation at t = 0 (possibly with no samples).
        """
        ...

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        """Apply `command` (None fields keep their value), then simulate `duration_s`.

        Raises `StimCommandError` for a parameter the plant doesn't accept or a value out of
        range, and `ValueError` for a duration that isn't a whole number of `min_step_s`.
        """
        ...


def whole_steps(duration_s: float, step_s: float) -> int | None:
    """`duration_s / step_s` if it's a positive whole number (to float tolerance), else None."""
    if duration_s <= 0 or step_s <= 0:
        return None
    n = duration_s / step_s
    k = round(n)
    return k if k >= 1 and math.isclose(n, k, rel_tol=_TIME_RTOL, abs_tol=_TIME_RTOL) else None


# ---------------------------------------------------------------- controller


@dataclass(frozen=True)
class SignalNeed:
    """A signal a controller reads: its name (in the controller's words), units, and rate.

    `min_rate_hz=None` asks for at least one sample per control period.
    """

    name: str
    units: str
    min_rate_hz: float | None = None


@dataclass(frozen=True)
class ControllerNeeds:
    """What a controller declares it needs from a plant.

    - `signals`: the signals it reads.
    - `stim_params`: the stimulation parameters its commands set. For a controller that emits
      actions in its own space, the parameters the action map has to drive.
    - `stim_ranges`: optional ranges its commands stay within, per parameter (plant units);
      the adapter checks they fit inside the plant's ranges before running.
    - `amplitude_units`: if set, the plant's amplitude units must match.
    - `control_period_s`: how often it acts; must be a whole number of the plant's steps.
    - `emits`: "command" (returns `StimCommand`) or "action" (returns an action in its own
      space, which an `ActionMap` given to the adapter turns into a command).
    """

    signals: tuple[SignalNeed, ...]
    stim_params: frozenset[StimParam]
    control_period_s: float
    stim_ranges: Mapping[StimParam, tuple[float, float]] = field(default_factory=dict)
    amplitude_units: str | None = None
    emits: Literal["command", "action"] = "command"


@runtime_checkable
class Controller(Protocol):
    """A stimulation controller.

    `act` gets the signals from the last control period (named as in `needs.signals`) and
    returns a `StimCommand`, or an action in its own space if `needs.emits == "action"`.
    A controller may also define `end(observation) -> None`, which the adapter calls with the
    last observation of a run (e.g. so a learner can store its final transition).
    """

    @property
    def needs(self) -> ControllerNeeds: ...

    def reset(self, seed: int) -> None: ...

    def act(self, observation: Observation) -> StimCommand | Any: ...


class ActionMap(Protocol):
    """Turns a controller's action into a `StimCommand`. `sets` lists the parameters it sets."""

    @property
    def sets(self) -> frozenset[StimParam]: ...

    def __call__(self, action: Any) -> StimCommand: ...
