"""Pair one controller with one plant, after checking they line up.

`check_pair` compares a controller's `ControllerNeeds` with a plant's `PlantCapabilities` and
lists every mismatch: a signal the plant doesn't record, wrong units, too slow a sampling rate,
a stimulation parameter the plant doesn't accept, a command range outside the plant's range,
or a control period that isn't a whole number of plant steps. `Adapter` refuses to build a pair
with any mismatch (`IncompatiblePairError`, naming each one), then runs it: it maps the plant's
signals to the controller's observation (renaming through `signal_map`), maps actions to
commands (through an `ActionMap`, for controllers that emit actions), checks each command
against the plant's limits, and records a `Trace`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .interface import (
    ActionMap,
    Controller,
    ControllerNeeds,
    Observation,
    Plant,
    PlantCapabilities,
    Pulses,
    StimCommand,
    StimCommandError,
    StimParam,
    StimState,
    whole_steps,
)

MismatchKind = Literal["signal", "units", "rate", "stim", "range", "timing", "action"]


@dataclass(frozen=True)
class Mismatch:
    kind: MismatchKind
    message: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.message}"


class IncompatiblePairError(ValueError):
    """The controller's needs don't fit the plant's capabilities."""

    def __init__(self, controller: str, plant: str, mismatches: list[Mismatch]):
        self.mismatches = mismatches
        lines = "\n".join(f"  - {m}" for m in mismatches)
        super().__init__(f"{controller} can't run on {plant}:\n{lines}")


def _name(obj: Any) -> str:
    return type(obj).__name__


def check_pair(
    needs: ControllerNeeds,
    caps: PlantCapabilities,
    *,
    signal_map: Mapping[str, str] | None = None,
    action_map: ActionMap | None = None,
) -> list[Mismatch]:
    """Every way `needs` doesn't fit `caps` (empty if they fit)."""
    out: list[Mismatch] = []
    signal_map = dict(signal_map or {})
    period = needs.control_period_s

    # timing
    if whole_steps(period, caps.min_step_s) is None:
        out.append(Mismatch("timing", f"control period {period} s is not a whole number of the "
                                      f"plant's {caps.min_step_s} s steps"))

    # signals
    needed = {n.name for n in needs.signals}
    for extra in sorted(set(signal_map) - needed):
        out.append(Mismatch("signal", f"signal_map renames {extra!r}, which the controller doesn't read"))
    recorded = ", ".join(s.name for s in caps.signals) or "nothing"
    for need in needs.signals:
        plant_name = signal_map.get(need.name, need.name)
        spec = caps.signal(plant_name)
        label = need.name if plant_name == need.name else f"{need.name!r} (plant {plant_name!r})"
        if spec is None:
            out.append(Mismatch("signal", f"needs signal {label!r}; the plant records {recorded}"))
            continue
        if spec.units != need.units:
            out.append(Mismatch("units", f"signal {label} is in {spec.units!r}; the controller "
                                         f"needs {need.units!r}"))
        min_rate = need.min_rate_hz if need.min_rate_hz is not None else 1.0 / period
        if spec.rate_hz < min_rate * (1 - 1e-9):
            why = "" if need.min_rate_hz is not None else " (one sample per control period)"
            out.append(Mismatch("rate", f"signal {label} is sampled at {spec.rate_hz} Hz; the "
                                        f"controller needs at least {min_rate:g} Hz{why}"))

    # actions
    params = set(needs.stim_params)
    if needs.emits == "action":
        if action_map is None:
            out.append(Mismatch("action", "the controller emits actions in its own space; pass an "
                                          "action_map that turns them into stimulation commands"))
        else:
            for p in sorted(params - action_map.sets, key=lambda p: p.value):
                out.append(Mismatch("action", f"the controller needs {p.value!r} driven, but the "
                                              f"action map doesn't set it"))
            params |= action_map.sets
    elif action_map is not None:
        out.append(Mismatch("action", "the controller emits stimulation commands; an action_map "
                                      "would be ignored"))

    # stimulation parameters and ranges
    accepted = caps.stim.accepts()
    names = ", ".join(sorted(p.value for p in accepted)) or "none"
    for p in sorted(params - accepted, key=lambda p: p.value):
        out.append(Mismatch("stim", f"sets {p.value!r}; the plant accepts {names}"))
    for p, (lo, hi) in sorted(needs.stim_ranges.items(), key=lambda kv: kv[0].value):
        r = caps.stim.range(p)
        if p in accepted and r is not None and (lo < r[0] or hi > r[1]):
            out.append(Mismatch("range", f"{p.value} may go to [{lo}, {hi}]; the plant accepts "
                                         f"[{r[0]}, {r[1]}]"))
    if needs.amplitude_units is not None and StimParam.AMPLITUDE in params \
            and needs.amplitude_units != caps.stim.amplitude_units:
        out.append(Mismatch("units", f"amplitude in {needs.amplitude_units!r}; the plant uses "
                                     f"{caps.stim.amplitude_units!r}"))
    return out


@dataclass(frozen=True)
class StepRecord:
    t_start_s: float
    duration_s: float
    action: Any                 # what the controller returned
    command: StimCommand        # after the action map
    stim: StimState             # in force during the step
    observation: Observation    # plant signals (plant names) recorded during the step
    pulses: Pulses


@dataclass(frozen=True)
class Trace:
    """One run: a record per control period."""

    records: tuple[StepRecord, ...]
    capabilities: PlantCapabilities
    seed: int

    @property
    def duration_s(self) -> float:
        return sum(r.duration_s for r in self.records)

    def signal(self, name: str) -> np.ndarray:
        """All samples of a plant signal over the run."""
        return np.concatenate([r.observation.values[name] for r in self.records]) \
            if self.records else np.zeros(0)

    def pulses(self) -> Pulses:
        return Pulses.concat([r.pulses for r in self.records])

    def stim_segments(self) -> list[tuple[float, StimState]]:
        """(duration, stimulation in force) per control period."""
        return [(r.duration_s, r.stim) for r in self.records]


def controller_seed(seed: int) -> int:
    """The controller's seed for run seed `seed`: derived, so it never shares the plant's stream."""
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])


class Adapter:
    """One controller paired with one plant. Raises `IncompatiblePairError` on any mismatch."""

    def __init__(
        self,
        controller: Controller,
        plant: Plant,
        *,
        signal_map: Mapping[str, str] | None = None,
        action_map: ActionMap | None = None,
    ):
        self.controller, self.plant = controller, plant
        self.signal_map = dict(signal_map or {})
        self.action_map = action_map
        needs, caps = controller.needs, plant.capabilities
        problems = check_pair(needs, caps, signal_map=self.signal_map, action_map=action_map)
        if problems:
            raise IncompatiblePairError(_name(controller), _name(plant), problems)
        self.needs, self.caps = needs, caps
        self.period_s = needs.control_period_s
        self._params = set(needs.stim_params) | (action_map.sets if action_map else set())
        self._obs: Observation | None = None
        self._t = 0.0
        self._seed = plant.seed

    # -- mapping

    def to_controller(self, obs: Observation) -> Observation:
        """The plant's observation, cut to the signals the controller reads, in its names."""
        values, specs = {}, {}
        for need in self.needs.signals:
            p = self.signal_map.get(need.name, need.name)
            values[need.name] = obs.values[p]
            specs[need.name] = replace(obs.specs[p], name=need.name)
        return Observation(obs.t_start_s, obs.t_end_s, values, specs)

    def to_command(self, action: Any) -> StimCommand:
        cmd = self.action_map(action) if self.needs.emits == "action" else action
        if not isinstance(cmd, StimCommand):
            raise TypeError(f"{_name(self.controller)} returned {cmd!r}, not a StimCommand")
        undeclared = cmd.params() - self._params
        problems = [f"sets {p.value!r}, which it didn't declare in its needs" for p in
                    sorted(undeclared, key=lambda p: p.value)] + self.caps.stim.problems(cmd)
        if problems:
            raise StimCommandError(f"{_name(self.controller)} command {cmd} rejected: " + "; ".join(problems))
        return cmd

    # -- running

    def reset(self, seed: int) -> None:
        """Reset the plant with `seed` and the controller with a seed derived from it."""
        self._seed = seed
        self._obs = self.plant.reset(seed)
        self.controller.reset(controller_seed(seed))
        self._t = 0.0

    def step(self) -> StepRecord:
        if self._obs is None:
            raise RuntimeError("call reset(seed) before step()")
        action = self.controller.act(self.to_controller(self._obs))
        cmd = self.to_command(action)
        res = self.plant.step(self.period_s, cmd)
        rec = StepRecord(self._t, self.period_s, action, cmd, res.stim, res.observation, res.pulses)
        self._obs = res.observation
        self._t += self.period_s
        return rec

    def run(self, duration_s: float, seed: int) -> Trace:
        """Reset with `seed`, then run whole control periods for `duration_s`."""
        n = whole_steps(duration_s, self.period_s)
        if n is None:
            raise ValueError(f"run length {duration_s} s is not a whole number of control periods "
                             f"({self.period_s} s)")
        self.reset(seed)
        records = tuple(self.step() for _ in range(n))
        end = getattr(self.controller, "end", None)
        if callable(end):
            end(self.to_controller(self._obs))
        return Trace(records, self.caps, seed)
