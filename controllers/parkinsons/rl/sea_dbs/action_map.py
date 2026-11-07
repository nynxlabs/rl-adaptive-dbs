"""How SEA-DBS's binary action becomes a stimulation command (no torch needed)."""
from __future__ import annotations

from typing import Literal

from adapters.interface import StimCommand

from .config import not_built


class SeaDbsActionMap:
    """a_t = 1 delivers stimulation, a_t = 0 none (action.space.eq6), for one env step.

    action.stim_frequency is ambiguous, so the reading is a required argument:
    - 'train' (reading 1): a_t = 1 switches on a pulse train at `frequency_hz` for the step.
    - 'gate' (reading 2): the frequency sets a pulse grid and a_t gates single pulses. Not
      built: our `StimCommand` has no per-pulse gate.

    plant.dbs_pulse (amplitude, width) is missing too, so `amplitude` and `pulse_width_ms` are
    required; pass None explicitly to keep the plant's own.
    """

    def __init__(self, *, reading: Literal["train", "gate"], frequency_hz: float,
                 amplitude: float | None, pulse_width_ms: float | None):
        if reading == "gate":
            raise not_built("action.stim_frequency", "reading 2 needs per-pulse gating, which "
                            "the stimulation interface doesn't have")
        if reading != "train":
            raise ValueError(f"unknown reading {reading!r}")
        self.on = StimCommand(frequency_hz=frequency_hz, amplitude=amplitude,
                              pulse_width_ms=pulse_width_ms, on=True)
        self.sets = self.on.params()

    def __call__(self, action: int) -> StimCommand:
        if action not in (0, 1):
            raise ValueError(f"SEA-DBS actions are 0 or 1, got {action!r}")
        return self.on if action == 1 else StimCommand(on=False)

