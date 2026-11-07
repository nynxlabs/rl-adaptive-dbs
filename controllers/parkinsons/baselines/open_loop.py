"""Open-loop baselines: no stimulation, and continuous DBS at a set frequency."""
from __future__ import annotations

from adapters.interface import ControllerNeeds, Observation, StimCommand, StimParam

from .calibration import DEFAULT_CONTROL_PERIOD_S


class NoStim:
    """Stimulation off, always: the reference every metric's suppression is measured against.

    Source: general practice (the off-stimulation condition), no paper values.
    licenses.yaml: `core`.
    """

    def __init__(self, control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        self.needs = ControllerNeeds(signals=(), stim_params=frozenset({StimParam.ON}),
                                     control_period_s=control_period_s)

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation: Observation) -> StimCommand:
        return StimCommand(on=False)


class ContinuousDBS:
    """Conventional open-loop DBS: on all the time at a set frequency (and, optionally, a set
    amplitude and pulse width; `None` keeps the plant's own).

    Source: conventional continuous DBS, as the comparison condition in the adaptive-DBS
    literature, e.g. Bronte-Stewart et al. 2020 (CC BY), cited by name only; no values are
    taken from it. The frequency is the caller's choice: we set no default.
    licenses.yaml: `core`; `paper.bronte-stewart2020` (reference).
    """

    def __init__(self, frequency_hz: float, amplitude: float | None = None,
                 pulse_width_ms: float | None = None,
                 control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        self.command = StimCommand(frequency_hz=frequency_hz, amplitude=amplitude,
                                   pulse_width_ms=pulse_width_ms, on=True)
        ranges = {p: (getattr(self.command, p.value),) * 2 for p in self.command.params()
                  if p is not StimParam.ON}
        self.needs = ControllerNeeds(signals=(), stim_params=self.command.params(),
                                     stim_ranges=ranges, control_period_s=control_period_s)

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation: Observation) -> StimCommand:
        return self.command
