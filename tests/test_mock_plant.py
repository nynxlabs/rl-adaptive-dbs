"""The mock plant (a test double): seeded, deterministic, and its biomarker falls with stimulation."""
import numpy as np
import pytest

from adapters import Plant, StimCommand, StimCommandError, StimState
from plants.mock import MockConfig, MockPlant


def run(p, cmds, dur=0.5):
    return np.concatenate([p.step(dur, c).observation.values["beta_power"] for c in cmds])


def test_is_a_plant():
    assert isinstance(MockPlant(), Plant)


def test_same_seed_same_output_and_reset_replays():
    cmds = [StimCommand(), StimCommand(on=True), StimCommand(amplitude=4.0)]
    a = run(MockPlant(seed=7), cmds)
    p = MockPlant(seed=7)
    assert np.array_equal(a, run(p, cmds))
    p.reset()
    assert np.array_equal(a, run(p, cmds))
    assert not np.array_equal(a, run(MockPlant(seed=8), cmds))
    p.reset(seed=8)
    assert np.array_equal(run(p, cmds), run(MockPlant(seed=8), cmds))


def test_biomarker_falls_with_frequency_and_amplitude():
    p = MockPlant()
    off = p.target(StimState(130, 2, 0.06, False))
    lo_f, hi_f = (p.target(StimState(f, 2, 0.06, True)) for f in (20, 130))
    lo_a, hi_a = (p.target(StimState(130, a, 0.06, True)) for a in (0.5, 4))
    assert off > lo_f > hi_f and off > lo_a > hi_a
    # the measured signal follows, with a lag
    p = MockPlant(seed=1)
    p.step(1.0, StimCommand())
    off_tail = p.step(1.0, StimCommand()).observation.values["beta_power"].mean()
    first = p.step(0.05, StimCommand(on=True, amplitude=4.0)).observation.values["beta_power"]
    settled = p.step(1.5, StimCommand()).observation.values["beta_power"][-500:].mean()
    assert first.mean() > settled + 0.1           # lag: not there after 50 ms
    assert settled == pytest.approx(p.target(p._stim), abs=0.05)
    assert off_tail == pytest.approx(1.0, abs=0.05)


def test_samples_pulses_and_signals():
    p = MockPlant()
    r = p.step(0.1, StimCommand(on=True, frequency_hz=100))
    assert len(r.observation.values["beta_power"]) == 100
    assert len(r.observation.values["pop_rate"]) == 10
    assert len(r.pulses) == 10 and r.stim.on
    assert p.capabilities.min_step_s == pytest.approx(0.001)


def test_refuses_bad_steps_and_commands():
    p = MockPlant()
    with pytest.raises(ValueError):
        p.step(0.0015, StimCommand())
    with pytest.raises(StimCommandError, match="outside"):
        p.step(0.001, StimCommand(amplitude=9))
    with pytest.raises(ValueError):
        MockConfig(pop_rate_hz=300)
