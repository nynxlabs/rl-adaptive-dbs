"""Interfaces and pairing: compatible pairs run, mismatched pairs are refused with a clear reason."""
import math

import numpy as np
import pytest

from adapters import (
    Adapter,
    ControllerNeeds,
    IncompatiblePairError,
    PlantCapabilities,
    PulseClock,
    SignalNeed,
    SignalSpec,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimParam,
    StimState,
    check_pair,
    whole_steps,
)
from adapters.metrics import energy_per_s, mean_while_on, suppression, time_on_fraction
from adapters.interface import Pulses

OFF = StimState(130.0, 2.0, 0.06, False)

CAPS = PlantCapabilities(
    stim=StimLimits(frequency_hz=(1, 250), amplitude=(0, 5), amplitude_units="mA",
                    pulse_width_ms=None, on_off=True),
    signals=(SignalSpec("beta", "a.u.", 1000.0), SignalSpec("rate", "Hz", 100.0)),
    min_step_s=0.001,
    initial_stim=OFF,
)


def needs(**kw):
    base = dict(signals=(SignalNeed("beta", "a.u."),), stim_params=frozenset({StimParam.ON}),
                control_period_s=0.01)
    return ControllerNeeds(**{**base, **kw})


def kinds(ms):
    return sorted(m.kind for m in ms)


# ---------------------------------------------------------------- commands and states


def test_command_none_means_keep():
    s = OFF.apply(StimCommand(on=True))
    assert s == StimState(130.0, 2.0, 0.06, True)
    assert s.apply(StimCommand(amplitude=3.0)).amplitude == 3.0
    assert StimCommand(on=True, amplitude=1).params() == {StimParam.ON, StimParam.AMPLITUDE}


def test_limits_report_unsupported_and_out_of_range():
    probs = CAPS.stim.problems(StimCommand(pulse_width_ms=0.1, frequency_hz=300, on=True))
    assert any("pulse_width_ms" in p and "not accepted" in p for p in probs)
    assert any("frequency_hz=300" in p and "outside" in p for p in probs)
    assert len(probs) == 2


def test_whole_steps():
    assert whole_steps(0.002, 0.001) == 2
    assert whole_steps(0.1, 0.02) == 5  # float noise tolerated
    assert whole_steps(0.0015, 0.001) is None
    assert whole_steps(0.0005, 0.001) is None


# ---------------------------------------------------------------- compatibility


def test_compatible_pair_has_no_mismatches():
    assert check_pair(needs(), CAPS) == []


def test_missing_signal_names_what_the_plant_records():
    ms = check_pair(needs(signals=(SignalNeed("lfp_beta", "a.u."),)), CAPS)
    assert kinds(ms) == ["signal"]
    assert "lfp_beta" in ms[0].message and "beta, rate" in ms[0].message


def test_signal_map_renames_and_flags_unknown_keys():
    n = needs(signals=(SignalNeed("lfp_beta", "a.u."),))
    assert check_pair(n, CAPS, signal_map={"lfp_beta": "beta"}) == []
    ms = check_pair(n, CAPS, signal_map={"lfp_beta": "beta", "other": "rate"})
    assert kinds(ms) == ["signal"] and "other" in ms[0].message


def test_wrong_units_and_slow_rate():
    ms = check_pair(needs(signals=(SignalNeed("beta", "uV^2"),)), CAPS)
    assert kinds(ms) == ["units"]
    # 'rate' is sampled at 100 Hz: fewer than one sample per 2 ms control period
    ms = check_pair(needs(signals=(SignalNeed("rate", "Hz"),), control_period_s=0.002), CAPS)
    assert kinds(ms) == ["rate"] and "one sample per control period" in ms[0].message
    ms = check_pair(needs(signals=(SignalNeed("beta", "a.u.", min_rate_hz=2000),)), CAPS)
    assert kinds(ms) == ["rate"]


def test_unsupported_stim_parameter():
    ms = check_pair(needs(stim_params=frozenset({StimParam.ON, StimParam.PULSE_WIDTH})), CAPS)
    assert kinds(ms) == ["stim"] and "pulse_width_ms" in ms[0].message


def test_range_and_amplitude_units():
    n = needs(stim_params=frozenset({StimParam.AMPLITUDE}),
              stim_ranges={StimParam.AMPLITUDE: (0.0, 8.0)}, amplitude_units="V")
    assert kinds(check_pair(n, CAPS)) == ["range", "units"]


def test_timing_mismatch():
    ms = check_pair(needs(control_period_s=0.0025), CAPS)
    assert kinds(ms) == ["timing"]
    assert kinds(check_pair(needs(control_period_s=0.0005), CAPS)) == ["rate", "timing"]


class _Map:
    sets = frozenset({StimParam.ON})

    def __call__(self, a):
        return StimCommand(on=bool(a))


def test_action_controllers_need_an_action_map():
    n = needs(emits="action")
    assert kinds(check_pair(n, CAPS)) == ["action"]
    assert check_pair(n, CAPS, action_map=_Map()) == []
    n2 = needs(emits="action", stim_params=frozenset({StimParam.ON, StimParam.FREQUENCY}))
    ms = check_pair(n2, CAPS, action_map=_Map())
    assert kinds(ms) == ["action"] and "frequency_hz" in ms[0].message
    assert kinds(check_pair(needs(), CAPS, action_map=_Map())) == ["action"]


def test_all_mismatches_reported_together():
    n = ControllerNeeds(signals=(SignalNeed("lfp", "a.u."),),
                        stim_params=frozenset({StimParam.PULSE_WIDTH}), control_period_s=0.0025)
    ms = check_pair(n, CAPS)
    assert kinds(ms) == ["signal", "stim", "timing"]


# ---------------------------------------------------------------- the adapter


class _FakePlant:
    seed = 0
    capabilities = CAPS

    def reset(self, seed=None):
        from adapters import Observation
        self.cmds = []
        return Observation(0, 0, {"beta": np.zeros(0), "rate": np.zeros(0)},
                           {s.name: s for s in CAPS.signals})

    def step(self, duration_s, command):
        from adapters import Observation, StepResult
        self.cmds.append(command)
        k = round(duration_s * 1000)
        return StepResult(Observation(0, duration_s, {"beta": np.ones(k), "rate": np.ones(k // 10)},
                                      {s.name: s for s in CAPS.signals}), Pulses.empty(), OFF)


class _Ctrl:
    def __init__(self, n, out):
        self.needs, self.out, self.seen = n, out, []

    def reset(self, seed):
        self.seed = seed

    def act(self, obs):
        self.seen.append(obs)
        return self.out


def test_adapter_refuses_mismatch_with_a_readable_error():
    with pytest.raises(IncompatiblePairError) as e:
        Adapter(_Ctrl(needs(signals=(SignalNeed("lfp", "a.u."),)), None), _FakePlant())
    msg = str(e.value)
    assert "_Ctrl can't run on _FakePlant" in msg and "[signal]" in msg and "lfp" in msg
    assert e.value.mismatches[0].kind == "signal"


def test_adapter_renames_signals_and_maps_actions():
    c = _Ctrl(needs(signals=(SignalNeed("lfp", "a.u."),), emits="action"), 1)
    p = _FakePlant()
    tr = Adapter(c, p, signal_map={"lfp": "beta"}, action_map=_Map()).run(0.03, seed=3)
    assert len(tr.records) == 3 and p.cmds == [StimCommand(on=True)] * 3
    assert set(c.seen[1].values) == {"lfp"} and len(c.seen[1].values["lfp"]) == 10
    assert c.seen[1].specs["lfp"].name == "lfp"
    assert c.seed != 3  # the controller's seed is derived, not the plant's


def test_adapter_rejects_undeclared_or_out_of_range_commands():
    p = _FakePlant()
    with pytest.raises(StimCommandError, match="didn't declare"):
        Adapter(_Ctrl(needs(), StimCommand(on=True, amplitude=1.0)), p).run(0.01, seed=0)
    n = needs(stim_params=frozenset({StimParam.AMPLITUDE}))
    with pytest.raises(StimCommandError, match="outside"):
        Adapter(_Ctrl(n, StimCommand(amplitude=9.0)), p).run(0.01, seed=0)
    with pytest.raises(TypeError, match="not a StimCommand"):
        Adapter(_Ctrl(needs(), 1), p).run(0.01, seed=0)
    with pytest.raises(ValueError, match="whole number"):
        Adapter(_Ctrl(needs(), StimCommand(on=True)), p).run(0.015, seed=0)


# ---------------------------------------------------------------- pulses and metrics


def test_pulse_clock_keeps_phase_and_restarts_on_turn_on():
    clk, on = PulseClock(), StimState(100.0, 1.0, 0.1, True)
    a = clk.pulses(0.0, 0.025, on)       # 0, 10, 20 ms
    b = clk.pulses(0.025, 0.05, on)      # 30, 40 ms (phase kept across the step)
    np.testing.assert_allclose(np.r_[a.times_s, b.times_s], [0, .01, .02, .03, .04])
    assert len(clk.pulses(0.05, 0.06, StimState(100.0, 1.0, 0.1, False))) == 0
    np.testing.assert_allclose(clk.pulses(0.065, 0.07, on).times_s, [0.065])
    assert len(clk.pulses(0.07, 0.08, StimState(100.0, 0.0, 0.1, True))) == 0  # zero amplitude


def test_energy_on_hand_built_pulse_trains():
    # 130 Hz, 2 mA, 60 us for 1 s: 130 * 2^2 * 0.06 = 31.2 mA^2*ms per s
    n = 130
    tr = Pulses(np.arange(n) / 130, np.full(n, 2.0), np.full(n, 0.06))
    assert energy_per_s(tr, 1.0) == pytest.approx(31.2)
    # the same pulses over 2 s of run: half the energy per second
    assert energy_per_s(tr, 2.0) == pytest.approx(15.6)
    # mixed train: 10 pulses at 1 mA/0.1 ms + 5 at 3 mA/0.05 ms over 0.5 s
    mixed = Pulses.concat([Pulses(np.zeros(10), np.ones(10), np.full(10, 0.1)),
                           Pulses(np.zeros(5), np.full(5, 3.0), np.full(5, 0.05))])
    assert energy_per_s(mixed, 0.5) == pytest.approx((10 * 0.1 + 5 * 9 * 0.05) / 0.5)
    assert energy_per_s(Pulses.empty(), 1.0) == 0.0


def test_time_on_and_means_while_on():
    on130 = StimState(130.0, 2.0, 0.06, True)
    on50 = StimState(50.0, 1.0, 0.06, True)
    seg = [(0.5, OFF), (0.3, on130), (0.2, on50)]
    assert time_on_fraction(seg) == pytest.approx(0.5)
    assert mean_while_on(seg, "frequency_hz") == pytest.approx((0.3 * 130 + 0.2 * 50) / 0.5)
    assert mean_while_on(seg, "amplitude") == pytest.approx((0.3 * 2 + 0.2 * 1) / 0.5)
    assert math.isnan(mean_while_on([(1.0, OFF)], "amplitude"))
    assert suppression(0.6, 1.0) == pytest.approx(0.4)
