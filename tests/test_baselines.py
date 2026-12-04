"""Baselines on the mock plant (a test double), plus synthetic inputs for the control laws."""
import numpy as np
import pytest

from adapters import Adapter, IncompatiblePairError, Observation, SignalNeed, SignalSpec, StimCommand, StimParam
from adapters.metrics import summarize
from controllers.parkinsons.baselines import (
    ContinuousDBS,
    DualThreshold,
    NoStim,
    PIController,
    ProportionalController,
    SingleThreshold,
    calibrate,
)
from plants.mock import MockPlant

BETA = SignalNeed("beta_power", "a.u.")
SEED = 11


def obs(v):
    vals = np.array([] if v is None else [v], dtype=float)
    return Observation(0, 0.01, {"beta_power": vals}, {"beta_power": SignalSpec("beta_power", "a.u.", 1000)})


def run(ctrl, seconds=4.0, seed=SEED):
    return Adapter(ctrl, MockPlant(seed=seed)).run(seconds, seed=seed)


def period_means(trace):
    return [r.observation.values["beta_power"].mean() for r in trace.records]


@pytest.fixture(scope="module")
def cal():
    return calibrate(MockPlant(), BETA, seed=SEED, duration_s=4.0, discard_s=0.5)


@pytest.fixture(scope="module")
def off():
    return run(NoStim())


# ---------------------------------------------------------------- open loop


def test_no_stim_delivers_nothing(off):
    m = summarize(off, "beta_power")
    assert m.time_on_fraction == 0 and m.energy_per_s == 0 and m.pulse_rate_hz == 0
    assert m.biomarker_mean == pytest.approx(1.0, abs=0.05)


def test_continuous_dbs_metrics(off):
    tr = run(ContinuousDBS(130.0, amplitude=3.0, pulse_width_ms=0.06))
    m = summarize(tr, "beta_power", reference=off)
    assert m.time_on_fraction == 1 and m.mean_frequency_hz == 130 and m.mean_amplitude == 3
    assert m.pulse_rate_hz == pytest.approx(130, abs=0.5)
    assert m.energy_per_s == pytest.approx(130 * 9 * 0.06, rel=0.01)
    assert m.suppression > 0.3


def test_continuous_dbs_refused_out_of_range():
    with pytest.raises(IncompatiblePairError, match=r"\[range\] frequency_hz"):
        run(ContinuousDBS(300.0))


# ---------------------------------------------------------------- calibration


def test_calibration_is_seeded_and_uses_percentiles(cal):
    again = calibrate(MockPlant(), BETA, seed=SEED, duration_s=4.0, discard_s=0.5)
    assert np.array_equal(cal.values, again.values)
    assert len(cal.values) == 350  # 400 periods, first 50 discarded
    assert cal.percentile(50) == pytest.approx(np.median(cal.values))
    other = calibrate(MockPlant(), BETA, seed=SEED + 1, duration_s=4.0, discard_s=0.5)
    assert not np.array_equal(cal.values, other.values)


def test_calibration_checks_the_signal():
    with pytest.raises(IncompatiblePairError, match="lfp"):
        calibrate(MockPlant(), SignalNeed("lfp", "a.u."), seed=0, duration_s=0.1)


# ---------------------------------------------------------------- thresholds


def test_single_threshold_switches_on_the_previous_period(cal, off):
    ctrl = SingleThreshold.calibrated(cal, BETA, on_settings=StimCommand(frequency_hz=130.0))
    assert ctrl.threshold == cal.percentile(50)
    tr = run(ctrl)
    means = period_means(tr)
    for prev, rec in zip(means, tr.records[1:]):
        assert rec.stim.on == (prev > ctrl.threshold)
    m = summarize(tr, "beta_power", reference=off)
    full = summarize(run(ContinuousDBS(130.0)), "beta_power")
    assert 0.05 < m.time_on_fraction < 0.95
    assert m.suppression > 0 and m.energy_per_s < full.energy_per_s


def test_dual_threshold_calibrated_band(cal):
    ctrl = DualThreshold.calibrated(cal, BETA, mode="on_off")
    assert (ctrl.lower, ctrl.upper) == (cal.percentile(25), cal.percentile(75))


def test_dual_threshold_amplitude_ramps_and_holds():
    # a band the stimulated mock can reach (the no-stimulation band sits above it)
    ctrl = DualThreshold(BETA, 0.55, 0.65, mode="amplitude", amp_min=0.5, amp_max=4.0,
                         ramp_up_per_s=5.0, ramp_down_per_s=2.0)
    tr = run(ctrl)
    means, amps = period_means(tr), [r.stim.amplitude for r in tr.records]
    assert all(0.5 <= a <= 4.0 for a in amps) and all(r.stim.on for r in tr.records)
    moves = {"up": 0, "down": 0, "hold": 0}
    for prev, a0, a1 in zip(means, amps, amps[1:]):
        if prev > ctrl.upper:
            assert a1 == pytest.approx(min(a0 + 0.05, 4.0)); moves["up"] += 1
        elif prev < ctrl.lower:
            assert a1 == pytest.approx(max(a0 - 0.02, 0.5)); moves["down"] += 1
        else:
            assert a1 == a0; moves["hold"] += 1
    assert all(moves.values())  # every branch exercised


def test_dual_threshold_on_off_hysteresis():
    ctrl = DualThreshold(BETA, 0.4, 0.6, mode="on_off")
    seq = [0.5, 0.7, 0.5, 0.45, 0.3, 0.5, None, 0.65]
    want = [False, True, True, True, False, False, False, True]
    assert [ctrl.act(obs(v)).on for v in seq] == want


def test_threshold_needs_reflect_settings():
    t = SingleThreshold(BETA, 0.5, on_settings=StimCommand(frequency_hz=130.0, amplitude=2.0))
    assert t.needs.stim_params == {StimParam.ON, StimParam.FREQUENCY, StimParam.AMPLITUDE}
    with pytest.raises(ValueError):
        DualThreshold(BETA, 0.4, 0.6, mode="amplitude", amp_min=0, amp_max=1)  # no ramps
    with pytest.raises(ValueError):
        DualThreshold(BETA, 0.6, 0.4, mode="on_off")
    amp = dict(mode="amplitude", amp_min=0.5, amp_max=4.0, ramp_up_per_s=5.0, ramp_down_per_s=2.0)
    for bad in (0.4, 4.1):
        with pytest.raises(ValueError, match="amp_start"):
            DualThreshold(BETA, 0.4, 0.6, amp_start=bad, **amp)
    with pytest.raises(ValueError, match="ramp"):
        DualThreshold(BETA, 0.4, 0.6, **{**amp, "ramp_down_per_s": -1.0})
    assert DualThreshold(BETA, 0.4, 0.6, amp_start=4.0, **amp).amp == 4.0


# ---------------------------------------------------------------- P / PI


def pi(**kw):
    base = dict(param=StimParam.AMPLITUDE, kp=2.0, ki=8.0, u_min=0.0, u_max=5.0, u0=0.0)
    return PIController(BETA, kw.pop("setpoint", 0.6), **{**base, **kw})


def test_pi_tracks_a_setpoint_on_the_mock():
    tr = run(pi(setpoint=0.6), seconds=10.0)
    tail = tr.signal("beta_power")[-4000:]
    assert tail.mean() == pytest.approx(0.6, abs=0.03)
    p = run(ProportionalController(BETA, 0.6, param=StimParam.AMPLITUDE, kp=2.0, u_min=0, u_max=5, u0=0),
            seconds=10.0)
    # P alone leaves a steady-state offset (biomarker stays above the setpoint)
    assert p.signal("beta_power")[-4000:].mean() > tail.mean() + 0.03


def test_pi_clamps_and_anti_windup():
    c = pi(setpoint=0.1)                      # unreachable: output pinned at u_max
    us = [c.act(obs(1.0)).amplitude for _ in range(300)]
    assert max(us) == 5.0 and us[-1] == 5.0
    stuck = c.integral
    for _ in range(100):
        c.act(obs(1.0))
    assert c.integral == stuck                # no wind-up while saturated
    # biomarker well below the setpoint: the output leaves the clamp at once
    assert c.act(obs(0.0)).amplitude < 5.0
    lo = pi(setpoint=0.9)
    assert min(lo.act(obs(0.0)).amplitude for _ in range(50)) == 0.0  # lower clamp


def test_pi_rate_limit():
    c = pi(setpoint=0.2, rate_limit_per_s=10.0)   # at most 0.1 per 10 ms period
    us = [c.u] + [c.act(obs(1.0)).amplitude for _ in range(80)]
    steps = np.diff(us)
    assert np.all(np.abs(steps) <= 0.1 + 1e-12) and steps.max() == pytest.approx(0.1)
    assert us[-1] == 5.0
    down = [c.act(obs(0.0)).amplitude for _ in range(5)]
    assert np.all(np.abs(np.diff([5.0] + down)) <= 0.1 + 1e-12)


def test_proportional_law_exact():
    c = ProportionalController(BETA, 0.5, param=StimParam.FREQUENCY, kp=100.0, u_min=10.0,
                               u_max=200.0, u0=50.0)
    assert c.act(obs(0.8)).frequency_hz == pytest.approx(80.0)
    assert c.act(obs(3.0)).frequency_hz == 200.0
    assert c.act(obs(None)).frequency_hz == 200.0  # no samples: hold


def test_pi_holds_without_samples_and_validates():
    c = pi()
    c.act(obs(1.0))
    u = c.u
    assert c.act(obs(None)).amplitude == u
    with pytest.raises(ValueError):
        pi(u0=6.0)
    with pytest.raises(ValueError):
        pi(param=StimParam.ON)


# ---------------------------------------------------------------- determinism


@pytest.mark.parametrize("make", [
    lambda: SingleThreshold(BETA, 0.9),
    lambda: DualThreshold(BETA, 0.8, 0.95, mode="amplitude", amp_min=0, amp_max=4,
                          ramp_up_per_s=5, ramp_down_per_s=5),
    lambda: pi(),
])
def test_same_seed_same_trace(make):
    a, b, c = (run(make(), seconds=1.0, seed=s) for s in (3, 3, 4))
    assert np.array_equal(a.signal("beta_power"), b.signal("beta_power"))
    assert [r.stim for r in a.records] == [r.stim for r in b.records]
    assert not np.array_equal(a.signal("beta_power"), c.signal("beta_power"))
