"""The self-tuning controller (Fleming et al. 2020, Eq. 9) on hand-made observations."""
import math

import numpy as np
import pytest

from adapters.interface import Observation, SignalSpec, StimParam
from controllers.parkinsons.baselines.self_tuning import (
    SIGMA,
    TAU_THETA_S,
    SelfTuningController,
    as_schedule,
    schedule_at,
)

SPEC = SignalSpec("beta_arv", "uV", 50.0)


def obs(x=None, name="beta_arv"):
    vals = np.array([] if x is None else [x], dtype=float)
    return Observation(0.0, 0.02, {name: vals}, {name: SPEC})


def run(ctrl, xs):
    ctrl.reset(0)
    out = []
    for x in xs:
        out.append((ctrl.act(obs(x)).amplitude, ctrl.last))
    return out


def test_theta_matches_the_closed_form():
    # constant x1 above a constant target: theta -> r/sigma along exp(-sigma t / tau)
    target, x1 = 0.1, 0.13
    r = (x1 - target) / target
    c = SelfTuningController.self_tuning(target, amplitude_range_mA=(0.0, 1e9))
    steps = run(c, [x1] * 400)
    eq = r / SIGMA
    for k, (mu, st) in enumerate(steps):
        t = k * 0.02
        want = eq * (1 - math.exp(-SIGMA * t / TAU_THETA_S))  # theta(0) = 0, continuous solution
        assert st.theta == pytest.approx(want, rel=1e-9, abs=1e-12)
        assert mu == pytest.approx(st.theta * x1)            # output uses the gain before the update
        assert st.theta_next == pytest.approx(eq * (1 - math.exp(-SIGMA * (t + 0.02) / TAU_THETA_S)))


def test_euler_integrator_follows_its_recursion():
    c = SelfTuningController.self_tuning(0.1, integrator="euler", theta0=2.0)
    steps = run(c, [0.2] * 5)
    th = 2.0
    for _, st in steps:
        assert st.theta == pytest.approx(th)
        th = th + 0.02 / TAU_THETA_S * (1.0 - SIGMA * th)


def test_half_wave_rectification_keeps_it_off_below_target():
    c = SelfTuningController.self_tuning(10.0)           # scenario 1's 10 uV target
    steps = run(c, [0.3] * 50)
    assert all(mu == 0 and st.theta == 0 for mu, st in steps)
    full = SelfTuningController.self_tuning(10.0, rectify="full-wave")
    assert run(full, [0.3] * 50)[-1][1].theta > 0


def test_theta_leaks_away_when_beta_drops_below_target():
    c = SelfTuningController.self_tuning(0.1, theta0=20.0)
    steps = run(c, [0.05] * 3)
    a = math.exp(-SIGMA * 0.02 / TAU_THETA_S)
    assert [st.theta for _, st in steps] == pytest.approx([20.0, 20.0 * a, 20.0 * a * a])


def test_proportional_mode_fixed_gain_clip_and_scale():
    c = SelfTuningController.proportional(10.0, 0.1, units="mV", to_uV=1000.0)
    steps = run(c, [1e-4, 2e-4, 5e-4])                   # 0.1, 0.2, 0.5 uV
    assert [mu for mu, _ in steps] == pytest.approx([1.0, 2.0, 3.0])  # 5.0 clipped to 3 mA
    assert steps[-1][1].mu_raw_mA == pytest.approx(5.0)
    assert all(st.theta == st.theta_next == 10.0 for _, st in steps)
    assert c.label == "p10"
    assert c.needs.signals[0].units == "mV"
    assert c.needs.stim_ranges[StimParam.AMPLITUDE] == (0.0, 3.0)


def test_dbs_off_always_sends_zero():
    c = SelfTuningController.dbs_off(0.1)
    assert all(mu == 0 for mu, _ in run(c, [5.0, 1.0, 0.0]))
    assert c.label == "off"


def test_target_schedule_switches_on_the_control_grid():
    sched = ((0.0, 10.0), (10.0, 0.2), (40.0, 0.05))
    c = SelfTuningController.self_tuning(sched)
    steps = run(c, [0.3] * 2001)
    assert steps[499][1].target_uV == 10.0 and steps[499][1].t_s == pytest.approx(9.98)
    assert steps[500][1].target_uV == 0.2                 # t = 10.00 starts the next segment
    assert steps[2000][1].target_uV == 0.05
    # float times sitting a hair below a boundary still count as on it
    assert schedule_at(((0.0, 1.0), (0.1, 2.0)), 5 * 0.02) == 2.0
    assert schedule_at(((0.0, 1.0), (0.3, 2.0)), 3 * 0.1) == 2.0


def test_missing_samples_hold_the_last_value():
    c = SelfTuningController.proportional(10.0, 0.1)
    steps = run(c, [None, 0.2, None])
    assert steps[0][0] == 0.0 and steps[0][1].x1 is None and steps[0][1].error is None
    assert steps[2][0] == pytest.approx(2.0) and steps[2][1].x1 == 0.2


def test_absolute_error_and_validation():
    c = SelfTuningController.self_tuning(0.1, error="absolute")
    _, st = run(c, [0.3])[0]
    assert st.error == pytest.approx(0.2)
    with pytest.raises(ValueError):
        SelfTuningController.self_tuning(0.0)              # relative error needs a target > 0
    with pytest.raises(ValueError):
        as_schedule(((1.0, 0.1),))                         # schedules start at 0
    with pytest.raises(ValueError):
        SelfTuningController.self_tuning(0.1, rectify="abs")


def test_describe_is_plain_data():
    import json

    d = SelfTuningController.self_tuning(((0.0, 10.0), (10.0, 0.2))).describe()
    assert json.loads(json.dumps(d))["target_uV"] == [[0.0, 10.0], [10.0, 0.2]]
