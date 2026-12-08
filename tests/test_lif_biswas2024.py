"""The Biswas & An 2024 LIF controllers (on-off and dual) on synthetic beta ARV samples.

Units: the controller reads the ARV in plant units and scales it with `to_uV`; these tests use
`to_uV=1.0`, so the values below are uV. Amplitudes are mA.
"""
import numpy as np
import pytest

from adapters.interface import Observation, SignalSpec, StimCommand
from controllers.parkinsons.neuromorphic.lif import LifController, LifStep

SIG = "beta_arv"
DT = 0.02          # control period (s)
TAU = 5.0          # tau_m (s)
R = 0.5            # Ohm
I_MA = 5.0         # mA
UPPER = 0.104      # uV
LOWER = 0.05207    # uV


def obs(v=None, signal=SIG, units="uV"):
    """One control period's observation; `v=None` means no sample in the period."""
    vals = np.array([] if v is None else [v], dtype=float)
    return Observation(0.0, DT, {signal: vals}, {signal: SignalSpec(signal, units, 50.0)})


def dv_dt(arv, threshold):
    """Eq. (1) with the printed numbers (uV, Ohm mA, tau in s)."""
    return (-(arv - threshold) + R * I_MA) / TAU


def rise_per_call(arv):
    """On-off, rate law: the increment of one call above the target."""
    return DT * (dv_dt(arv, UPPER) / R)


def fall_per_call(arv, threshold=LOWER):
    """Dual, rate law: the decrement of one call below the lower target (magnitude)."""
    return DT * abs(dv_dt(arv, threshold)) / R


# ---------------------------------------------------------------- on-off, rate law


def test_on_off_rises_by_eq1_increment_above_target():
    c = LifController.on_off()
    cmd = c.act(obs(0.2))
    expected = DT * ((-(0.2 - 0.104) + 2.5) / 5) / 0.5
    assert isinstance(cmd, StimCommand)
    assert cmd.amplitude == pytest.approx(expected, rel=1e-12)
    assert cmd.amplitude == pytest.approx(0.019232, rel=1e-6)


def test_on_off_each_call_adds_the_same_increment_while_arv_is_high():
    c = LifController.on_off()
    amps = [c.act(obs(0.2)).amplitude for _ in range(10)]
    steps = np.diff([0.0, *amps])
    assert steps == pytest.approx([rise_per_call(0.2)] * 10, rel=1e-12)


def test_on_off_never_falls_far_above_target():
    # Eq. (1) turns negative once the ARV exceeds the target by more than R*I (2.5 uV); the
    # paper says "increments", so the rate is floored at 0 there and the amplitude holds.
    c = LifController.on_off(amp_start_mA=1.0)
    assert dv_dt(10.0, UPPER) < 0
    assert c.act(obs(10.0)).amplitude == pytest.approx(1.0)


@pytest.mark.parametrize("amp_start", [0.0, 1.0])
def test_on_off_holds_amplitude_below_target(amp_start):
    c = LifController.on_off(amp_start_mA=amp_start)
    amps = [c.act(obs(0.05)).amplitude for _ in range(20)]
    assert amps == pytest.approx([amp_start] * 20)
    assert c.last.fired == 0


def test_on_off_arv_exactly_at_target_holds():
    c = LifController.on_off(amp_start_mA=1.0)
    amps = [c.act(obs(UPPER)).amplitude for _ in range(5)]
    assert amps == pytest.approx([1.0] * 5)
    assert c.last.fired == 0


def test_on_off_amplitude_capped_at_3_and_never_decreases_on_random_arv():
    rng = np.random.default_rng(20241)
    c = LifController.on_off()
    arvs = rng.uniform(0.0, 0.5, size=2000)
    amps = np.array([c.act(obs(v)).amplitude for v in arvs])
    assert amps.max() <= 3.0 + 1e-12
    assert amps.min() >= 0.0
    assert np.all(np.diff(amps) >= -1e-12)
    assert amps.max() == pytest.approx(3.0)  # the high-ARV draws do reach the cap


def test_on_off_constant_high_arv_saturates_at_3_mA():
    c = LifController.on_off()
    amps = [c.act(obs(0.5)).amplitude for _ in range(1000)]
    assert max(amps) == pytest.approx(3.0)
    assert min(np.diff(amps)) >= -1e-12


# ---------------------------------------------------------------- dual, ramp


def test_dual_ramp_rises_above_upper_target():
    c = LifController.dual(amp_start_mA=1.0)
    cmd = c.act(obs(0.2))
    assert cmd.amplitude == pytest.approx(1.0 + rise_per_call(0.2), rel=1e-12)
    assert c.last.fired == 1


def test_dual_ramp_falls_by_lower_target_magnitude_below_lower():
    c = LifController.dual(amp_start_mA=2.0)
    cmd = c.act(obs(0.01))
    assert cmd.amplitude == pytest.approx(2.0 - fall_per_call(0.01), rel=1e-12)
    assert c.last.fired == -1
    assert c.last.dv_dt == pytest.approx(dv_dt(0.01, LOWER))


def test_dual_ramp_falls_repeatedly_by_the_same_amount():
    c = LifController.dual(amp_start_mA=2.0)
    amps = [c.act(obs(0.01)).amplitude for _ in range(5)]
    steps = np.diff([2.0, *amps])
    assert steps == pytest.approx([-fall_per_call(0.01)] * 5, rel=1e-12)


def test_dual_ramp_holds_between_the_two_targets():
    c = LifController.dual(amp_start_mA=1.5)
    amps = [c.act(obs(0.08)).amplitude for _ in range(10)]
    assert amps == pytest.approx([1.5] * 10)
    assert c.last.fired == 0


def test_dual_ramp_never_goes_below_zero():
    c = LifController.dual(amp_start_mA=0.001)
    amps = [c.act(obs(0.0)).amplitude for _ in range(10)]
    assert min(amps) == 0.0
    assert amps[-1] == 0.0


def test_dual_random_arv_stays_within_range():
    rng = np.random.default_rng(7)
    c = LifController.dual()
    amps = np.array([c.act(obs(v)).amplitude for v in rng.uniform(0.0, 0.3, size=2000)])
    assert amps.min() >= 0.0
    assert amps.max() <= 3.0 + 1e-12


# ---------------------------------------------------------------- dual, reset


def test_dual_reset_drops_to_zero_at_once_below_lower_target():
    c = LifController.dual(amp_start_mA=2.0, decrease="reset")
    cmd = c.act(obs(0.01))
    assert cmd.amplitude == 0.0
    assert c.amp == 0.0
    assert c.last.fired == -1
    assert c.last.mu_raw_mA == 0.0


def test_dual_reset_still_holds_between_targets_and_rises_above_upper():
    c = LifController.dual(amp_start_mA=2.0, decrease="reset")
    assert c.act(obs(0.08)).amplitude == pytest.approx(2.0)
    assert c.act(obs(0.2)).amplitude == pytest.approx(2.0 + rise_per_call(0.2), rel=1e-12)


# ---------------------------------------------------------------- level law


def test_level_law_sets_amplitude_to_eq1_over_r_while_firing():
    c = LifController.on_off(law="level")
    cmd = c.act(obs(0.2))
    expected = dv_dt(0.2, UPPER) / R
    assert expected == pytest.approx(0.9616, rel=1e-4)  # the brief's "about 0.98 mA" is 0.96 here
    assert cmd.amplitude == pytest.approx(expected, rel=1e-12)


def test_level_law_does_not_accumulate_and_holds_when_arv_drops():
    c = LifController.on_off(law="level")
    first = c.act(obs(0.2)).amplitude
    again = c.act(obs(0.2)).amplitude
    held = c.act(obs(0.05)).amplitude
    assert again == pytest.approx(first, rel=1e-12)
    assert held == pytest.approx(first, rel=1e-12)
    assert c.last.fired == 0


# ---------------------------------------------------------------- constructor refusals


def test_dual_without_lower_target_is_refused():
    with pytest.raises(ValueError):
        LifController("dual", upper_uV=UPPER)


def test_dual_with_lower_above_upper_is_refused():
    with pytest.raises(ValueError):
        LifController.dual(upper_uV=0.1, lower_uV=0.2)


@pytest.mark.parametrize("amp_start", [-0.1, 3.5])
def test_amp_start_outside_range_is_refused(amp_start):
    with pytest.raises(ValueError):
        LifController.on_off(amp_start_mA=amp_start)


def test_unknown_law_decrease_and_kind_are_refused():
    with pytest.raises(ValueError):
        LifController.on_off(law="fancy")
    with pytest.raises(ValueError):
        LifController.dual(decrease="soft")
    with pytest.raises(ValueError):
        LifController("triple", upper_uV=UPPER)


def test_on_off_with_a_lower_target_is_refused():
    with pytest.raises(ValueError):
        LifController("on_off", upper_uV=UPPER, lower_uV=LOWER)


# ---------------------------------------------------------------- reset and the last step


def test_reset_returns_amplitude_to_start_and_clears_last():
    c = LifController.on_off(amp_start_mA=0.5)
    c.act(obs(0.2))
    assert c.amp > 0.5
    assert c.last is not None
    c.reset(0)
    assert c.amp == pytest.approx(0.5)
    assert c.last is None


def test_last_step_records_fired_flags_and_the_arv():
    c = LifController.dual(amp_start_mA=1.0)
    c.act(obs(0.2))
    up = c.last
    assert isinstance(up, LifStep)
    assert up.fired == 1
    assert up.x1_uV == pytest.approx(0.2)
    assert up.target_uV == UPPER
    assert up.error == pytest.approx((0.2 - UPPER) / UPPER)
    c.act(obs(0.08))
    assert c.last.fired == 0
    c.act(obs(0.01))
    assert c.last.fired == -1
    assert c.last.mu_mA == c.amp


def test_scaling_to_uV_is_applied_before_thresholds():
    c = LifController.on_off(to_uV=1000.0)
    cmd = c.act(obs(0.0002, units="mV"))  # 0.2 uV in mV
    assert cmd.amplitude == pytest.approx(rise_per_call(0.2), rel=1e-12)


# ---------------------------------------------------------------- no beta sample yet


def test_no_sample_holds_amp_start_without_raising():
    c = LifController.dual(amp_start_mA=0.7)
    cmd = c.act(obs(None))
    assert cmd.amplitude == pytest.approx(0.7)
    assert c.last.x1 is None
    assert c.last.fired == 0


def test_observation_with_no_beta_samples_holds_amp_start():
    # The adapter always passes the signal, possibly with no samples in the period.
    c = LifController.on_off(amp_start_mA=0.7)
    cmd = c.act(Observation(0.0, DT, {"beta_arv": np.array([])}, {}))
    assert cmd.amplitude == pytest.approx(0.7)
