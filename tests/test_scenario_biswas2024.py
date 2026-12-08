"""The Biswas & An 2024 controller comparison: suppression efficiency, controller factory, and the
run_comparison wiring on a tiny fake plant (a test double; nothing here is the paper's circuit)."""
import math

import numpy as np
import pytest

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalSpec,
    StepResult,
    StimCommandError,
    StimLimits,
    StimState,
)
from adapters.scenarios.biswas2024 import (
    ConstantAmplitude,
    make_controller,
    run_comparison,
    suppression_efficiency,
)
from controllers.parkinsons.neuromorphic.lif import LifController

SIG = "beta_arv"
PERIOD = 0.02


def obs(v=0.1):
    return Observation(0.0, PERIOD, {SIG: np.array([v])}, {SIG: SignalSpec(SIG, "uV", 50.0)})


# ---------------------------------------------------------------- suppression efficiency


def test_printed_numerator_is_remaining_beta_over_power():
    # rel = (b_off - b_c) / b_off = [0.5, 0.5, 0.25]; mean = 5/12
    beta_off = np.array([1.0, 2.0, 4.0])
    beta_c = np.array([0.5, 1.0, 3.0])
    s = (0.5 + 0.5 + 0.25) / 3
    got = suppression_efficiency(beta_c, beta_off, 4.0, numerator="printed")
    assert got == pytest.approx(100.0 * (1.0 - s) / 4.0, rel=1e-12)
    assert got == pytest.approx(14.583333, rel=1e-5)


def test_suppression_numerator_is_the_mean_suppression_over_power():
    beta_off = np.array([1.0, 2.0, 4.0])
    beta_c = np.array([0.5, 1.0, 3.0])
    got = suppression_efficiency(beta_c, beta_off, 4.0, numerator="suppression")
    assert got == pytest.approx(10.416667, rel=1e-5)


def test_the_two_numerators_are_complementary():
    beta_off = np.array([1.0, 2.0, 4.0])
    beta_c = np.array([0.5, 1.0, 3.0])
    p = suppression_efficiency(beta_c, beta_off, 2.0, numerator="printed")
    s = suppression_efficiency(beta_c, beta_off, 2.0, numerator="suppression")
    assert p + s == pytest.approx(100.0 / 2.0, rel=1e-12)


def test_zero_and_nan_reference_entries_are_skipped():
    beta_off = np.array([1.0, 0.0, np.nan, 2.0])
    beta_c = np.array([0.5, 7.0, 3.0, 0.0])
    # kept steps 0 and 3: rel = [0.5, 1.0], mean 0.75
    assert suppression_efficiency(beta_c, beta_off, 1.0, numerator="suppression") == pytest.approx(75.0)
    assert suppression_efficiency(beta_c, beta_off, 1.0, numerator="printed") == pytest.approx(25.0)


def test_nan_controlled_entries_are_skipped():
    beta_off = np.array([1.0, 2.0])
    beta_c = np.array([0.5, np.nan])
    assert suppression_efficiency(beta_c, beta_off, 1.0, numerator="suppression") == pytest.approx(50.0)


@pytest.mark.parametrize("power", [0.0, -1.0, math.nan])
def test_non_positive_power_gives_nan(power):
    beta = np.array([1.0, 2.0])
    assert math.isnan(suppression_efficiency(beta, beta * 0.5, power))


def test_unknown_numerator_is_refused():
    beta = np.array([1.0])
    with pytest.raises(ValueError):
        suppression_efficiency(beta, beta, 1.0, numerator="other")


# ---------------------------------------------------------------- make_controller


CFG = {"to_uV": 1.0}


def test_off_and_open_loop_are_constant_amplitude_controllers():
    off = make_controller("off", CFG)
    ol = make_controller("open_loop", CFG)
    assert isinstance(off, ConstantAmplitude) and isinstance(ol, ConstantAmplitude)
    assert off.act(obs()).amplitude == 0.0
    assert ol.act(obs()).amplitude == 2.5
    assert off.label == "off" and ol.label == "open_loop"


def test_onoff_and_dual_labels_build_lif_controllers():
    on = make_controller("onoff_lif", CFG)
    du = make_controller("dual_lif", CFG)
    assert isinstance(on, LifController) and on.kind == "on_off" and on.label == "onoff_lif"
    assert isinstance(du, LifController) and du.kind == "dual" and du.label == "dual_lif"
    assert du.upper_uV == pytest.approx(0.104)
    assert du.lower_uV == pytest.approx(0.05207)
    assert on.upper_uV == pytest.approx(0.104)


def test_variant_overrides_the_base_controller_setting():
    cfg = {"to_uV": 1.0, "variants": {"dual_lif_reset": {"base": "dual_lif", "decrease": "reset"}}}
    v = make_controller("dual_lif_reset", cfg)
    assert isinstance(v, LifController)
    assert v.kind == "dual" and v.decrease == "reset" and v.label == "dual_lif_reset"


def test_unknown_label_is_refused():
    with pytest.raises(ValueError):
        make_controller("bogus", CFG)


def test_unknown_variant_setting_is_refused():
    cfg = {"to_uV": 1.0, "variants": {"x": {"base": "dual_lif", "gain": 2.0}}}
    with pytest.raises(ValueError):
        make_controller("x", cfg)


def test_variant_without_a_base_is_refused():
    cfg = {"to_uV": 1.0, "variants": {"x": {"decrease": "reset"}}}
    with pytest.raises(ValueError):
        make_controller("x", cfg)


def test_missing_to_uv_is_refused_for_every_label():
    for label in ("off", "open_loop", "onoff_lif", "dual_lif"):
        with pytest.raises(ValueError):
            make_controller(label, {})


# ---------------------------------------------------------------- run_comparison wiring


class FakePlant:
    """A Plant with one beta ARV in mV at 50 Hz that falls with the amplitude in force:
    3e-4 mV * exp(-amp), plus seeded noise. Counts its steps in a shared dict."""

    _caps = PlantCapabilities(
        stim=StimLimits(amplitude=(0.0, 3.0), amplitude_units="mA"),
        signals=(SignalSpec(SIG, "mV", 50.0),),
        min_step_s=0.02,
        initial_stim=StimState(frequency_hz=130.0, amplitude=0.0, pulse_width_ms=0.06, on=True),
    )

    def __init__(self, seed: int, counter: dict):
        self.seed = seed
        self.counter = counter
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.stim = self._caps.initial_stim
        self.t = 0.0
        return Observation(0.0, 0.0, {SIG: np.array([], dtype=float)}, {SIG: self._caps.signal(SIG)})

    def step(self, duration_s: float, command) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        self.stim = self.stim.apply(command)
        self.counter["steps"] += 1
        t0, self.t = self.t, self.t + duration_s
        n = int(round(duration_s / PERIOD))
        beta = 3e-4 * math.exp(-self.stim.amplitude) + 1e-7 * self.rng.standard_normal(n)
        o = Observation(t0, self.t, {SIG: beta}, {SIG: self._caps.signal(SIG)})
        return StepResult(observation=o, pulses=Pulses.empty(), stim=self.stim)


def test_run_comparison_wires_the_runner_and_reuses_saved_runs(tmp_path):
    counter = {"steps": 0}

    def factory(drive):
        return FakePlant(seed=0, counter=counter)

    config = {"to_uV": 1000, "duration_s": 1.0, "run_dir": str(tmp_path),
              "controllers": ["onoff_lif", "dual_lif"], "run_missing": True}

    # scoring only loads by default: with no saved runs every run is missing and nothing runs
    empty = run_comparison({**config, "run_missing": False}, seed=3, plant_factory=factory)
    assert empty["runs"]["y"] == [0.0] * 4 and counter["steps"] == 0

    series = run_comparison(config, seed=3, plant_factory=factory)

    labels = series["runs"]["x"]
    assert labels == ["off", "open_loop", "onoff_lif", "dual_lif"]
    assert series["runs"]["y"] == [1.0] * 4
    assert series["power_pct"]["y"][labels.index("open_loop")] == pytest.approx(100.0)
    assert series["mse_pct"]["y"][labels.index("off")] == pytest.approx(100.0)
    assert series["amp_decreases"]["y"][labels.index("onoff_lif")] == 0
    # the open-loop run is 2.5 mA throughout
    assert series["amp_mean_mA"]["y"][labels.index("open_loop")] == pytest.approx(2.5)
    # 4 runs of 50 control periods
    assert counter["steps"] == 4 * 50

    saved = sorted(p.name for p in tmp_path.glob("*.json"))
    assert len(saved) == 4
    assert not list(tmp_path.glob("*.jsonl"))

    again = run_comparison(config, seed=3, plant_factory=factory)
    assert counter["steps"] == 4 * 50  # loaded, not rerun
    for key in ("runs", "power_pct", "mse_pct", "amp_mean_mA", "amp_decreases", "beta_mean_uV"):
        np.testing.assert_array_equal(np.asarray(again[key]["y"], dtype=float),
                                      np.asarray(series[key]["y"], dtype=float))
