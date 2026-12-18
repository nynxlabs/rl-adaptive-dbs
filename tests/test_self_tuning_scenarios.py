"""The Fleming et al. 2020 scenario runner and measures, on the mock plant (a test double:
nothing here says anything about the paper's circuit)."""
import json

import numpy as np
import pytest

from adapters.scenarios.fleming2020_selftuning import (
    COLUMNS,
    S1,
    S2,
    S3,
    Scenario,
    ScenarioResult,
    delivered_mA,
    load_result,
    panel_series,
    run_scenario,
    run_table2,
    score,
)
from controllers.parkinsons.baselines.self_tuning import SelfTuningController
from plants.mock import MockConfig, MockPlant

MOCK = dict(signal="beta_power", units="a.u.", amplitude_units=None)


def factory(log=None):
    def make(drive):
        if log is not None:
            log.append(drive)
        return MockPlant(MockConfig(), seed=0)
    return make


def test_scenarios_are_the_papers():
    assert [S1.target_at(t) for t in (0, 9.99, 10, 39.99, 40, 70, 100, 129.98)] == \
        [10, 10, 0.2, 0.2, 0.05, 0.15, 10, 10]
    assert [S2.drive_at(t) for t in (0, 10, 40, 70, 100)] == ["low", "high", "low", "high", "low"]
    assert S2.target_at(55) == 0.1 and S1.drive_at(55) == "high" == S3.drive_at(55)
    assert [S3.impedance_at(t) for t in (0, 30, 80, 130, 140)] == pytest.approx([0.5, 0.5, 1.5, 2.5, 2.5])
    assert S1.impedance_at(100) == 0.5
    assert all(s.duration_s == 130 for s in (S1, S2, S3))
    sm = S3.scaled(0.1)
    assert sm.duration_s == pytest.approx(13) and sm.impedance_at(8) == pytest.approx(1.5)
    assert Scenario.from_dict(json.loads(json.dumps(S2.to_dict()))) == S2


def test_impedance_conversion():
    assert delivered_mA(2.0, 0.5) == 2.0
    assert delivered_mA(2.0, 2.5) == pytest.approx(0.4)          # voltage control: I = mu Z0 / Z
    assert delivered_mA(2.0, 2.5, mode="current") == 2.0


@pytest.mark.parametrize("mode", ["voltage", "current"])
def test_runner_applies_impedance_and_clips(mode):
    sc = Scenario("z", "z", target_uV=((0.0, 0.5),), drive=((0.0, "high"),),
                  impedance_kohm=((0.0, 0.25), (1.0, 0.25), (2.0, 2.5)), duration_s=2.0)
    ctrl = SelfTuningController.proportional(6.0, sc.target_uV, **MOCK)
    res = run_scenario(factory(), ctrl, sc, seed=1, impedance_mode=mode)
    mu, z, amp = res.column("mu_mA"), res.column("z_kohm"), res.column("delivered_mA")
    want = mu * (0.5 / z if mode == "voltage" else 1.0)
    assert np.allclose(amp, np.clip(want, 0, 5))                   # the mock plant takes 0-5
    if mode == "voltage":
        assert (want > 5).any() and amp.max() == 5.0               # Z below Z0 pushed past the range
    assert np.allclose(res.column("stim_amplitude"), amp)
    assert all(res.steps["stim_on"])                                # turned on for an on/off plant
    assert res.steps["theta"][0] == 6.0


def test_drive_schedule_reaches_the_factory_and_steps_are_logged():
    log = []
    sc = S2.scaled(0.02)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    res = run_scenario(factory(log), ctrl, sc, seed=0)
    assert log == [sc.drive] and log[0][1] == (pytest.approx(0.2), "high")
    assert res.complete and res.n_steps == round(sc.duration_s / 0.02)
    assert set(res.steps) == set(COLUMNS)
    th, nxt = res.column("theta"), res.column("theta_next")
    assert np.allclose(th[1:], nxt[:-1])                            # theta carried step to step
    assert res.steps["drive"][int(0.25 / 0.02)] == "high"
    assert res.steps["mu_mA"][0] == 0                               # theta(0) = 0


def test_controller_must_match_the_scenario():
    ctrl = SelfTuningController.self_tuning(0.3, **MOCK)
    with pytest.raises(ValueError, match="target schedule"):
        run_scenario(factory(), ctrl, S1, seed=0)


def hand_result(beta_uV, *, targets=None, amp=None, z=None, f=130.0, pw=0.06, period=0.02):
    n = len(beta_uV)
    sc = Scenario("h", "hand", target_uV=targets or ((0.0, 0.1),), drive=((0.0, "high"),),
                  duration_s=n * period)
    r = ScenarioResult("h", sc, 0, {"label": "x"}, {"control_period_s": period}, {})
    for k in range(n):
        row = dict.fromkeys(COLUMNS)
        row.update(t_s=k * period, t_end_s=(k + 1) * period, beta_end_uV=beta_uV[k],
                   z_kohm=(z or [0.5] * n)[k], stim_amplitude=(amp or [0.0] * n)[k],
                   stim_on=True, frequency_hz=f, pulse_width_ms=pw)
        for c in COLUMNS:
            r.steps[c].append(row[c])
    r.complete = True
    return r


def test_mse_variants_and_percent_of_dbs_off():
    r = hand_result([0.2, 0.05, None, 0.1])
    s = score(r)
    rel = np.array([1.0, -0.5, 0.0])
    ab = np.array([0.1, -0.05, 0.0])
    assert s["mse"]["relative_signed"] == pytest.approx(np.mean(rel ** 2))
    assert s["mse"]["relative_rectified"] == pytest.approx(np.mean(np.maximum(rel, 0) ** 2))
    assert s["mse"]["absolute_signed"] == pytest.approx(np.mean(ab ** 2))
    assert s["mse"]["absolute_rectified"] == pytest.approx(np.mean(np.maximum(ab, 0) ** 2))
    assert s["n_scored"] == 3 and s["n_steps"] == 4
    off = hand_result([0.3, 0.3, 0.3, 0.3])
    pct = score(r, dbs_off=off)["mse_pct"]
    assert pct["relative_signed"] == pytest.approx(100 * np.mean(rel ** 2) / 4.0)
    assert score(r, dbs_off={"relative_signed": 0.5, "relative_rectified": 0, "absolute_signed": 1,
                             "absolute_rectified": 1})["mse_pct"]["relative_signed"] == \
        pytest.approx(100 * np.mean(rel ** 2) / 0.5)


def test_relative_mse_uses_each_times_target():
    sched = ((0.0, 10.0), (0.04, 0.2))
    r = hand_result([0.3, 0.3, 0.3], targets=sched)                # t_end 0.02, 0.04, 0.06
    want = np.mean([((0.3 - 10) / 10) ** 2, ((0.3 - 0.2) / 0.2) ** 2, ((0.3 - 0.2) / 0.2) ** 2])
    assert score(r)["mse"]["relative_signed"] == pytest.approx(want)
    # rescoring against another scenario's targets (s1's DBS-off run reused for s3)
    other = Scenario("o", "o", target_uV=((0.0, 0.1),), drive=((0.0, "high"),), duration_s=0.06)
    assert score(r, scenario=other)["mse"]["relative_signed"] == pytest.approx(4.0)


def test_power_readings_match_table2_arithmetic():
    # P theta=26 in scenario 1: 28.2 uW at 0.5 kOhm = 0.2375 mA RMS, or ~2.69 mA pulses at 130 Hz x 60 us
    env = hand_result([0.1] * 4, amp=[0.2375] * 4)
    assert score(env)["power_uW"]["envelope"] == pytest.approx(28.2, rel=1e-3)
    pulse = hand_result([0.1] * 4, amp=[2.6889] * 4)
    assert score(pulse)["power_uW"]["pulse"] == pytest.approx(28.2, rel=1e-3)
    # Z(t) enters, and steps not delivering count as zero
    mixed = hand_result([0.1] * 2, amp=[1.0, 0.0], z=[2.0, 2.0])
    assert score(mixed)["power_uW"]["envelope"] == pytest.approx(2.0 * 1.0 * 1e3 / 2)


def test_save_progress_and_reuse(tmp_path):
    sc = S1.scaled(0.01)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    res = run_scenario(factory(), ctrl, sc, seed=3, out_dir=tmp_path, run_id="a")
    assert (tmp_path / "a.json").exists() and not (tmp_path / "a.jsonl").exists()
    text = (tmp_path / "a.json").read_text()
    json.loads(text)                                               # strict JSON: no NaN
    assert "NaN" not in text

    class NoRun(MockPlant):
        def step(self, duration_s, command):
            raise AssertionError("a finished run must be reused, not rerun")

    def boom(drive):
        return NoRun(MockConfig(), seed=0)
    again = run_scenario(boom, ctrl, sc, seed=3, out_dir=tmp_path, run_id="a")
    assert again.steps == res.steps and again.complete
    assert score(again)["mse"] == pytest.approx(score(res)["mse"])
    other = SelfTuningController.self_tuning(sc.target_uV, sigma=0.01, **MOCK)
    with pytest.raises(ValueError, match="other settings"):
        run_scenario(factory(), other, sc, seed=3, out_dir=tmp_path, run_id="a")


class VersionedPlant(MockPlant):
    version = "a"

    @property
    def identity(self):
        return {"model": self.version}


def test_reuse_refuses_another_plant_version(tmp_path):
    sc = S1.scaled(0.01)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    run_scenario(lambda d: VersionedPlant(MockConfig(), seed=0), ctrl, sc, seed=0, out_dir=tmp_path, run_id="v")
    assert run_scenario(lambda d: VersionedPlant(MockConfig(), seed=0), ctrl, sc, seed=0,
                        out_dir=tmp_path, run_id="v").complete

    class Newer(VersionedPlant):
        version = "b"
    with pytest.raises(ValueError, match="another plant version"):
        run_scenario(lambda d: Newer(MockConfig(), seed=0), ctrl, sc, seed=0, out_dir=tmp_path, run_id="v")
    with pytest.raises(ValueError, match="another plant version"):
        run_scenario(lambda d: Newer(MockConfig(), seed=0), ctrl, sc, seed=0, out_dir=tmp_path, run_id="v",
                     load_only=True)


def test_reuse_takes_an_earlier_version_the_plant_vouches_for(tmp_path):
    sc = S1.scaled(0.01)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    first = run_scenario(lambda d: VersionedPlant(MockConfig(), seed=0), ctrl, sc, seed=0,
                         out_dir=tmp_path, run_id="v")

    class Vouches(VersionedPlant):
        version = "b"

        def accepts_identity(self, old):
            return old == {"model": "a"}

    class Other(Vouches):
        version = "c"

        def accepts_identity(self, old):
            return False
    again = run_scenario(lambda d: Vouches(MockConfig(), seed=0), ctrl, sc, seed=0, out_dir=tmp_path,
                         run_id="v", load_only=True)
    assert again.complete and again.steps == first.steps
    with pytest.raises(ValueError, match="another plant version"):
        run_scenario(lambda d: Other(MockConfig(), seed=0), ctrl, sc, seed=0, out_dir=tmp_path, run_id="v",
                     load_only=True)


def test_load_only_never_runs_and_checks_settings(tmp_path):
    sc = S1.scaled(0.01)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    assert run_scenario(factory(), ctrl, sc, seed=0, out_dir=tmp_path, run_id="x", load_only=True) is None
    assert not (tmp_path / "x.jsonl").exists()
    run_scenario(factory(), ctrl, sc, seed=0, out_dir=tmp_path, run_id="x")
    assert run_scenario(None, ctrl, sc, seed=0, out_dir=tmp_path, run_id="x", load_only=True).complete
    other = SelfTuningController.self_tuning(sc.target_uV, sigma=0.01, **MOCK)
    with pytest.raises(ValueError, match="other settings"):
        run_scenario(None, other, sc, seed=0, out_dir=tmp_path, run_id="x", load_only=True)


def test_partial_runs_load_and_block_until_restart(tmp_path):
    sc = S2.scaled(0.01)
    ctrl = SelfTuningController.self_tuning(sc.target_uV, **MOCK)
    full = run_scenario(factory(), ctrl, sc, seed=0)
    # fake a run killed after 3 steps, with the 4th line cut off
    header = {k: v for k, v in full.to_dict().items() if k not in ("steps", "summary")}
    lines = [json.dumps({**header, "kind": "header", "complete": False})]
    for k in range(3):
        lines.append(json.dumps({"kind": "step", "k": k, "row": {c: full.steps[c][k] for c in COLUMNS}}))
    (tmp_path / "b.jsonl").write_text("\n".join(lines) + '\n{"kind": "st')
    part = load_result(tmp_path / "b")
    assert not part.complete and part.n_steps == 3 and part.steps["theta"] == full.steps["theta"][:3]
    assert score(part)["n_steps"] == 3
    with pytest.raises(RuntimeError, match="restart"):
        run_scenario(factory(), ctrl, sc, seed=0, out_dir=tmp_path, run_id="b")
    res = run_scenario(factory(), ctrl, sc, seed=0, out_dir=tmp_path, run_id="b", restart=True)
    assert res.complete and (tmp_path / "b.jsonl.stale-0").exists()
    assert res.steps == full.steps                                 # same seed, same run


def test_selftuning_beats_dbs_off_on_a_reachable_target():
    # wiring check on the toy plant: beta_power ~1 a.u. off; 0.7 is reachable inside 0-3 "mA"
    sc = Scenario("t", "toy", target_uV=((0.0, 0.7),), drive=((0.0, "high"),), duration_s=20.0)
    st = run_scenario(factory(), SelfTuningController.self_tuning(sc.target_uV, **MOCK), sc, seed=0)
    off = run_scenario(factory(), SelfTuningController.dbs_off(sc.target_uV, **MOCK), sc, seed=0)
    s = score(st, dbs_off=off)
    assert s["mse_pct"]["relative_signed"] < 50
    assert score(off)["power_uW"]["pulse"] == 0
    assert s["power_uW"]["pulse"] > 0 and st.column("theta")[-1] > 0


def test_table2_series_from_runs(tmp_path):
    cfg = {"scenarios": ["s1"], "controllers": {"s1": ["off", "self_tuning", "p10"]},
           "dbs_off_from": {}, "time_scale": 0.01, "run_dir": str(tmp_path), "to_uV": 1.0,
           "signal": "beta_power", "signal_units": "a.u.", "amplitude_units": None}
    series = run_table2(cfg, 0, factory())
    assert series["s1_mse_pct"]["x"] == ["self_tuning", "p10"]
    assert all(v is not None and v > 0 for v in series["s1_mse_pct"]["y"])
    assert series["runs"] == {"x": ["s1.off", "s1.self_tuning", "s1.p10"], "y": [1.0, 1.0, 1.0], "kind": "table"}
    assert series["s1_power_uW"] == {**series["s1_power_pulse_uW"]}
    # a second call only loads; with run_missing off and no runs, NaN (None) and 0 in `runs`
    assert run_table2({**cfg, "run_missing": False}, 0)["s1_mse_pct"] == series["s1_mse_pct"]
    empty = run_table2({**cfg, "run_dir": str(tmp_path / "none"), "run_missing": False}, 0)
    assert empty["s1_mse_pct"]["y"] == [None, None] and empty["runs"]["y"] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="to_uV"):
        run_table2({**cfg, "to_uV": None}, 0, factory())


def test_dbs_off_reuse_across_scenarios():
    # s3's MSE % against s1's DBS-off run, rescored with s3's target
    off = hand_result([0.3, 0.3], targets=((0.0, 10.0),))
    st = hand_result([0.12, 0.08])
    s3 = Scenario("s3", "s3", target_uV=((0.0, 0.1),), drive=((0.0, "high"),), duration_s=0.04)
    out = panel_series({"s3": {"self_tuning": st}}, {"s3": off}, scenarios={"s3": s3})
    want = 100 * np.mean([0.2 ** 2, 0.2 ** 2]) / 4.0
    assert out["s3_mse_pct"]["y"] == [pytest.approx(want)]
