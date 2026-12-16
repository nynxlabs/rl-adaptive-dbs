"""Checkpoint and resume of the Fleming et al. 2020 scenario runner, on the mock plant (a test
double: nothing here says anything about the paper's circuit). A run that stops resumes from its
newest checkpoint and ends exactly like a run that never stopped."""
import re

import pytest

from adapters.scenarios.fleming2020_selftuning import S1, load_result, run_scenario
from controllers.parkinsons.baselines.self_tuning import SelfTuningController
from pawtrace.checkpoint import Checkpoints
from plants.mock import MockConfig, MockPlant

MOCK = dict(signal="beta_power", units="a.u.", amplitude_units=None)
SC = S1.scaled(0.01)     # 1.3 s: 65 control steps of 20 ms
EVERY = 5                # checkpoints after steps 4, 9, 14, ...
CRASH_AT = 12            # the progress hook raises here, after the checkpoint after step 9


class Crash(Exception):
    pass


def factory(drive):
    return MockPlant(MockConfig(), seed=0)


def ctrl(**kw):
    return SelfTuningController.self_tuning(SC.target_uV, **{**MOCK, **kw})


def store(root):
    """A new store object on the same folder, as a new process would open it."""
    return Checkpoints(root, every_steps=EVERY, every_s=None)


def crash_at(step):
    def progress(k, n, row):
        if k == step:
            raise Crash(f"stopped at step {k}")
    return progress


def checkpoint_dirs(root):
    """Committed checkpoints and saves in progress left under a store."""
    if not root.exists():
        return []
    return sorted((p for p in root.rglob("*") if re.match(r"^\d{4,}-k\d+$", p.name) or p.name.startswith(".staging-")),
                  key=lambda p: p.name)


def stopped(tmp_path, out_name="crash", ck_name="crash-ck"):
    """A run stopped at step 12: its progress file and the checkpoint after step 9 are left."""
    out, ck = tmp_path / out_name, tmp_path / ck_name
    with pytest.raises(Crash):
        run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck),
                     progress=crash_at(CRASH_AT))
    assert (out / "run.jsonl").exists() and not (out / "run.json").exists()
    assert [p.name for p in checkpoint_dirs(ck) if p.name[0].isdigit()] == ["0001-k4", "0002-k9"]
    return out, ck


@pytest.fixture
def straight(tmp_path):
    """The run that never stopped, in its own folders."""
    return run_scenario(factory, ctrl(), SC, seed=0, out_dir=tmp_path / "straight", run_id="run",
                        checkpoints=store(tmp_path / "straight-ck"))


def test_crashed_run_resumes_from_its_newest_checkpoint(tmp_path, straight):
    out, ck = stopped(tmp_path)
    res = run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck))
    assert res.complete
    assert res.meta["checkpoints"]["resumed_from"][0]["step"] == 9
    assert res.steps == straight.steps
    assert load_result(out / "run.json").steps == straight.steps
    assert (out / "run.json").exists() and not (out / "run.jsonl").exists()
    assert checkpoint_dirs(ck) == []


def test_restart_after_a_crash_starts_over_and_matches_the_straight_run(tmp_path, straight):
    out, ck = stopped(tmp_path)
    res = run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck),
                       restart=True)
    assert res.complete and res.meta["checkpoints"]["resumed_from"] == []
    assert res.steps == straight.steps
    assert (out / "run.jsonl.stale-0").exists() and (out / "run.json").exists()
    assert checkpoint_dirs(ck) == []


def test_changed_settings_refuse_the_checkpoint_until_restart(tmp_path):
    out, ck = stopped(tmp_path)
    other = ctrl(tau_theta_s=0.2)              # the default is 0.1 s
    assert other.describe() != ctrl().describe()
    with pytest.raises(RuntimeError, match="restart=True"):
        run_scenario(factory, other, SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck))
    assert (out / "run.jsonl").exists() and not (out / "run.json").exists()
    assert [p.name for p in checkpoint_dirs(ck) if p.name[0].isdigit()] == ["0001-k4", "0002-k9"]


def test_without_checkpoints_a_leftover_progress_file_still_blocks(tmp_path, straight):
    out = tmp_path / "plain"
    with pytest.raises(Crash):
        run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", progress=crash_at(CRASH_AT))
    assert (out / "run.jsonl").exists()
    with pytest.raises(RuntimeError, match="without a finished run"):
        run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run")
    res = run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", restart=True)
    assert "checkpoints" not in res.meta
    assert res.complete and res.steps == straight.steps
    assert (out / "run.jsonl.stale-0").exists() and not (out / "run.jsonl").exists()


class FlakyMock(MockPlant):
    """The mock plant, whose first checkpoint save fails as a full disk would."""
    failed = False

    def save_checkpoint(self, path):
        if not FlakyMock.failed:
            FlakyMock.failed = True
            raise OSError("no space left on device")
        return super().save_checkpoint(path)


def test_a_checkpoint_that_cant_be_written_is_skipped_and_the_run_goes_on(tmp_path):
    FlakyMock.failed = False
    with pytest.warns(UserWarning, match="not saved"):
        res = run_scenario(lambda drive: FlakyMock(MockConfig(), seed=0), ctrl(), SC, seed=0,
                           out_dir=tmp_path / "out", run_id="run", checkpoints=store(tmp_path / "ck"))
    straight = run_scenario(factory, ctrl(), SC, seed=0, out_dir=tmp_path / "out2", run_id="run")
    assert res.complete and res.steps == straight.steps
    assert [e["k"] for e in res.meta["checkpoint_errors"]] == [EVERY - 1]
    assert not checkpoint_dirs(tmp_path / "ck")


def test_leftover_checkpoints_of_a_finished_run_are_deleted(tmp_path):
    out, ck = tmp_path / "out", tmp_path / "ck"
    run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck))
    lane = store(ck).lane("run", key=1)   # as if the process died between saving the run and cleaning up
    with lane.save(3) as d:
        (d / "x").write_text("x")
    lane.close()
    assert checkpoint_dirs(ck)
    res = run_scenario(factory, ctrl(), SC, seed=0, out_dir=out, run_id="run", checkpoints=store(ck), reuse=True)
    assert res.complete and not checkpoint_dirs(ck)


class NoCheckpointsMock(MockPlant):
    """A plant that says at start it can't save checkpoints (a model built without the accessors)."""
    checkpoint_problem = "no accessors: re-run install.sh"


def test_a_plant_that_cant_checkpoint_stops_the_run_at_the_start(tmp_path):
    with pytest.raises(RuntimeError, match="no accessors"):
        run_scenario(lambda drive: NoCheckpointsMock(MockConfig(), seed=0), ctrl(), SC, seed=0,
                     out_dir=tmp_path / "out", run_id="run", checkpoints=store(tmp_path / "ck"))
    res = run_scenario(lambda drive: NoCheckpointsMock(MockConfig(), seed=0), ctrl(), SC, seed=0,
                       out_dir=tmp_path / "out2", run_id="run")   # without checkpoints it runs
    assert res.complete
