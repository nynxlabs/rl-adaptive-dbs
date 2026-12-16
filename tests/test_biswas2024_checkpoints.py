"""Checkpoint and resume of the Biswas & An 2024 controllers through the scenario runner, on the
mock plant (a test double: nothing here says anything about the paper's circuit). A stopped run
resumes from its newest checkpoint and ends exactly like a run that never stopped."""
from dataclasses import replace

import pytest

from adapters.scenarios.biswas2024 import ConstantAmplitude, checkpoint_store
from adapters.scenarios.fleming2020_selftuning import S1, run_scenario
from controllers.parkinsons.neuromorphic.lif import LifController
from pawtrace.checkpoint import Checkpoints
from plants.mock import MockConfig, MockPlant

SC = S1.scaled(0.01)     # 65 control steps of 20 ms
MOCK = dict(signal="beta_power", units="a.u.", amplitude_units=None)


class Crash(Exception):
    pass


def open_loop(mA, label):
    """The paper's open-loop reference with the mock plant's unitless amplitude."""
    c = ConstantAmplitude(mA, label=label, signal="beta_power", units="a.u.")
    c.needs = replace(c.needs, amplitude_units=None)
    return c


def factory(drive):
    return MockPlant(MockConfig(), seed=0)


def store(root):
    return Checkpoints(root, every_steps=5, every_s=None)


def crash_at(step):
    def progress(k, n, row):
        if k == step:
            raise Crash(f"stopped at step {k}")
    return progress


@pytest.fixture(scope="module")
def beta_mid(tmp_path_factory):
    """A threshold inside the mock's beta range, so the LIF controllers fire and rest."""
    off = run_scenario(factory, open_loop(0.0, "off"), SC, seed=0,
                       out_dir=tmp_path_factory.mktemp("off"), run_id="off")
    b = sorted(x for x in off.steps["beta_end"] if x is not None)
    return b[len(b) // 2]


def controllers(beta_mid):
    lif = dict(tau_m_s=0.05, r_ohm=0.5, i_mA=beta_mid, **MOCK)   # R I of the order of the beta excursions
    return {
        "open_loop": lambda: open_loop(1.5, "open_loop"),
        "onoff_lif": lambda: LifController.on_off(beta_mid, **lif),
        "dual_lif": lambda: LifController.dual(beta_mid, beta_mid * 0.8, **lif),
    }


@pytest.mark.parametrize("label", ["open_loop", "onoff_lif", "dual_lif"])
def test_a_stopped_run_resumes_and_matches_the_straight_run(tmp_path, beta_mid, label):
    make = controllers(beta_mid)[label]
    straight = run_scenario(factory, make(), SC, seed=0, out_dir=tmp_path / "straight", run_id="run",
                            checkpoints=store(tmp_path / "straight-ck"))
    with pytest.raises(Crash):
        run_scenario(factory, make(), SC, seed=0, out_dir=tmp_path / "crash", run_id="run",
                     checkpoints=store(tmp_path / "ck"), progress=crash_at(12))
    res = run_scenario(factory, make(), SC, seed=0, out_dir=tmp_path / "crash", run_id="run",
                       checkpoints=store(tmp_path / "ck"))
    assert res.complete and res.meta["checkpoints"]["resumed_from"][0]["step"] == 9
    assert res.steps == straight.steps
    if label != "open_loop":
        assert len(set(straight.steps["mu_mA"])) > 2      # the controller really moved the amplitude


def test_a_lif_checkpoint_refuses_other_settings(tmp_path, beta_mid):
    a = LifController.on_off(beta_mid, **MOCK)
    state = a.save_checkpoint(tmp_path)
    b = LifController.on_off(beta_mid * 2, **MOCK)
    with pytest.raises(ValueError, match="other settings"):
        b.load_checkpoint(tmp_path, state)


def test_the_store_follows_the_config(tmp_path):
    cfg = {"run_dir": str(tmp_path / "runs"), "run_missing": True}
    st = checkpoint_store(cfg, factory)
    assert st is not None and st.every_s == 1800.0
    assert checkpoint_store({**cfg, "checkpoints": False}, factory) is None
    assert checkpoint_store({**cfg, "run_missing": False}, factory) is None
