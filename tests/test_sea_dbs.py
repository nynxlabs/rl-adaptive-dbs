"""SEA-DBS skeleton: the config refuses silent gaps, Eq. (7) at hand-computed points, network
shapes, the update math, and a few steps on the mock plant (a test double) through an adapter."""
import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from adapters import Adapter, IncompatiblePairError, StimCommand
from controllers.parkinsons.rl.sea_dbs import SeaDbsActionMap, SeaDbsConfig, anneal_tau, mean_beta, reward
from controllers.parkinsons.rl.sea_dbs import not_built
from plants.mock import MockPlant

ROOT = Path(__file__).resolve().parents[1]
# the Ravivarapu spec sits in our private pawtrace project (.pawtrace/, gitignored); without it
# (e.g. on CI) the tests that compare against the spec skip
SPEC = ROOT / ".pawtrace/papers/ravivarapu/spec.yaml"
needs_spec = pytest.mark.skipif(not SPEC.exists(), reason="needs the private .pawtrace/ folder")

# ================================================================================================
# TEST-ONLY PLACEHOLDERS. These are NOT gap fills and NOT SEA-DBS settings: they only make the
# skeleton run in tests. Real values for these spec items are decided in
# .pawtrace/papers/ravivarapu/ledger.yaml (or answered by the authors), never copied from here.
# ================================================================================================
TEST_ONLY = dict(
    beta_signal="beta_power", beta_units="a.u.", per_step_value="last", obs_scale=1.0,
    n_obs=4, window_init="repeat_first", network_input="window",
    n_classes=2, discretize="argmax", critic_action="relaxed", actor_action="relaxed",
    eval_mode="greedy", reward_from="next_window", energy_term="none",
    rhat_source="stored", target_action="softmax", terminal="mask", pred_params="separate",
    update_after=0, random_action_steps=5, target_update="soft", update_order="sequential",
    gs_composition="once", gs_order="caption", tau_0=1.0, tau_min=0.1, lambda_tau=0.01,
    anneal_clock="global_step", actor_hidden=(8,), critic_hidden=(8,), pred_hidden=(8,),
    activation="relu", critic_action_at="input", pred_action="executed_onehot",
    pred_lr=1e-3, soft_update_rate=0.01, optimizer="adam", init="torch_default",
)


def cfg(**kw):
    return SeaDbsConfig(**{**TEST_ONLY, **kw})


def amap():
    return SeaDbsActionMap(reading="train", frequency_hz=130.0, amplitude=None, pulse_width_ms=None)


# ---------------------------------------------------------------- config: no silent defaults


def test_every_gap_is_required():
    with pytest.raises(TypeError, match="missing"):
        SeaDbsConfig()
    for name in TEST_ONLY:
        with pytest.raises(TypeError, match=name):
            SeaDbsConfig(**{k: v for k, v in TEST_ONLY.items() if k != name})


@needs_spec
def test_stated_values_come_from_the_spec():
    spec = {i["id"]: i for i in yaml.safe_load(SPEC.read_text())["items"]}
    c = cfg()
    assert c.actor_lr == spec["train.actor_lr"]["value"]
    assert c.critic_lr == spec["train.critic_lr"]["value"]
    assert c.gamma == spec["train.gamma"]["value"]
    assert c.buffer_size == spec["train.buffer_size"]["value"]
    assert c.batch_size == spec["train.batch_size"]["value"]
    assert c.beta_threshold == spec["reward.threshold"]["value"]
    assert c.episodes == spec["train.episodes"]["value"]
    ep = spec["train.episode_length"]["value"]
    assert (c.step_s * 1000, c.episode_steps) == (ep["step_ms"], ep["steps"])
    stated = {k for k, v in spec.items() if v["status"] == "stated"}
    defaults = {f.name for f in dataclasses.fields(SeaDbsConfig) if f.default is not dataclasses.MISSING}
    src = (ROOT / "controllers/parkinsons/rl/sea_dbs/config.py").read_text()
    for name in defaults:  # each default's comment cites a stated item
        line = next(l for l in src.splitlines() if re.match(rf"\s+{name}:", l))
        assert any(i in line for i in stated), line


@pytest.mark.parametrize("field,value,item", [
    ("energy_term", "unstated_cost", "reward.energy_term"),
    ("pred_params", "shared", "algo.pred_params"),
    ("target_update", "other", "algo.predictive_target_updates"),
    ("gs_order", "boxes", "panel.fig3"),
    ("n_classes", 1, "explore.n_classes"),
])
def test_unbuildable_readings_raise_with_the_item(field, value, item):
    with pytest.raises(NotImplementedError, match=re.escape(item)):
        cfg(**{field: value})


def test_config_validates_choices():
    with pytest.raises(ValueError, match="network_input"):
        cfg(network_input="both")
    with pytest.raises(ValueError, match="logits"):
        cfg(critic_action="logits")
    assert cfg(network_input="mean").obs_dim == 1 and cfg().obs_dim == 4


def test_not_built_pieces_name_their_items():
    for fn, item in [(not_built.gpi_beta_power, "obs.psd_method"),
                     (not_built.q_target_eq3, "algo.q_target.eq3"),
                     (lambda: not_built.ablation_variant("Baseline+PM"), "baseline.ddpg"),
                     (not_built.quantize_fp16, "eval.ptq_fp16"),
                     (not_built.evaluate, "eval.table2_protocol")]:
        with pytest.raises(NotImplementedError, match=re.escape(item)):
            fn()
    with pytest.raises(NotImplementedError, match="action.stim_frequency"):
        SeaDbsActionMap(reading="gate", frequency_hz=50, amplitude=None, pulse_width_ms=None)


@needs_spec
def test_readme_table_covers_every_open_item():
    spec = yaml.safe_load(SPEC.read_text())["items"]
    readme = (ROOT / "controllers/parkinsons/rl/sea_dbs/README.md").read_text()
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `([\w.]+)` \|.*$", readme, re.M)}
    for item in spec:
        if item["status"] != "stated":
            assert item["id"] in rows, item["id"]
            assert item["status"] in rows[item["id"]], item["id"]


# ---------------------------------------------------------------- equations


@pytest.mark.parametrize("p_bar,want", [
    (0.0, 12.25),      # ((0 - 0.35) * 10)^2 = 3.5^2
    (0.35, 0.0),       # at the threshold
    (1.0, -42.25),     # -((1 - 0.35) * 10)^2 = -6.5^2
    (0.326, 0.0576),   # (0.024 * 10)^2
    (0.364, -0.0196),  # -(0.014 * 10)^2
    (0.5, -2.25),      # -(1.5)^2
])
def test_reward_eq7(p_bar, want):
    assert reward(p_bar, 0.35) == pytest.approx(want)


def test_reward_is_continuous_and_monotone():
    xs = np.linspace(0, 1, 101)
    rs = [reward(x, 0.35) for x in xs]
    assert all(a >= b for a, b in zip(rs, rs[1:]))
    assert reward(0.35 - 1e-9, 0.35) == pytest.approx(0, abs=1e-12)


def test_mean_and_anneal():
    assert mean_beta([0.2, 0.4, 0.6]) == pytest.approx(0.4)
    assert anneal_tau(0, 1.0, 0.1, 0.5) == 1.0
    assert anneal_tau(2, 1.0, 0.1, 0.5) == pytest.approx(math.exp(-1.0))
    assert anneal_tau(100, 1.0, 0.1, 0.5) == 0.1


# ---------------------------------------------------------------- torch parts

torch = pytest.importorskip("torch")
from controllers.parkinsons.rl.sea_dbs.agent import SeaDbsAgent, gumbel_noise, relaxed_sample, soft_update  # noqa: E402
from controllers.parkinsons.rl.sea_dbs.controller import SeaDbsController  # noqa: E402


def test_gumbel_noise_and_relaxed_sample():
    g = gumbel_noise((20000,), torch.Generator().manual_seed(0))
    assert float(g.mean()) == pytest.approx(0.5772, abs=0.03)  # Gumbel(0, 1) mean = Euler's gamma
    logits = torch.tensor([[0.3, -0.2]] * 5)
    y = relaxed_sample(logits, 0.5, torch.Generator().manual_seed(1), "once")
    g1 = gumbel_noise(logits.shape, torch.Generator().manual_seed(1))
    torch.testing.assert_close(y, torch.softmax((logits + g1) / 0.5, -1))  # Eq. (13) then (11)
    assert y.shape == (5, 2) and torch.allclose(y.sum(-1), torch.ones(5))
    cold = relaxed_sample(logits, 1e-3, torch.Generator().manual_seed(2), "literal_twice")
    assert torch.all(cold.max(-1).values > 0.999)  # near one-hot at low temperature


@pytest.mark.parametrize("net_in,dim", [("window", 4), ("mean", 1)])
def test_network_shapes(net_in, dim):
    a = SeaDbsAgent(cfg(network_input=net_in), seed=0)
    s, act = torch.zeros(7, dim), torch.zeros(7, 2)
    assert a.actor(s).shape == (7, 2)
    assert a.critic(s, act).shape == (7, 1)
    assert a.pred(s, act).shape == (7, 1)


def test_soft_update():
    t, o = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    before = t.weight.detach().clone()
    soft_update(t, o, 0.1)
    torch.testing.assert_close(t.weight, 0.1 * o.weight + 0.9 * before)


def test_critic_target_eq9_by_hand():
    a = SeaDbsAgent(cfg(), seed=0)
    b = {"s": torch.rand(3, 4), "s2": torch.rand(3, 4), "a": torch.tensor([0, 1, 1]),
         "relaxed": torch.tensor([[.7, .3], [.2, .8], [.4, .6]]), "logits": torch.zeros(3, 2),
         "r": torch.tensor([1.0, -2.0, 0.5]), "rhat": torch.tensor([0.1, 0.2, -0.3]),
         "done": torch.tensor([0.0, 0.0, 1.0])}
    with torch.no_grad():
        q2 = a.critic_targ(b["s2"], torch.softmax(a.actor_targ(b["s2"]), -1)).squeeze(-1)
        y = b["r"] + b["rhat"] + 0.99 * torch.tensor([1.0, 1.0, 0.0]) * q2  # done masks the last
        want = torch.mean((a.critic(b["s"], b["relaxed"]).squeeze(-1) - y) ** 2)
        want_pred = torch.mean((a.pred(b["s"], torch.nn.functional.one_hot(b["a"], 2).float())
                                .squeeze(-1) - b["r"]) ** 2)
    got = a.losses(b, tau=0.5)
    torch.testing.assert_close(got["critic"], want)
    torch.testing.assert_close(got["pred"], want_pred)


# ---------------------------------------------------------------- on the mock plant


def episodes(ctrl, n=3, seed=0):
    ad = Adapter(ctrl, MockPlant(seed=seed), action_map=amap())
    return [ad.run(ctrl.cfg.step_s * ctrl.cfg.episode_steps, seed=seed + i) for i in range(n)]


@pytest.mark.parametrize("order", ["sequential", "simultaneous"])
def test_runs_and_learns_on_the_mock(order):
    ctrl = SeaDbsController(cfg(update_order=order))
    trs = episodes(ctrl)
    assert all(len(t.records) == 30 for t in trs)  # 30 steps of 2 ms (train.episode_length)
    for rec in trs[0].records:
        assert rec.action in (0, 1)
        assert rec.command == (amap().on if rec.action else StimCommand(on=False))
    assert len(ctrl.rewards) == 90                 # one transition per step, the last via end()
    assert int(ctrl.agent.buffer.done.sum()) == 3  # one terminal per episode
    assert len(ctrl.losses) == 90 - 31             # updates once the buffer holds a batch
    assert all(math.isfinite(v) for l in ctrl.losses for v in l.values())
    assert ctrl.last_tau < 1.0


def test_reward_follows_the_window_after_the_action():
    ctrl = SeaDbsController(cfg(n_obs=2, window_init="zeros"))
    tr = episodes(ctrl, n=1)[0]
    beta = [r.observation.values["beta_power"][-1] for r in tr.records]
    # next_window: r_t uses the window holding P_beta from after step t
    assert ctrl.rewards[3] == pytest.approx(reward((beta[2] + beta[3]) / 2, 0.35), rel=1e-6)


def test_same_seed_same_run():
    def go():
        c = SeaDbsController(cfg())
        trs = episodes(c)
        return [r.action for t in trs for r in t.records], c.losses
    (a1, l1), (a2, l2) = go(), go()
    assert a1 == a2 and l1 == l2
    c = SeaDbsController(cfg())
    assert [r.action for t in episodes(c, seed=5) for r in t.records] != a1


def test_eval_mode_does_not_learn():
    ctrl = SeaDbsController(cfg(), train=False)
    episodes(ctrl, n=1)
    assert ctrl.agent.buffer.n == 0 and ctrl.losses == []


def test_pairing_with_the_mock_is_checked():
    ctrl = SeaDbsController(cfg())
    with pytest.raises(IncompatiblePairError, match="action_map"):
        Adapter(ctrl, MockPlant())
    # pop_rate (100 Hz) can't give one P_beta per 2 ms step
    slow = SeaDbsController(cfg(beta_signal="pop_rate", beta_units="Hz"))
    with pytest.raises(IncompatiblePairError, match=r"\[rate\]"):
        Adapter(slow, MockPlant(), action_map=amap())
