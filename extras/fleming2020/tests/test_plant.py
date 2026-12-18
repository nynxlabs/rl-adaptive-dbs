# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Fast checks for the stepping driver and the Plant adapter: no NEURON, no upstream needed.

The plant runs against ``fake_driver.py``, which speaks stepper.py's protocol with made-up numbers.
"""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).resolve().parent / "fake_driver.py"

from adapters.interface import Plant, StimCommand, StimCommandError  # noqa: E402
from extras.fleming2020 import plant as plant_mod  # noqa: E402
from extras.fleming2020.plant import FlemingPlant, ProtocolError, check_drive_schedule, drive_at  # noqa: E402

import runner  # noqa: E402
import stepper  # noqa: E402


class FakePlant(FlemingPlant):
    misbehave = "none"
    at = 2
    pidfile = None

    def driver_command(self, out, steady):
        cmd = [sys.executable, str(FAKE), "--misbehave", self.misbehave, "--at", str(self.at)]
        return cmd + (["--pidfile", str(self.pidfile)] if self.pidfile else [])


def make(tmp_path, schedule=((0.0, "high"),), **kw):
    kw.setdefault("max_duration_s", 1.0)
    return FakePlant(0, schedule, steady_state=tmp_path / "ss.bin", out=tmp_path / "model", **kw)


def gone(pid: int, wait_s: float = 5.0) -> bool:
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:  # a zombie of ours still answers kill(0): reap it
            if os.waitpid(pid, os.WNOHANG)[0]:
                return True
        except ChildProcessError:
            pass
        time.sleep(0.05)
    return False


# -- drive schedule --------------------------------------------------------------------------------
def test_drive_schedule_accepts_the_paper_scenario_shape():
    s = check_drive_schedule([(0, "low"), (10, "high"), (40, "low"), (70, "high"), (100, "low")])
    assert s[0] == (0.0, "low") and len(s) == 5
    assert drive_at(s, 9.98) == "low" and drive_at(s, 10.0) == "high" and drive_at(s, 129.98) == "low"


@pytest.mark.parametrize("bad", [[], [(0.02, "high")], [(0, "high"), (0.03, "low")], [(0, "mid")],
                                 [(0, "high"), (0, "low")], [(0, "high"), (-1, "low")], "high", [(0, "high", 1)]])
def test_drive_schedule_refuses(bad):
    with pytest.raises(ValueError):
        check_drive_schedule(bad)


def test_switch_after_the_run_is_refused(tmp_path):
    with pytest.raises(ValueError):
        make(tmp_path, ((0.0, "high"), (2.0, "low")))


# -- the plant against a fake driver -------------------------------------------------------------
def test_plant_protocol_and_capabilities(tmp_path):
    p = make(tmp_path, ((0.0, "high"), (0.04, "low")))
    assert isinstance(p, Plant)
    caps = p.capabilities
    assert caps.stim.amplitude == (0.0, 3.0) and caps.stim.amplitude_units == "mA"
    assert caps.min_step_s == 0.02 and caps.initial_stim.frequency_hz == 130.0
    assert caps.initial_stim.pulse_width_ms == 0.06
    assert {s.name: (s.units, s.rate_hz) for s in caps.signals} == {
        "beta_arv": ("mV", 50.0), "lfp": ("mV", 2000.0), "cortical_rate": ("spikes/s", 50.0)}
    obs = p.reset()
    try:
        assert obs.t_start_s == obs.t_end_s == 0.0
        assert obs.values["beta_arv"].tolist() == [2e-4] and obs.values["lfp"].size == 0
        assert p.pre_dbs_lfp.size == 4039 and p.hello["protocol"] == 1
        res = p.step(0.06, StimCommand(amplitude=2.5))
        o = res.observation
        assert (o.t_start_s, o.t_end_s) == (0.0, 0.06)
        assert o.values["beta_arv"].size == 3 and o.values["lfp"].size == 120
        assert o.values["cortical_rate"].tolist() == [26.0, 26.0, 14.0]  # low from the period at 0.04 s
        assert len(res.pulses) == 9 and set(res.pulses.amplitude) == {2.5}
        assert res.stim.amplitude == 2.5
        res = p.step(0.02, StimCommand())  # None keeps the amplitude
        assert res.stim.amplitude == 2.5
        res = p.step(0.02, StimCommand(amplitude=0.0))
        assert len(res.pulses) == 0
        assert [h["commanded_mA"] for h in p.history] == [None, 2.5, 2.5, 2.5, 2.5, 0.0]
        assert [h["delivered_mA"] for h in p.history[1:]] == [2.5, 2.5, 2.5, 2.5, 0.0]
        assert p.t_s == pytest.approx(0.1)
    finally:
        p.close()


def test_plant_refuses_bad_commands_and_durations(tmp_path):
    p = make(tmp_path)
    p.reset()
    try:
        for cmd in (StimCommand(amplitude=3.5), StimCommand(amplitude=-0.1), StimCommand(frequency_hz=100.0),
                    StimCommand(pulse_width_ms=0.09), StimCommand(on=False)):
            with pytest.raises(StimCommandError):
                p.step(0.02, cmd)
        with pytest.raises(ValueError):
            p.step(0.03, StimCommand(amplitude=1.0))
        with pytest.raises(ValueError):
            p.step(1.02, StimCommand(amplitude=1.0))  # past max_duration_s
        p.step(0.02, StimCommand(amplitude=3.0))  # the range is inclusive
    finally:
        p.close()


def test_step_before_reset(tmp_path):
    with pytest.raises(RuntimeError):
        make(tmp_path).step(0.02, StimCommand(amplitude=1.0))


@pytest.mark.parametrize("misbehave,error", [("crash", ProtocolError), ("bad-k", ProtocolError),
                                             ("error", ProtocolError), ("wrong-amp", ProtocolError)])
def test_plant_fails_loudly_and_kills_the_model(tmp_path, misbehave, error):
    p = make(tmp_path)
    p.misbehave, p.pidfile = misbehave, tmp_path / "pid"
    p.reset()
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(error):
        p.step(0.1, StimCommand(amplitude=1.0))
    assert gone(pid)
    assert p._link is None


def test_plant_timeout_kills_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(plant_mod._Link, "poll_s", 0.2)
    p = make(tmp_path, timeout_slack_s=1.0, timeout_s_per_sim_ms=0.0, hang_timeout_s=2.0)
    p.misbehave, p.pidfile = "hang", tmp_path / "pid"
    p.reset()
    pid = int((tmp_path / "pid").read_text())
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="wall time"):
        p.step(0.1, StimCommand(amplitude=1.0))
    assert time.monotonic() - t0 < 10
    assert gone(pid)


def test_plant_cpu_budget_kills_a_spinning_model(tmp_path, monkeypatch):
    monkeypatch.setattr(plant_mod._Link, "poll_s", 0.2)
    p = make(tmp_path, timeout_slack_s=1.0, timeout_s_per_sim_ms=0.0, hang_timeout_s=60.0)
    p.misbehave, p.pidfile = "spin", tmp_path / "pid"
    p.reset()
    pid = int((tmp_path / "pid").read_text())
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="CPU-s"):
        p.step(0.1, StimCommand(amplitude=1.0))
    assert time.monotonic() - t0 < 15
    assert gone(pid)


def test_plant_survives_a_stall_longer_than_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(plant_mod._Link, "poll_s", 0.2)
    p = make(tmp_path, timeout_slack_s=1.0, timeout_s_per_sim_ms=0.0, hang_timeout_s=60.0)
    p.misbehave, p.pidfile = "stall", tmp_path / "pid"
    p.reset()
    pid = int((tmp_path / "pid").read_text())
    try:
        p.step(0.1, StimCommand(amplitude=1.0))  # the model is silent 3 s (no CPU), past the 1 s budget
    finally:
        p.close()
    assert gone(pid)


def test_close_and_reset_stop_the_model(tmp_path):
    p = make(tmp_path)
    p.pidfile = tmp_path / "pid"
    p.reset()
    pid1 = int((tmp_path / "pid").read_text())
    p.reset(seed=3)  # a fresh process, the old one stopped
    pid2 = int((tmp_path / "pid").read_text())
    assert pid1 != pid2 and gone(pid1) and p.seed == 3
    with p:
        p.step(0.02, StimCommand(amplitude=1.0))
    assert gone(pid2)


# -- the child side (stepper.py), without NEURON -----------------------------------------------------
class Vec:
    """Enough of an h.Vector for slide_window."""

    def __init__(self, values):
        self.a = np.asarray(values, dtype=float)

    def as_numpy(self):
        return self.a


def test_slide_window_keeps_overlap_and_zeroes_the_rest():
    dt = 0.01
    t = Vec(np.round(8000.0 + dt * np.arange(4000), 2))
    y = Vec(np.zeros(4000))
    i = int(round((8019.5 - 8000.0) / dt))
    y.a[i:i + 6] = -2.5                       # a pulse at 8019.50 ms
    y.a[-1] = -1.0                            # a sample at the old window's end
    stepper.slide_window(8020.0, dt, [(t, y)])
    assert t.a[0] == 8019.0 and t.a[1] == 8019.01 and t.a.size == 4000
    assert np.all(np.diff(t.a) > 0)
    j = int(round((8019.5 - 8019.0) / dt))
    assert y.a[j:j + 6].tolist() == [-2.5] * 6
    k = int(round((8039.99 - 8019.0) / dt))
    assert y.a[k] == -1.0 and not y.a[k + 1:].any()
    assert np.count_nonzero(y.a) == 7


def test_slide_window_from_the_scripts_initial_layout():
    dt = 0.01  # the script's DBS times: [0, 6010, 6010.01, ...]
    t = Vec(np.concatenate(([0.0, 6010.0], np.round(6010.01 + dt * np.arange(3998), 2))))
    y = Vec(np.zeros(4000))
    stepper.slide_window(8020.0, dt, [(t, y)])
    assert t.a[0] == 8019.0 and t.a[-1] == round(8019.0 + 3999 * dt, 2) and not y.a.any()


def _bare_stepper():
    s = stepper.Stepper.__new__(stepper.Stepper)
    s.k, s._lfp, s.call0_ms, s.dt = 0, None, 8020.0, 0.01
    s.rec_interval_ms, s._ctx_off, s._ctx_prev = 0.5, 0, None
    s.fail = lambda message: (_ for _ in ()).throw(RuntimeError(message))
    return s


def test_lfp_chunks_drop_the_placeholder_and_the_padding():
    s = _bare_stepper()
    s.lfp_chunk([0.0, 1.0, 2.0, 3.0, 3.0])     # first chunk: placeholder, samples, padding copy
    assert s._lfp.tolist() == [1.0, 2.0, 3.0]
    s.k = 1
    s.lfp_chunk([4.0, 5.0, 5.0])
    assert s._lfp.tolist() == [4.0, 5.0]
    with pytest.raises(RuntimeError):
        s.lfp_chunk([6.0, 7.0])               # no padding: refused, never silently misaligned


def test_delivered_reads_pulses_off_the_segment():
    s = _bare_stepper()
    seg = np.zeros(2000)
    seg[0:6] = -2.5
    seg[769:775] = -2.5
    times = np.round(8020.0 + 0.01 * np.arange(2000), 2)
    s.delivered(seg, times, 82)
    d = s._delivered
    assert d["amplitude_mA"] == 2.5 and d["gpe_entrained"] == 82
    assert d["onsets_s"] == [0.0, 0.00769] and d["widths_ms"] == [0.06, 0.06]
    s.delivered(-0.0 * seg, times, 0)
    assert s._delivered["amplitude_mA"] == 0.0 and s._delivered["onsets_s"] == []


def test_cortical_rate_counts_upward_crossings_across_chunks():
    s = _bare_stepper()

    class Cell:
        def __init__(self, v):
            self._cell = type("C", (), {"traces": {"soma(0.5).v": v}})()

    v1 = np.full(40, -70.0)
    v1[[5, 25]] = 20.0                       # two spikes in 20 ms
    v2 = np.full(40, -70.0)
    v2[-1] = 20.0                            # one spike, at the end
    s.cortical = [Cell(v1), Cell(v2)]
    assert s.cortical_rate() == pytest.approx(3 / 2 / 0.02)
    for c, extra in zip(s.cortical, (np.full(40, -70.0), np.full(40, 30.0))):
        c._cell.traces["soma(0.5).v"] = np.concatenate((c._cell.traces["soma(0.5).v"], extra))
    assert s.cortical_rate() == 0.0           # cell 2 stayed up: no new crossing


def test_drive_levels():
    assert stepper._drive_bias("high", 0.245) == 0.245
    assert stepper._drive_bias("low", 0.245) == stepper.LOW_BIAS_NA < 0.245
    assert stepper._drive_bias(0.21, 0.245) == 0.21
    for bad in ("mid", True, -0.1, 2.0, None):
        with pytest.raises(ValueError):
            stepper._drive_bias(bad, 0.245)
    runner.check_drive("low")
    with pytest.raises(ValueError):
        runner.check_drive("medium")


# -- defaults stay as published ------------------------------------------------------------------
PATCH = HERE / "patches" / "0003-external-stepping.patch"


def _added_lines() -> list:
    return [ln[1:] for ln in PATCH.read_text().splitlines() if ln.startswith("+") and not ln.startswith("+++")]


def test_new_behaviour_is_off_without_its_environment_variables():
    """Exec the patch's flag and vector-size lines with no FLEMING_* variables: the script keeps its
    full-length vectors and continuous plays; with FLEMING_BOUNDED_MEMORY=1 they're windowed."""
    lines = [ln.strip() for ln in _added_lines()]
    setup = [ln for ln in lines if re.match(r"(FLEMING_STEP|FLEMING_BOUNDED|DBS_vector_stop|DBS_play_mode) =", ln)]
    assert len(setup) == 4, setup

    class H:
        @staticmethod
        def Vector(n):
            return ("discon", n)

    def run(env):
        ns = {"os": type("O", (), {"environ": env})(), "h": H, "steady_state_duration": 6000.0,
              "simulation_duration": 38000.01, "simulator": type("S", (), {"state": type("T", (), {"dt": 0.01})})(),
              "fleming_stepper": stepper}
        for ln in setup:
            exec(ln, ns)
        return ns

    off = run({})
    assert off["FLEMING_STEP"] is False and off["FLEMING_BOUNDED"] is False
    assert off["DBS_vector_stop"] == 38000.01 and off["DBS_play_mode"] == 1
    on = run({"FLEMING_BOUNDED_MEMORY": "1"})
    assert on["DBS_vector_stop"] == pytest.approx(6010.01 + stepper.WINDOW_MS)
    assert on["DBS_play_mode"] == ("discon", 0)


def test_every_new_branch_in_the_patch_is_gated():
    # each added statement is a gate, inside a gated block, or a published line with gated arguments
    body = [ln for ln in _added_lines() if ln.strip() and not ln.strip().startswith("#")]
    gated = re.compile(r"FLEMING_STEP|FLEMING_BOUNDED|DBS_vector_stop|DBS_play_mode|fleming_step")
    ungated = []
    depth_gate = None
    for ln in body:
        indent = len(ln) - len(ln.lstrip("\t"))
        if depth_gate is not None and indent > depth_gate:
            continue
        depth_gate = None
        if re.match(r"\s*(if|elif)\s.*(FLEMING_STEP|FLEMING_BOUNDED|pulse_schedule_file and FLEMING_BOUNDED)", ln):
            depth_gate = indent
            continue
        if re.match(r"\s*else:", ln):  # the published write, kept under else of a gate
            continue
        if not gated.search(ln):
            ungated.append(ln.strip())
    allowed = {'STN_Pop.write_data(OUTPUT_ROOT+"/Controller_Simulations/Amp/"+controller_label+"/STN_Pop/"+write_index+"STN_Soma_v"+suffix+".mat", \'soma(0.5).v\', clear=True)'}
    assert set(ungated) <= allowed, ungated


def test_runner_step_environment(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(runner, "require_current_patches", lambda: None)
    monkeypatch.setattr(runner, "workdir", lambda out: Path(out).mkdir(parents=True, exist_ok=True) or Path(out))
    monkeypatch.setattr(runner, "_parent_death_kills_me", lambda: None)
    monkeypatch.setattr(os, "chdir", lambda p: None)
    monkeypatch.setattr(os, "set_inheritable", lambda fd, v: None)

    def fake_exec(path, argv, env):
        seen.update(argv=argv, env=env)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execve", fake_exec)
    (tmp_path / "ss.bin").write_bytes(b"x")
    for bounded in (True, False):
        with pytest.raises(SystemExit):
            runner.step(tmp_path / "w", tmp_path / "ss.bin", ("5", "6"), seed=4, runtime_ms=132060.0,
                        drive0="low", bounded=bounded)
        env = seen["env"]
        assert env["FLEMING_STEP_FDS"] == "5,6" and json.loads(env["FLEMING_STEP_DRIVE0"]) == "low"
        assert env["FLEMING_GLUE_DIR"] == str(HERE) and env["FLEMING_RUNTIME_MS"] == "132060.0"
        assert ("FLEMING_BOUNDED_MEMORY" in env) is bounded
        assert "FLEMING_CONTROLLER" not in env and "FLEMING_PULSE_SCHEDULE" not in env
        assert seen["argv"][-2:] == ["4", runner.DBS_SCRIPT]


def test_run_never_sets_the_new_variables():
    src = (HERE / "runner.py").read_text()
    run_body = src[src.index("def run("):src.index("def read_outputs(")]
    run_body = run_body[:run_body.index("def _write_constant_drive(")] if "def _write_constant_drive(" in run_body else run_body
    assert "FLEMING_STEP" not in run_body and "FLEMING_BOUNDED" not in run_body


# -- module boundaries ---------------------------------------------------------------------------
def test_plant_imports_only_stdlib_numpy_and_the_core_interface():
    src = (HERE / "plant.py").read_text()
    mods = set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", src, re.M))
    assert mods <= {"__future__", "fcntl", "hashlib", "json", "math", "os", "select", "signal", "subprocess", "time", "weakref",
                    "pathlib", "numpy", "adapters.interface"}, mods


def test_stepper_runs_on_the_extras_python():
    src = (HERE / "stepper.py").read_text()
    assert "from __future__ import annotations" in src  # Python 3.8 in .venv
    assert not re.search(r"^\s*match\s", src, re.M)


def test_selftuning_panel_factory(tmp_path):
    panel = pytest.importorskip("extras.fleming2020.selftuning_panel")
    factory = panel.plant_factory_for(2, {"work_root": str(tmp_path), "max_duration_s": 1.0})
    p = factory(((0.0, "low"), (0.4, "high")))
    assert isinstance(p, FlemingPlant) and p.seed == 2 and p.drive_schedule[1] == (0.4, "high")
    assert p.max_duration_s == 1.0 and p.bounded
    with pytest.raises(ValueError):
        panel.plant_factory_for(0, {"bogus": 1})


# -- checkpoints: the plant's side (save_checkpoint / load_checkpoint; stepper.py § Checkpoints) ---
CK_SCHEDULE = ((0.0, "high"), (0.04, "low"))
CK_CMDS = [StimCommand(amplitude=x) for x in (0.0, 1.0, 1.0, 2.5, 2.5, 0.0)]


def ckmake(tmp_path, name, schedule=((0.0, "high"),), seed=0, **kw):
    kw.setdefault("max_duration_s", 1.0)
    return FakePlant(seed, schedule, steady_state=tmp_path / "ss.bin", out=tmp_path / name, **kw)


def ckpt_at_step2(tmp_path, name="a", schedule=CK_SCHEDULE):
    """Steps 0..2 on a plant; step 2 ends with a checkpoint. Returns (folder, step results)."""
    p = ckmake(tmp_path, name, schedule)
    p.reset()
    results = []
    try:
        for i in range(3):
            if i == 2:
                p.checkpoint_next_step(tmp_path / "ck")
            results.append(p.step(0.02, CK_CMDS[i]))
        p.save_checkpoint(tmp_path / "ck")
    finally:
        p.close()
    return tmp_path / "ck", results


def assert_same_values(x, y):
    assert set(x.values) == set(y.values)
    for name in x.values:
        np.testing.assert_array_equal(np.asarray(x.values[name]), np.asarray(y.values[name]), err_msg=name)


def test_checkpoint_roundtrip_continues_the_straight_run(tmp_path):
    a = ckmake(tmp_path, "a", CK_SCHEDULE)
    a.reset()
    straight = []
    try:
        for i in range(3):
            if i == 2:
                a.checkpoint_next_step(tmp_path / "ck")
            straight.append(a.step(0.02, CK_CMDS[i]))
        summary = a.save_checkpoint(tmp_path / "ck")
        for i in range(3, 6):
            straight.append(a.step(0.02, CK_CMDS[i]))
    finally:
        a.close()
    assert summary["k"] == 3 and summary["model_call"] == 2
    assert (tmp_path / "ck" / "plant.json").exists() and (tmp_path / "ck" / "model" / "model.json").exists()

    b = ckmake(tmp_path, "b", CK_SCHEDULE)
    try:
        first = b.load_checkpoint(tmp_path / "ck")
        assert (first.t_start_s, first.t_end_s) == (pytest.approx(0.04), pytest.approx(0.06))
        assert_same_values(first, straight[2].observation)
        resumed = [b.step(0.02, CK_CMDS[i]) for i in range(3, 6)]
    finally:
        b.close()
    assert (b.resumed_from["k"], b.resumed_from["model_call"]) == (3, 2)
    for got, want in zip(resumed, straight[3:]):
        assert_same_values(got.observation, want.observation)
        assert got.stim == want.stim and len(got.pulses) == len(want.pulses)
    assert b.history == a.history
    assert [h["k"] for h in b.history] == [0, 1, 2, 3, 4, 5, 6]


def test_load_checkpoint_refuses_another_seed_or_drive_schedule(tmp_path):
    ck, _ = ckpt_at_step2(tmp_path)
    for other in (ckmake(tmp_path, "c", CK_SCHEDULE, seed=1), ckmake(tmp_path, "d", ((0.0, "high"),))):
        with pytest.raises(ValueError, match="other settings"):
            other.load_checkpoint(ck)
        assert other._link is None


def test_diverging_resume_raises_protocol_error(tmp_path):
    ck, _ = ckpt_at_step2(tmp_path)
    p = ckmake(tmp_path, "c", CK_SCHEDULE)
    p.misbehave, p.pidfile = "diverge", tmp_path / "pid"
    with pytest.raises(ProtocolError, match="doesn't reproduce"):
        p.load_checkpoint(ck)
    assert gone(int((tmp_path / "pid").read_text()))
    assert p._link is None and p.resumed_from is None


def test_save_checkpoint_needs_a_checkpointed_step(tmp_path):
    p = ckmake(tmp_path, "d")
    p.reset()
    try:
        p.step(0.02, StimCommand(amplitude=1.0))
        with pytest.raises(RuntimeError, match="checkpoint_next_step"):
            p.save_checkpoint(tmp_path / "ck")
    finally:
        p.close()


def test_checkpoints_need_a_bounded_plant(tmp_path):
    p = ckmake(tmp_path, "e", bounded=False)
    p.reset()
    try:
        with pytest.raises(ValueError, match="bounded"):
            p.checkpoint_next_step(tmp_path / "ck")
    finally:
        p.close()


def test_a_checkpoint_the_model_cant_write_is_an_error_and_the_run_goes_on(tmp_path):
    p = ckmake(tmp_path, "f")
    p.misbehave = "ckpt-fail"
    p.reset()
    try:
        p.checkpoint_next_step(tmp_path / "ck")
        p.step(0.02, StimCommand(amplitude=1.0))
        with pytest.raises(RuntimeError, match="no space left"):
            p.save_checkpoint(tmp_path / "ck")
        r = p.step(0.02, StimCommand(amplitude=1.0))   # the model carries on
        assert r.observation.values["beta_arv"].size
    finally:
        p.close()


def test_a_saved_run_from_a_vouched_for_version_is_accepted(tmp_path):
    p = make(tmp_path)
    old = next(iter(plant_mod.COMPATIBLE_IDENTITIES))
    assert p.accepts_identity(p.identity)
    assert p.accepts_identity({"model_sha256": old, "bounded": p.bounded})
    assert not p.accepts_identity({"model_sha256": old, "bounded": not p.bounded})   # memory mode differs
    assert not p.accepts_identity({"model_sha256": "0" * 64, "bounded": p.bounded})
    assert not p.accepts_identity({"model_sha256": old, "bounded": p.bounded, "extra": 1})
    assert not p.accepts_identity(None)
    assert old != p.identity["model_sha256"]
