# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The Biswas & An 2024 runner's pieces that need no twin run: its controllers, their checkpointed
state, and the copies' scoring through the core's measures (studies/biswas2024.py)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))  # the checkout holding adapters/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "studies"))
if not os.path.isdir(os.path.join(ROOT, "adapters", "scenarios")):
    pytest.skip("needs the repo checkout around extras/fleming2020", allow_module_level=True)
import biswas2024 as bw  # noqa: E402

bz, fs = bw.root_modules(ROOT)
from adapters.interface import Observation  # noqa: E402


def obs(x_mV):
    return Observation(t_start_s=0.0, t_end_s=0.02, values={"beta_arv": np.array([x_mV])}, specs={})


def test_controllers_match_the_panels():
    d = bw.make_controller(bz, "dual_lif_reset").describe()
    assert (d["label"], d["kind"], d["decrease"], d["tau_m_s"], d["to_uV"], d["units"]) == (
        "dual_lif_reset", "dual", "reset", 5.0, 1000.0, "mV")
    v = bw.make_controller(bz, "dual_lif_reset", {"tau_m_s": 0.1}).describe()
    assert (v["kind"], v["decrease"], v["tau_m_s"]) == ("dual", "reset", 0.1)
    assert bw.make_controller(bz, "open_loop").describe()["amplitude_mA"] == 2.5


def test_controller_state_round_trip():
    rng = np.random.default_rng(1)
    xs = 1e-4 * (1.0 + rng.standard_normal(60))
    a, b = bw.make_controller(bz, "dual_lif"), bw.make_controller(bz, "dual_lif")
    a.reset(0), b.reset(0)
    for x in xs[:30]:
        a.act(obs(x))
    bw.load_controller_state([b], json.loads(json.dumps([bw.controller_state(a)])))  # as runner.json holds it
    assert [a.act(obs(x)).amplitude for x in xs[30:]] == [b.act(obs(x)).amplitude for x in xs[30:]]


def test_copies_score_as_the_plant_runner():
    n = 1500
    beta = {"off": 2.4e-4, "open_loop": 0.6e-4, "onoff_lif": 0.5e-4}
    amp = {"off": 0.0, "open_loop": 2.5, "onoff_lif": 1.25}
    res = {c: bw.result_of(bz, fs, c, 0, np.full(n, beta[c]), np.full(n, amp[c]), np.full(n, amp[c]),
                           np.full(n, beta[c])) for c in beta}
    m = bz.measures(res)
    assert m["open_loop"]["power_uW_pulse"] == pytest.approx(0.5 * 2.5 ** 2 * 1e3 * 130 * 0.06e-3)
    assert m["onoff_lif"]["power_pct_pulse"] == pytest.approx(25.0)
    assert m["onoff_lif"]["beta_mean_uV"] == pytest.approx(0.05)
    assert m["off"]["mse_pct_rectified"] == pytest.approx(100.0)


def test_references_come_from_the_same_drive():
    res = {(v, 0, c): (v, c) for v, cs in (("first-pass", ("off", "open_loop", "onoff_lif")),
                                            ("D0.2300-T5", ("off", "open_loop", "onoff_lif")),
                                            ("D0.2300-T10", ("onoff_lif",)), ("B1-tau-0.1s", ("onoff_lif",)))
           for c in cs}
    drive = {("first-pass", 0): 0.245, ("D0.2300-T5", 0): 0.23, ("D0.2300-T10", 0): 0.23, ("B1-tau-0.1s", 0): 0.245}
    assert bw.reference(res, drive, "D0.2300-T10", 0, "off") == ("D0.2300-T5", "off")
    assert bw.reference(res, drive, "B1-tau-0.1s", 0, "open_loop") == ("first-pass", "open_loop")
    drive[("D0.2300-T10", 0)] = 0.2275
    with pytest.raises(SystemExit):
        bw.reference(res, drive, "D0.2300-T10", 0, "off")


def test_grid_files_and_hit_rule():
    import argparse
    studies = os.path.join(os.path.dirname(HERE), "studies")
    for name, cells in (("biswas2024_grid.json", 20), ("biswas2024_grid_spot.json", 4)):
        a = argparse.Namespace(variants=os.path.join(studies, name), controllers=list(bw.LABELS))
        plan = bw.variants_of(a)
        assert len(plan) == cells + 1
        drives = {}
        for _, sets, cs in plan:
            if "off" in cs:
                drives[sets.get("high_nA", bw.HIGH_NA)] = drives.get(sets.get("high_nA", bw.HIGH_NA), 0) + 1
        assert set(drives.values()) == {1}  # one DBS-off / open-loop set per drive level
        assert all(sets.get("high_nA", bw.HIGH_NA) in drives for _, sets, _ in plan)
    ms = [{"onoff_lif": {"power_pct_pulse": x}} for x in (80.0, 84.0, 88.0)]  # mean 84, sd 4
    r = bw.grid_cell(ms, "power_pct_pulse", "onoff_lif")
    assert (r["printed"], r["hit"], r["near"]) == (81.0, True, True)
    r = bw.grid_cell([{"dual_lif": {"power_pct_pulse": x}} for x in (30.0, 34.0, 38.0)], "power_pct_pulse", "dual_lif")
    assert (r["hit"], r["near"]) == (False, False)  # 44 is 2.5 sd from 34


def test_low_disk_guard(tmp_path):
    import argparse
    out = str(tmp_path / "not" / "yet")
    assert bw.free_gb(out) > 0
    assert not bw.low_disk(argparse.Namespace(out=out, min_free_gb=0.0))
    assert bw.low_disk(argparse.Namespace(out=out, min_free_gb=1e9))
