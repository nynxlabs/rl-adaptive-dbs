# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Fast checks for the Fleming 2020 glue. Tests that need the fetched code skip without it."""
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]

import fetch  # noqa: E402

needs_upstream = pytest.mark.skipif(not fetch.is_fetched(), reason="upstream not fetched (run install.sh)")


def test_glue_imports():
    panels = importlib.import_module("extras.fleming2020.panels")
    runner = importlib.import_module("runner")
    assert callable(panels.beta_healthy_pd)
    assert runner.PSD["nperseg"] / 2000.0 == 1.0  # 1 Hz bins at the scripts' 2 kHz LFP sampling


def test_panels_stays_stdlib_only():
    # the panel entry runs inside pawtrace (core env): no NEURON, PyNN, scipy or upstream modules
    src = (HERE / "panels.py").read_text()
    imports = set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", src, re.M))
    assert imports <= {"__future__", "json", "os", "signal", "subprocess", "pathlib"}, imports


def test_pin_is_a_full_commit_on_the_authors_repo():
    assert re.fullmatch(r"[0-9a-f]{40}", fetch.COMMIT)
    assert fetch.URL == "https://github.com/John-E-Fleming/Parkinsons_Cortical_Basal_Ganglia_Network_Model"
    assert "modeldb" not in fetch.URL.lower() and "262046" not in fetch.URL


def test_licenses_yaml_records_the_same_pin():
    yaml = pytest.importorskip("yaml")
    comps = {c["id"]: c for c in yaml.safe_load((ROOT / "licenses.yaml").read_text())["components"]}
    assert comps["code.fleming2020"]["source"] == fetch.URL
    assert comps["code.fleming2020"]["commit"] == fetch.COMMIT
    assert comps["extra.fleming2020"]["license_file"] == "extras/fleming2020/LICENSE"


def test_our_license_is_the_gpl3_text():
    assert hashlib.sha256((HERE / "LICENSE").read_bytes()).hexdigest() == fetch.LICENSE_SHA256


@needs_upstream
def test_fetch_is_at_the_pin_with_gpl3_license():
    assert fetch.head() == fetch.COMMIT
    assert fetch.license_ok()
    out = subprocess.run([sys.executable, "-I", str(HERE / "fetch.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


@needs_upstream
def test_patches_are_applied_and_minimal():
    names = [p.name for p in fetch.patches()]
    assert names == ["0001-runnable-dbs-off.patch"]
    changed = subprocess.run(["git", "diff", "--name-only"], cwd=fetch.UPSTREAM, capture_output=True,
                             text=True, check=True).stdout.split()
    assert sorted(changed) == ["run_CBG_Model_Amplitude_Modulation_Controller.py", "run_CBG_Model_to_SS.py"]


def test_no_upstream_file_is_tracked():
    tracked = subprocess.run(["git", "ls-files", "extras/fleming2020"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    assert not [t for t in tracked if "/.upstream/" in t or t.endswith((".mod", ".npy"))], tracked
    if fetch.is_fetched():
        upstream_names = {p.name for p in fetch.UPSTREAM.iterdir()} - {".git", "x86_64", "LICENSE", "readme.md"}
        assert not [t for t in tracked if Path(t).name in upstream_names], tracked


def test_panel_settings_refuse_what_the_code_cannot_do():
    from extras.fleming2020 import panels
    ok = panels._settings({"network": "parkinsonian", "dbs_on": {"amplitude_mA": 2.5, "frequency_Hz": 130,
                                                                  "pulse_width_us": 60}, "dt_ms": 0.01, "warmup_s": 6})
    assert ok["dbs_mA"] == 2.5 and ok["beta_drive"] == "constant"
    for bad in ({"healthy": "anything"}, {"network": "healthy"}, {"dt_ms": 0.025},
                {"dbs_on": {"amplitude_mA": 2.5, "frequency_Hz": 100, "pulse_width_us": 60}},
                {"dbs_on": {"amplitude_mA": 3.5}}, {"dbs_on": {"amplitude_mA": -1}},
                {"beta_drive": "bursts:11"}, {"beta_drive": "noise"}):
        with pytest.raises(ValueError):
            panels._settings(bad)


def test_runner_and_panels_agree_on_limits():
    import runner
    from extras.fleming2020 import panels
    assert (panels.MAX_DBS_MA, panels.BETA_DRIVES) == (runner.MAX_DBS_MA, runner.BETA_DRIVES)
    runner.check_settings(3.0, "bursts:10")
    for amp, drive in ((3.01, "constant"), (2.5, "bursts:0")):
        with pytest.raises(ValueError):
            runner.check_settings(amp, drive)


def test_patch_content_is_part_of_the_cache_keys(tmp_path, monkeypatch):
    import runner
    before = (fetch.patch_digest(), runner._key(seed=0))
    p = tmp_path / "0001-runnable-dbs-off.patch"  # same name, different bytes
    p.write_bytes((fetch.PATCHES / p.name).read_bytes() + b"\n")
    monkeypatch.setattr(fetch, "PATCHES", tmp_path)
    assert fetch.patch_digest() != before[0]
    assert runner._key(seed=0) != before[1]
    assert not fetch.patches_current()
    with pytest.raises(RuntimeError, match="install.sh"):  # never simulate under a stale patch
        runner.pair(tmp_path, 0, 4800.0, 2.5)
    with pytest.raises(RuntimeError, match="install.sh"):
        runner.steady_state(tmp_path / "ss", seed=0)


def test_pair_reuses_only_a_matching_identity(tmp_path, monkeypatch):
    import runner

    def no_sim(*a, **k):
        raise AssertionError("simulated")
    monkeypatch.setattr(runner, "steady_state", no_sim)
    monkeypatch.setattr(fetch, "patches_current", lambda: True)
    ident = runner.identity(0, 0, 4800.0, 2.5, "constant")
    saved = {"identity": ident, "psd": dict(runner.PSD), "conditions": {}}
    (tmp_path / "result.json").write_text(json.dumps(saved))
    assert runner.pair(tmp_path, 0, 4800.0, 2.5, reuse=True) == saved
    for stale in ({**ident, "patches_sha256": "old"}, {**ident, "runner_sha256": "old"}, None):
        (tmp_path / "result.json").write_text(json.dumps({**saved, "identity": stale}))
        with pytest.raises(AssertionError, match="simulated"):
            runner.pair(tmp_path, 0, 4800.0, 2.5, reuse=True)


def test_timeout_kills_the_whole_child_tree(tmp_path, monkeypatch):
    import runner
    monkeypatch.setattr(runner, "ANALYSIS_MARGIN_S", 0.0)
    pidfile = tmp_path / "pids"
    # each child starts a grandchild (like `run` -> the model process), then waits
    cmd = ["sh", "-c", f'sleep 60 & echo $! >> {pidfile}; echo $$ >> {pidfile}; wait']
    with pytest.raises(subprocess.TimeoutExpired):
        runner._run_children({"a": cmd, "b": cmd}, parallel=True, timeout_s=1.0)
    pids = [int(x) for x in pidfile.read_text().split()]
    assert len(pids) == 4
    for pid in pids:  # all gone (or zombies awaiting their dead parent's reaper)
        state = Path(f"/proc/{pid}/stat")
        assert not state.exists() or state.read_text().split()[2] == "Z", pid


def test_core_isolation_still_holds():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        mod = importlib.import_module("test_extras_isolated")
    finally:
        sys.path.remove(str(ROOT / "tests"))
    mod.test_core_never_imports_extras()


def test_extra_environment_is_ready():
    """Only meaningful in the extra's own environment (extras/fleming2020/.venv)."""
    pytest.importorskip("pyNN")
    pytest.importorskip("neuron")
    if not fetch.is_fetched():
        pytest.skip("upstream not fetched")
    import runner
    assert runner.check() == []


def _live_lines(path):
    """Lines outside triple-quoted blocks and not comments."""
    inside, out = False, []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        q = line.count('"""')
        if not inside and q == 0 and not line.strip().startswith("#"):
            out.append((n, line))
        if q % 2:
            inside = not inside
    return out


@needs_upstream
def test_patched_scripts_never_write_to_the_filesystem_root():
    for script in ("run_CBG_Model_Amplitude_Modulation_Controller.py", "run_CBG_Model_to_SS.py"):
        bad = [n for n, l in _live_lines(fetch.UPSTREAM / script) if '"/Simulation_Output_Results' in l]
        assert bad == [], f"{script} lines {bad}"
    live = [l for _, l in _live_lines(fetch.UPSTREAM / "run_CBG_Model_Amplitude_Modulation_Controller.py")]
    assert sum("OUTPUT_ROOT+" in l for l in live) == 7  # 1 per-call write, 4 csv, LFP, DBS signal


def test_drop_boundary_repeats_restores_the_time_base():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    import runner
    fs, f0 = runner.FS_HZ, 130.0
    true = np.sin(2 * np.pi * f0 * np.arange(int(4.8 * fs)) / fs)
    # rebuild the DBS script's stream: a 4040-sample first chunk, then 40-sample chunks that each
    # start with the previous chunk's last sample again
    chunks, i = [true[:4040]], 4040
    while i < true.size:
        chunks.append(np.concatenate(([true[i - 1]], true[i:i + 40])))
        i += 40
    stream = np.concatenate(chunks)
    fixed, n = runner.drop_boundary_repeats(stream)
    assert n == len(chunks) - 1 and np.array_equal(fixed, true)
    spec = runner.psd(stream * 1e3)  # mV in
    f, p = np.array(spec["freq_hz"]), np.array(spec["psd_V2_per_hz"])
    assert f[np.argmax(p)] == 130.0


def test_drop_boundary_repeats_refuses_an_unexpected_stream():
    np = pytest.importorskip("numpy")
    import runner
    with pytest.raises(RuntimeError):
        runner.drop_boundary_repeats(np.random.default_rng(0).normal(size=9740))
