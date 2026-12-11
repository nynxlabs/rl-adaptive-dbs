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
    assert names == ["0001-runnable-dbs-off.patch", "0002-pulse-schedule.patch", "0003-external-stepping.patch",
                     "0004-checkpoints.patch"]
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


def test_steady_state_ignores_unapplied_patches_to_the_dbs_scripts_only(tmp_path, monkeypatch):
    """A steady state never reads the DBS scripts: a new patch touching only them doesn't make it
    stale, a new patch touching anything else does, and a changed applied patch always does."""
    import runner
    applied = tmp_path / "applied.json"
    pdir = tmp_path / "patches"
    pdir.mkdir()
    a = pdir / "0001-a.patch"
    a.write_text("--- a/Global_Variables.py\n+++ b/Global_Variables.py\n")
    monkeypatch.setattr(fetch, "PATCHES", pdir)
    monkeypatch.setattr(fetch, "APPLIED", applied)
    applied.write_text(json.dumps({"sha256": fetch.patch_digest(), "patches": ["0001-a.patch"]}))
    dbs_only = pdir / "0002-dbs.patch"
    dbs_only.write_text("--- a/%s\n+++ b/%s\n" % (runner.DBS_SCRIPT, runner.DBS_SCRIPT))
    assert not fetch.patches_current() and fetch.patches_current_except(runner.DBS_SCRIPTS)
    other = pdir / "0003-other.patch"
    other.write_text("--- a/Global_Variables.py\n+++ b/Global_Variables.py\n")
    assert not fetch.patches_current_except(runner.DBS_SCRIPTS)
    other.unlink()
    a.write_text(a.read_text() + "\n")
    assert not fetch.patches_current_except(runner.DBS_SCRIPTS)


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


@needs_upstream
def test_workdir_is_absolute_so_paths_survive_the_scripts_cwd(tmp_path, monkeypatch):
    import runner
    monkeypatch.chdir(tmp_path)
    out = runner.workdir(Path("runs") / "x")
    assert out.is_absolute() and out == (tmp_path / "runs" / "x").resolve()


def test_only_pulse_runs_may_change_the_recording_rate(tmp_path):
    import runner
    # refused before anything runs: the controller's beta filter is unstable away from 0.5 ms
    with pytest.raises(ValueError, match="only pulse-schedule runs"):
        runner.run(tmp_path / "x", tmp_path / "ss.bin", 0.0, rec_interval_ms=0.1)
    assert not (tmp_path / "x").exists()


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


def test_drop_boundary_repeats_at_any_sampling_rate():
    np = pytest.importorskip("numpy")
    import runner
    fs = 10_000.0
    true = np.random.default_rng(1).normal(size=int(3.0 * fs))
    first, chunk = int(2020 * fs / 1000), int(20 * fs / 1000)
    chunks, i = [true[:first]], first
    while i < true.size:
        chunks.append(np.concatenate(([true[i - 1]], true[i:i + chunk])))
        i += chunk
    fixed, n = runner.drop_boundary_repeats(np.concatenate(chunks), fs)
    assert n == len(chunks) - 1 and np.array_equal(fixed, true)


def test_drop_boundary_repeats_fills_a_missing_start_with_nan():
    np = pytest.importorskip("numpy")
    import runner
    # what a 10 kHz run gives: index 0 a placeholder, then the first real sample at 0.5 ms (the
    # samples at 0.1-0.4 ms are missing), and a padding copy at the end of every 20 ms chunk
    fs, missing = 10_000.0, 4
    true = np.random.default_rng(2).normal(size=int(3.0 * fs))
    rec = np.concatenate((true[:1], true[1 + missing:]))       # what the recorder holds
    first, chunk = int(2020 * fs / 1000) - missing, int(20 * fs / 1000)
    chunks, i = [rec[:first]], first
    while i < rec.size:
        chunks.append(np.concatenate(([rec[i - 1]], rec[i:i + chunk])))
        i += chunk
    fixed, n = runner.drop_boundary_repeats(np.concatenate(chunks), fs)
    assert n == len(chunks) - 1 and fixed.size == true.size
    assert np.isnan(fixed[1:1 + missing]).all()
    keep = ~np.isnan(fixed)
    assert np.array_equal(fixed[keep], true[keep])             # every real sample at its true time


def test_rec_interval_must_fit_the_grids():
    import runner
    for ok in (0.1, 0.5, 0.01, 1.0):
        runner.check_rec_interval(ok)
    for bad in (0.0, -0.1, 0.015, 0.03, 0.15, 3.0):
        with pytest.raises(ValueError):
            runner.check_rec_interval(bad)


def _schedule(**over):
    s = {"onsets_ms": [100.0, 200.0, 207.69], "amplitude_mA": 1.0, "phase1_ms": 0.06,
         "interphase_ms": 0.07, "phase2_ms": 0.48, "phase2_ratio": 0.125}
    return {**s, **over}


def test_schedule_checks_refuse_what_the_patch_cannot_play():
    import runner
    runner.check_schedule(_schedule(), 1000.0)
    for bad, rt in ((_schedule(amplitude_mA=0.0), 1000.0), (_schedule(amplitude_mA=3.5), 1000.0),
                    (_schedule(phase1_ms=0.0), 1000.0), (_schedule(phase2_ms=0.475), 1000.0),
                    (_schedule(phase2_ratio=1.5), 1000.0), (_schedule(onsets_ms=[]), 1000.0),
                    (_schedule(onsets_ms=[200.0, 100.0]), 1000.0),
                    (_schedule(onsets_ms=[100.0, 100.5]), 1000.0),   # second pulse inside the first
                    (_schedule(onsets_ms=[5.0]), 1000.0),            # before the DBS grid starts
                    (_schedule(), 207.9)):                           # last pulse runs past the end
        with pytest.raises(ValueError):
            runner.check_schedule(bad, rt)
    with pytest.raises(ValueError):  # a schedule replaces the controller: never both
        runner.run(Path("/nonexistent"), Path("/nonexistent"), 2.5, schedule=_schedule(), runtime_ms=1000.0)


@needs_upstream
def test_steady_state_key_ignores_dbs_script_patches(tmp_path, monkeypatch):
    import shutil
    import runner
    # a copy, so a simulation starting from .upstream/ meanwhile never sees the edits
    copy = tmp_path / "upstream"
    shutil.copytree(fetch.UPSTREAM, copy, symlinks=True, ignore=shutil.ignore_patterns("x86_64"))
    monkeypatch.setattr(runner, "UPSTREAM", copy)
    key = runner._ss_key(0)
    assert key == runner._ss_key(0) and key != runner._ss_key(1)
    for name, same in ((runner.DBS_SCRIPT, True), (runner.SS_SCRIPT, False)):
        path = copy / name
        orig = path.read_bytes()
        path.write_bytes(orig + b"\n# edited\n")
        assert (runner._ss_key(0) == key) is same, name
        path.write_bytes(orig)
    # a file a patch creates is untracked (git apply), yet still part of the key
    extra = tmp_path / "patches"
    extra.mkdir()
    for p in fetch.patches():
        (extra / p.name).write_bytes(p.read_bytes())
    (extra / "0099-new-file.patch").write_text("--- /dev/null\n+++ b/new_data.txt\n@@ -0,0 +1 @@\n+x\n")
    monkeypatch.setattr(fetch, "PATCHES", extra)
    (copy / "new_data.txt").write_text("x\n")
    with_new = runner._ss_key(0)
    (copy / "new_data.txt").write_text("y\n")
    assert runner._ss_key(0) != with_new


@needs_upstream
def test_pulse_patch_replaces_the_controller_train():
    live = "".join(l for _, l in _live_lines(fetch.UPSTREAM / "run_CBG_Model_Amplitude_Modulation_Controller.py"))
    assert "os.environ.get('FLEMING_PULSE_SCHEDULE')" in live
    assert "and not pulse_schedule_file:" in live  # the controller never rewrites a scheduled train
    assert "os.environ.get('FLEMING_REC_INTERVAL_MS', 0.5)" in live


def test_dlep_panel_builds_the_papers_protocol():
    pytest.importorskip("numpy")
    from extras.fleming2020 import dlep_panel
    plan = dlep_panel.schedule({})
    s, ev = plan["schedule"], plan["events"]
    assert len(ev["lf"]) == 120 and len(ev["hf"]) == 30
    assert len(s["onsets_ms"]) == 120 + 30 * 11
    assert ev["lf"][1] - ev["lf"][0] == pytest.approx(100.0)
    first_burst = s["onsets_ms"][120:131]
    assert first_burst[1] - first_burst[0] == pytest.approx(1000 / 130, abs=0.01)
    second_burst_start = s["onsets_ms"][131]
    assert second_burst_start - first_burst[-1] == pytest.approx(100.0, abs=0.01)
    assert s["phase2_ratio"] == pytest.approx(0.06 / 0.48)
    assert plan["runtime_ms"] % 20 == 0 and plan["runtime_ms"] > ev["hf"][-1] + 95
    assert max(ev["sham"]) + 95 < min(s["onsets_ms"])  # sham epochs end before any pulse


def test_dlep_panel_refuses_unknown_config_keys():
    pytest.importorskip("numpy")
    from extras.fleming2020 import dlep_panel
    with pytest.raises(ValueError, match="lf_pulse"):
        dlep_panel.schedule({"lf_pulse": 20})


def test_script_output_is_streamed_with_timestamps_and_killed_on_timeout(tmp_path, monkeypatch):
    import runner
    boot = tmp_path / "boot.py"  # stands in for _boot.py: prints, then runs forever unless told not to
    boot.write_text("import sys, time\nprint('step one')\nif sys.argv[2] == 'hang':\n    time.sleep(60)\nprint('done')\n")
    monkeypatch.setattr(runner, "BOOT", boot)
    log = tmp_path / "ok.log"
    runner._run_script("fast", tmp_path, 0, {}, log, timeout_s=30)
    lines = log.read_text().splitlines()
    assert [l.split("] ", 1)[1] for l in lines] == ["step one", "done"]
    assert all(l.startswith("[") and "s] " in l for l in lines)
    log = tmp_path / "hang.log"
    with pytest.raises(subprocess.TimeoutExpired):
        runner._run_script("hang", tmp_path, 0, {}, log, timeout_s=1.0)
    text = log.read_text()
    assert "step one" in text and "runner: killed (timeout after" in text  # unbuffered: progress before the kill survives


def test_a_resumed_stepper_skips_the_calls_done_then_steps_every_call():
    import stepper  # noqa: PLC0415

    st = stepper.Stepper.__new__(stepper.Stepper)   # no pipes or NEURON: only the loop hooks
    st._resume, st.resumed_k, st._resume_loaded = {"dir": "x"}, 2, False
    loaded = []
    st.resume_loop = loaded.append
    assert [st.skip_call(i, {"i": i}) for i in range(6)] == [True, True, True, False, False, False]
    assert loaded == [{"i": 3}]          # the state goes back once, before the first new call
    fresh = stepper.Stepper.__new__(stepper.Stepper)
    fresh._resume, fresh._resume_loaded = None, False
    assert not any(fresh.skip_call(i, {}) for i in range(3))


def _mod_block(src, name):
    m = re.search(r"\b" + name + r"\b[^{\n]*\{", src)
    if not m:
        return ""
    i, depth = m.end(), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        i += 1
    return src[m.end():i - 1]


def _carried_assigned(mod_text):
    """ASSIGNED variables SaveState misses that carry a value into the next step: not RANGE, ion,
    POINTER or GLOBAL, read in BREAKPOINT but never set there (so set by the state update)."""
    src = re.sub(r"COMMENT.*?ENDCOMMENT", "", re.sub(r":[^\n]*", "", mod_text), flags=re.S)
    if "NET_RECEIVE" in src:                      # SaveState keeps the whole parameter array
        return set()
    neuron = _mod_block(src, "NEURON")
    declared = set(re.findall(r"\w+", " ".join(re.findall(
        r"\b(?:RANGE|NONSPECIFIC_CURRENT|ELECTRODE_CURRENT|GLOBAL|POINTER|USEION)\b([^\n]*)", neuron))))
    names = re.sub(r"\([^)]*\)|<[^>]*>", "", _mod_block(src, "ASSIGNED"))   # drop units and limits
    assigned = set(re.findall(r"[A-Za-z_]\w*", names)) - {"v", "t", "dt", "celsius", "area", "diam"}
    bp = re.sub(r"\bSOLVE\s+\w+(\s+METHOD\s+\w+)?", "", _mod_block(src, "BREAKPOINT"))
    set_here = set(re.findall(r"^\s*(\w+)\s*=", bp, re.M))
    read = set(re.findall(r"\w+", re.sub(r"^\s*\w+\s*=", "", bp, flags=re.M)))
    return {a for a in assigned - declared if a in read and a not in set_here}


def test_carried_assigned_scan_finds_the_thalamic_pattern():
    mod = ("NEURON { SUFFIX x\n USEION na WRITE ina\n RANGE g }\nASSIGNED { v ina m_inf h_inf }\n"
           "STATE { h }\nBREAKPOINT { SOLVE s METHOD cnexp\n ina = g*m_inf*h*v }\n"
           "DERIVATIVE s { rates(v)\n h' = (h_inf - h) }\n")
    assert _carried_assigned(mod) == {"m_inf"}
    assert _carried_assigned(mod.replace("RANGE g", "RANGE g, m_inf")) == set()
    assert _carried_assigned(mod + "NET_RECEIVE (w) { }\n") == set()


@needs_upstream
def test_every_carried_assigned_value_is_recomputed_after_a_restore():
    import stepper  # noqa: PLC0415
    found = {}
    for mod in sorted(fetch.UPSTREAM.glob("*.mod")):
        carried = _carried_assigned(mod.read_text())
        if carried:
            suffix = re.search(r"\b(?:SUFFIX|POINT_PROCESS)\s+(\w+)", mod.read_text()).group(1)
            found[suffix] = carried
    assert found == {name: set(v[1]) for name, v in stepper.CARRIED_ASSIGNED.items()}


@needs_upstream
def test_a_restored_thalamic_cell_steps_on_exactly_with_the_recompute():
    pytest.importorskip("neuron")
    lib = fetch.UPSTREAM / "x86_64" / ".libs" / "libnrnmech.so"
    if not lib.exists():
        pytest.skip("mechanisms not compiled (run install.sh)")
    code = r'''
import sys
sys.path.insert(0, sys.argv[2])
from neuron import h
import stepper
h.nrn_load_dll(sys.argv[1])
s = h.Section(name="thal")
for m in ("thalamic_i_leak", "thalamic_i_na_k", "thalamic_i_t"):
    s.insert(m)
stim = h.IClamp(s(0.5)); stim.delay, stim.dur, stim.amp = 5, 1e9, 0.002
h.dt = 0.01
def run(n):
    for _ in range(n):
        h.fadvance()
def trace(n):
    out = []
    for _ in range(n):
        h.fadvance(); out.append(s(0.5).v)
    return out
h.finitialize(-65); run(3000)
ss = h.SaveState(); ss.save()
straight = trace(3000)
out = {}
for recompute in (False, True):
    h.finitialize(-65); ss.restore()
    if recompute:
        assert stepper.recompute_carried_assigned() == 2
    out[recompute] = trace(3000)
print(out[True] == straight, out[False] == straight)
'''
    res = subprocess.run([sys.executable, "-c", code, str(lib), str(HERE)], capture_output=True, text=True,
                         timeout=120, cwd=HERE)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split()[-2:] == ["True", "False"], res.stdout


def test_a_restored_spike_source_keeps_its_place_only_with_set_state():
    """One PyNN VecStim, saved mid-train and restored the way a resume does it (the script re-plays
    every source after the restore): with set_state the spikes after the restore match the
    unbroken run; without it the re-play queues the next spike a second time."""
    pytest.importorskip("neuron")
    pynn = pytest.importorskip("pyNN")
    lib = Path(pynn.__file__).parent / "neuron" / "nmodl" / "x86_64" / ".libs" / "libnrnmech.so"
    if not lib.exists():
        pytest.skip("PyNN mechanisms not compiled (run install.sh)")
    code = r'''
import sys
from neuron import h
h.load_file("stdrun.hoc")
h.nrn_load_dll(sys.argv[1])
times = h.Vector([3.3, 7.1, 7.9, 12.4, 15.05, 21.7, 22.2, 30.6])
vs = h.VecStim()
if not hasattr(vs, "set_state"):
    print("NOACCESSORS"); sys.exit(0)
vs.play(times)
out = h.Vector(); nc = h.NetCon(vs, None); nc.record(out)
h.dt = 0.025
h.finitialize(-65)
h.continuerun(10.0)
ss = h.SaveState(); ss.save(); place = (vs.get_index(), vs.get_etime())
h.continuerun(40.0)
straight = [x for x in out if x > 10.0]
res = {}
for put_back in (True, False):
    h.finitialize(-65); ss.restore(); out.resize(0)
    vs.play(times)                      # as the script does after loading a state
    if put_back:
        vs.set_state(*place)
    h.continuerun(40.0)
    res[put_back] = [x for x in out if x > 10.0]
print("RESULT", res[True] == straight, res[False] == straight)
'''
    res = subprocess.run([sys.executable, "-c", code, str(lib)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    if "NOACCESSORS" in res.stdout:
        pytest.skip("PyNN's VecStim has no checkpoint accessors (run install.sh)")
    line = next(l for l in res.stdout.splitlines() if l.startswith("RESULT"))
    assert line.split()[1:] == ["True", "False"], res.stdout
