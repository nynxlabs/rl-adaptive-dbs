# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Fast checks for the Fleming 2020 glue. Tests that need the fetched code skip without it."""
import hashlib
import importlib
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
    assert imports <= {"__future__", "json", "os", "subprocess", "pathlib"}, imports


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
                {"dbs_on": {"amplitude_mA": 2.5, "frequency_Hz": 100, "pulse_width_us": 60}}):
        with pytest.raises(ValueError):
            panels._settings(bad)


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
