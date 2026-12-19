# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Biswas & An 2024's controller comparison (arXiv 2407.17756, §IV) on the twin, many seeds at once.

    twin/.venv/bin/python -I twin/studies/biswas2024.py run --root <checkout with adapters/ and controllers/>
        --out DIR [--controllers off open_loop onoff_lif dual_lif dual_lif_reset] [--seed-start 0]
        [--seeds 16] [--dtype f64+cableds|f64|f32] [--duration-s 30] [--variants FILE.json]
    twin/.venv/bin/python -I twin/studies/biswas2024.py summary --root R --out DIR [--json F]
    twin/.venv/bin/python -I twin/studies/biswas2024.py compare --root R --out DIR --neuron RUNS
        --neuron-seeds 0-4 [--held-out-final COMMIT] [--json F]
    twin/.venv/bin/python -I twin/studies/biswas2024.py gaps --root R --out DIR [--json F]
    twin/.venv/bin/python -I twin/studies/biswas2024.py grid --root R --out DIR [--repeat-of DIR] [--json F]
    twin/.venv/bin/python -I twin/studies/biswas2024.py replay --root R --neuron RUNS --neuron-seeds 0-4

The design and the parity test are pre-registered in PARITY.md § Biswas & An 2024 on the twin; the gap
tests (``--variants``) in studies/README.md § Biswas & An 2024: gap tests.

The scenario, the controllers and the measures are the core's (``adapters.scenarios.biswas2024``, written
from the paper only), imported from ``--root`` unchanged. The run mirrors the plant runner
(``run_scenario`` with ``impedance_mode="current"``, as ``biswas2024.run_one``): a 6 s steady state at the
script's bias (0.245 nA), the drive from the steady state on (0.245 nA unless a variant sets ``high_nA``),
2.02 s DBS off to the first call, then one call per 20 ms for 30 s. A controller reads the script's beta
ARV (mV; ``to_uV`` 1000) from the end of the previous step and commands mu (mA); the tissue gets
I = mu clipped to 0..3 mA (current control, Z = 0.5 kOhm). Each copy becomes a core ``ScenarioResult``
with the plant runner's row semantics (stimulation on, 130 Hz, 60 us, the delivered amplitude) and is
scored by the core's ``measures()`` with the same seed's DBS-off and open-loop copies.

``run`` writes one chunk, ``DIR/seeds<a>-<b>/`` (``table.npz``, ``table.json``), skips a finished one,
and checkpoints like ``selftuning.py`` (pawtrace's store, every 30 min of wall time; the same command
resumes a stopped chunk bit for bit; SIGUSR1/SIGTERM checkpoint and exit 75).

``replay`` is a development check that needs no twin: it feeds each NEURON run's logged ARV through the
controllers this runner builds and compares their commands with the logged ones, call by call.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

TWIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TWIN_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selftuning as st  # noqa: E402  (the Table 2 runner: precision names, the paper-only root check)

SS_MS = 6000.0
HIGH_NA = 0.245
PERIOD_S = 0.02
DURATION_S = 30.0
FREQ_HZ, PW_MS = 130.0, 0.06
TO_UV = 1000.0
LABELS = ("off", "open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")
FIRST_PASS = "first-pass"
# The panels' config (.pawtrace/papers/biswas2024/panels/dual-lif.yaml) as the NEURON runs used it.
CONFIG = {"to_uV": TO_UV, "signal_units": "mV",
          "variants": {"dual_lif_reset": {"base": "dual_lif", "decrease": "reset"}}}
BASES = {"onoff_lif": {"base": "onoff_lif"}, "dual_lif": {"base": "dual_lif"},
         "dual_lif_reset": {"base": "dual_lif", "decrease": "reset"}}
LIF_KEYS = {"tau_m_s", "r_ohm", "i_mA", "law", "decrease", "amp_start_mA", "amplitude_range_mA"}
RUNNER_KEYS = {"high_nA"}
# held-out judgment: the pre-registered twin seeds (PARITY.md § Biswas & An 2024 on the twin)
JUDGMENT_SEEDS = range(100, 132)
VERDICT = "VERDICT-heldout.json"


# ---------------------------------------------------------------- copies and controllers


def label_str(c, s, variant=None):
    return "%s/%d" % (c, s) if variant in (None, FIRST_PASS) else "%s/%d@%s" % (c, s, variant)


def parse_label(x):
    """(controller, seed, variant); a first-pass label has no ``@``."""
    base, _, variant = str(x).partition("@")
    c, s = base.split("/")
    return c, int(s), variant or FIRST_PASS


def variants_of(a):
    """[(name, set, controllers)]; without --variants, one first pass of --controllers."""
    if not a.variants:
        return [(FIRST_PASS, {}, list(a.controllers))]
    with open(a.variants) as fh:
        spec = json.load(fh)
    out, seen = [], set()
    for v in spec:
        name, sets = v["name"], dict(v.get("set") or {})
        if name in seen or "/" in name or "@" in name:
            raise SystemExit("variant names must be unique, without '/' or '@': %r" % name)
        seen.add(name)
        bad = set(sets) - LIF_KEYS - RUNNER_KEYS
        if bad:
            raise SystemExit("variant %s: unknown settings %s (LIF: %s; runner: %s)" % (
                name, sorted(bad), sorted(LIF_KEYS), sorted(RUNNER_KEYS)))
        if name == FIRST_PASS and sets:
            raise SystemExit("the first-pass variant takes no settings")
        ctrls = list(v.get("controllers") or a.controllers)
        unknown = set(ctrls) - set(LABELS)
        if unknown:
            raise SystemExit("variant %s: unknown controllers %s" % (name, sorted(unknown)))
        if set(sets) & LIF_KEYS and set(ctrls) & {"off", "open_loop"}:
            raise SystemExit("variant %s: LIF settings don't apply to off or open_loop" % name)
        out.append((name, sets, ctrls))
    if FIRST_PASS not in seen:
        raise SystemExit("a variants file carries the in-batch first pass (name %r)" % FIRST_PASS)
    return out


def make_controller(bz, label, sets=None):
    """The core's controller for ``label`` with the panels' config, and a variant's LIF settings over it."""
    lif = {k: v for k, v in (sets or {}).items() if k in LIF_KEYS}
    if not lif:
        return bz.make_controller(label, CONFIG)
    key = label + "+variant"
    return bz.make_controller(key, {**CONFIG, "variants": {key: {**BASES[label], **lif}}})


def make_controllers(bz, labels, vsets):
    ctrls = []
    for (c, _s, _v), sets in zip(labels, vsets):
        ctrl = make_controller(bz, c, sets)
        ctrl.reset(0)  # (run_scenario resets with controller_seed(seed); the LIF and constant ignore it)
        ctrls.append(ctrl)
    return ctrls


# The controllers' state between calls: LifController's reset() sets k, amp, _x1 and last, act() changes
# them; ConstantAmplitude has none. A checkpoint records the attribute names and refuses others.
STATE = {"LifController": ("k", "amp", "_x1"), "ConstantAmplitude": ()}


def controller_state(c):
    name = type(c).__name__
    last = getattr(c, "last", None)
    return dict(cls=name, attrs=sorted(vars(c)), last=None if last is None else last.to_dict(),
                **{k: getattr(c, k) for k in STATE[name]})


def load_controller_state(ctrls, states):
    if len(ctrls) != len(states):
        raise SystemExit("checkpoint holds %d controllers, this run %d" % (len(states), len(ctrls)))
    for c, s in zip(ctrls, states):
        if type(c).__name__ != s["cls"] or sorted(vars(c)) != s["attrs"]:
            raise SystemExit("controller %s carries other state than the checkpoint's" % c.label)
        for k in STATE[s["cls"]]:
            setattr(c, k, s[k])
        if "last" in vars(c):
            c.last = None if s["last"] is None else sys.modules[type(c).__module__].LifStep(**s["last"])


# ---------------------------------------------------------------- results and measures


def result_of(bz, fs, label, seed, x1_in, mu, amp, beta_end, high_nA=HIGH_NA, complete=True):
    """A copy's records as the core's ScenarioResult, row by row as ``run_scenario`` logs them."""
    sc = bz.scenario(DURATION_S, "high")
    n = len(amp)
    steps = {col: [None] * n for col in fs.COLUMNS}
    t = np.arange(n) * PERIOD_S
    steps.update(
        t_s=list(t), t_end_s=list(t + PERIOD_S), x1_in=list(x1_in), x1_in_uV=list(np.asarray(x1_in) * TO_UV),
        target_in_uV=[bz.TARGET_UV] * n, mu_raw_mA=list(mu), mu_mA=list(mu), z_kohm=[bz.Z_E_KOHM] * n,
        drive=["high"] * n, delivered_mA=list(amp), stim_on=[True] * n, stim_amplitude=list(amp),
        frequency_hz=[FREQ_HZ] * n, pulse_width_ms=[PW_MS] * n, beta_end=list(beta_end),
        beta_end_uV=list(np.asarray(beta_end) * TO_UV), target_end_uV=[bz.TARGET_UV] * n)
    settings = {"impedance_mode": "current", "z0_kohm": bz.Z_E_KOHM, "signal_map": {}, "to_uV": TO_UV,
                "duration_s": n * PERIOD_S, "control_period_s": PERIOD_S, "high_nA": high_nA}
    return fs.ScenarioResult(run_id="twin-%s-s%d" % (label, seed), scenario=sc, seed=seed, controller={},
                             settings=settings, plant={"class": "twin"}, steps=steps, complete=complete)


def root_modules(root, allow_code=False):
    sys.path.insert(0, st.paper_only_root(root, allow_code))
    from adapters.scenarios import biswas2024 as bz
    from adapters.scenarios import fleming2020_selftuning as fs
    return bz, fs


def twin_measures(root, out, allow_code=False):
    """{(variant, seed): {controller: measures}} over every chunk in ``out``. A variant without its own
    DBS-off or open-loop copies is scored with those of the same seed at the same drive: the first
    pass's at its drive, else the one variant at that drive that ran them."""
    bz, fs = root_modules(root, allow_code)
    res, drive = {}, {}
    for path in sorted(glob.glob(os.path.join(out, "seeds*", "table.npz"))):
        with np.load(path) as z:
            labels = [parse_label(x) for x in z["labels"]]
            hi = z["high_nA"] if "high_nA" in z.files else np.full(len(labels), HIGH_NA)
            arr = {k: z[k] for k in REC}  # each npz read decompresses the whole array: once per chunk
            for i, (c, s, v) in enumerate(labels):
                if (v, s, c) in res:
                    raise SystemExit("%s/%d@%s is in two chunks" % (c, s, v))
                if drive.setdefault((v, s), float(hi[i])) != float(hi[i]):
                    raise SystemExit("variant %s has two drive levels" % v)
                res[(v, s, c)] = result_of(bz, fs, c, s, arr["x1_in"][i], arr["mu"][i], arr["amp"][i],
                                           arr["beta_end"][i], float(hi[i]))
    out_m = {}
    for v, s in sorted({(v, s) for v, s, _ in res}):
        group = {c: r for (vv, ss, c), r in res.items() if vv == v and ss == s}
        for ref in ("off", "open_loop"):
            if ref not in group:
                group[ref] = reference(res, drive, v, s, ref)
        out_m[(v, s)] = bz.measures(group)
    return out_m


def reference(res, drive, v, s, ref):
    """The DBS-off or open-loop copy that scores variant ``v`` on seed ``s``: same seed, same drive."""
    have = sorted(vv for vv, ss, c in res if ss == s and c == ref and drive[(vv, ss)] == drive[(v, s)])
    if FIRST_PASS in have:
        return res[(FIRST_PASS, s, ref)]
    if len(have) != 1:
        raise SystemExit("%s/%d@%s: %s copies at %.4g nA to score it with: %s" % (
            ref, s, v, "no" if not have else "several", drive[(v, s)], have))
    return res[(have[0], s, ref)]


def neuron_measures(root, runs, seeds, labels=LABELS, allow_code=False):
    """{seed: {controller: measures}} from the plant runner's saved runs."""
    bz, fs = root_modules(root, allow_code)
    out = {}
    for s in seeds:
        group = {}
        for c in labels:
            path = os.path.join(runs, "biswas30s-high-%s-s%d.json" % (c, s))
            r = fs.load_result(path)
            if not r.complete:
                raise SystemExit("%s is not a finished run" % path)
            group[c] = r
        out[s] = bz.measures(group)
    return out


# ---------------------------------------------------------------- the twin run


def _git(path, *args):
    return subprocess.run(["git", "-C", path] + list(args), capture_output=True, text=True).stdout


def code_state(root):
    """The code a run depends on: the twin worktree's HEAD and whether its tracked code differs from it,
    and the --root checkout's HEAD and whether its adapters/ or controllers/ differ (tracked or new files):
    they supply the scenario, the controllers and the measures."""
    head = _git(TWIN_DIR, "rev-parse", "HEAD").strip()
    dirty = _git(TWIN_DIR, "status", "--porcelain", "--untracked-files=no", "--", ".").strip()
    root_dirty = _git(root, "status", "--porcelain", "--untracked-files=all", "--", "adapters", "controllers").strip()
    return dict(twin_commit=head, twin_dirty=bool(dirty), root_commit=_git(root, "rev-parse", "HEAD").strip(),
                root_dirty=bool(root_dirty))


def run_key(a, labels, plan, jax):
    code = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(TWIN_DIR, "fleming_twin", "*.py"))) + [
            os.path.abspath(__file__), os.path.join(TWIN_DIR, "studies", "selftuning.py")]:
        code.update(os.path.relpath(p, TWIN_DIR).encode() + b"\0")
        with open(p, "rb") as fh:
            code.update(fh.read() + b"\0")
    return dict(dtype=a.dtype, labels=[label_str(*l) for l in labels], plan=[[n, s, c] for n, s, c in plan],
                duration_s=a.duration_s, twin_code_sha256=code.hexdigest(),
                root_commit=_git(a.root, "rev-parse", "HEAD").strip(),
                root_diff_sha256=hashlib.sha256((_git(a.root, "diff", "HEAD") + _git(
                    a.root, "status", "--porcelain", "--untracked-files=all")).encode()).hexdigest(),
                jax=jax.__version__, backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                kernel_env={k: os.environ.get(k) for k in ("FLEMING_TWIN_BLK", "FLEMING_TWIN_WARPS")})


REC = ("x1_in", "mu", "amp", "beta_end")


def free_gb(path):
    """Free disk (GB) on the filesystem that holds ``path`` (or its nearest existing parent)."""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free / 1e9


def low_disk(a):
    return a.min_free_gb > 0 and free_gb(a.out) < a.min_free_gb


def save_run(folder, tw, loop, ctrls, rec, mus, k, wall, resumed):
    from fleming_twin import checkpoint as ckpt
    s = dict(k=k, wall_s=wall, resumed=resumed, twin=ckpt.save_twin(tw, folder), loop=ckpt.save_loop(loop, folder),
             controllers=[controller_state(c) for c in ctrls])
    np.savez(os.path.join(folder, "runner.npz"), mus=mus, **{name: v[:, :k + 1] for name, v in rec.items()})
    with open(os.path.join(folder, "runner.json"), "w") as fh:
        json.dump(s, fh)


def run(a):
    bz, fs = root_modules(a.root, a.allow_code_root)
    from adapters.interface import Observation
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, checkpoint as ckpt, network, precision
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    out = os.path.join(a.out, "seeds%d-%d" % (seeds[0], seeds[-1]))
    if os.path.exists(os.path.join(out, "table.json")):
        with open(os.path.join(out, "table.json")) as fh:
            done = json.load(fh)
        want = dict(dtype=a.dtype, duration_s=a.duration_s,
                    variants=[dict(name=nm, set=sets, controllers=cs) for nm, sets, cs in variants_of(a)])
        other = [k for k, v in want.items() if done.get(k) != v]
        if other:
            raise SystemExit("%s is done with another %s: use another --out" % (out, " and ".join(other)))
        print("done already: %s" % out)
        return
    if low_disk(a):
        raise SystemExit("refusing to start: %.1f GB free under %s, below --min-free-gb %g" % (
            free_gb(a.out), a.out, a.min_free_gb))
    plan = variants_of(a)
    labels, vsets = [], []
    for name, sets, ctrls in plan:
        for c in ctrls:
            for s in seeds:
                labels.append((c, s, name))
                vsets.append(sets)
    B = len(labels)
    prec = precision.parse(a.dtype)
    dtype = prec["input"]
    if prec.cable_ds and jax.default_backend() != "gpu":
        print("note: no GPU, so the double-single cable kernel runs in Pallas' interpret mode (slow); "
              "--dtype f64 runs plain JAX", file=sys.stderr, flush=True)
    store = lane = ck = stop = pck = None
    if not a.no_checkpoints:
        try:
            from pawtrace import checkpoint as pck
        except ImportError:
            print("note: no pawtrace in this environment, so no checkpoints (uv sync in twin/ brings it)",
                  file=sys.stderr, flush=True)
    if pck is not None:
        store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s,
                            every_steps=a.checkpoint_every_steps, keep=a.checkpoint_keep, fresh=a.fresh)
        lane_name = "biswas.%s.%s" % (os.path.basename(os.path.normpath(a.out)), os.path.basename(out))
        lane = store.lane("".join(ch if ch.isalnum() or ch in "._+=-" else "_" for ch in lane_name),
                          key=run_key(a, labels, plan, jax))
        try:
            ck = lane.latest()
        except pck.KeyMismatch as e:
            raise SystemExit("%s: its checkpoints were made with other settings or code (%s); --fresh starts over" % (out, e))
    code0 = code_state(a.root)  # what the run imported; checked again at the end
    ctrls = make_controllers(bz, labels, vsets)
    high = np.array([float(sets.get("high_nA", HIGH_NA)) for sets in vsets])
    n = int(round(a.duration_s / PERIOD_S))
    if abs(n * PERIOD_S - a.duration_s) > 1e-9:
        raise SystemExit("--duration-s must be a whole number of 20 ms calls")
    rec = {k: np.zeros((B, n)) for k in REC}
    t0 = time.time()
    if ck is None:
        ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
        ss.advance_to(int(round(SS_MS / network.DT)))
        print("steady states: %d, %.0f s wall; %d copies" % (ss.B, time.time() - t0, B), flush=True)
        # one noise key per seed, as the Table 2 runner (no membrane noise after the steady state anyway)
        tw = batch.copies(ss, [seeds.index(s) for _, s, _ in labels],
                          jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for _, s, _ in labels]))
        del ss
        tw.bias = jnp.asarray(high, dtype)  # the drive holds from the steady state on
        loop = batch.ClosedLoop(tw, SS_MS)
        obs = loop.start()
        mus = np.zeros(B)
        k0, wall0, resumed = 0, 0.0, []
    else:
        s_ = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, s_["twin"])
        loop = ckpt.load_loop(tw, ck.path, s_["loop"])
        if loop.train.ss_ms != SS_MS or tw.B != B or s_["k"] != ck.step:
            raise SystemExit("checkpoint %s doesn't fit this run" % ck.id)
        load_controller_state(ctrls, s_["controllers"])
        with np.load(ck.file("runner.npz")) as z:
            mus = z["mus"].copy()
            for name in rec:
                rec[name][:, :ck.step + 1] = z[name]
        obs = dict(beta=loop.history["beta"][-1])
        k0, wall0, resumed = ck.step + 1, s_["wall_s"], s_["resumed"] + [ck.step]
        lane.resumed(ck)
        print("resumed after call %d of %d from checkpoint %s (%.0f s wall before)" % (ck.step, n, ck.id, wall0), flush=True)
    if lane is not None:
        stop = ckpt.StopRequest().install()
    low = False
    for k in range(k0, n):
        t = k * PERIOD_S
        rec["x1_in"][:, k] = obs["beta"]
        for i, c in enumerate(ctrls):
            o = Observation(t_start_s=t - PERIOD_S, t_end_s=t, values={"beta_arv": rec["x1_in"][i, k:k + 1]}, specs={})
            cmd = c.act(o)
            if cmd.amplitude is not None:
                mus[i] = float(cmd.amplitude)
        amp = np.clip(mus, 0.0, 3.0)  # current control: I = mu, the plant's 0..3 mA range
        obs = loop.step(amp)
        rec["mu"][:, k], rec["amp"][:, k], rec["beta_end"][:, k] = mus, amp, obs["beta"]
        if k % 250 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0 + wall0), flush=True)
        if k % 25 == 0 and low_disk(a):
            low = True
            if lane is None:
                raise SystemExit("stopping after call %d: under %g GB free, and no checkpoints" % (k, a.min_free_gb))
        if lane is not None and k < n - 1 and (stop.requested or low or lane.due(k)):
            t1 = time.time()
            try:
                with lane.save(k) as folder:
                    save_run(folder, tw, loop, ctrls, rec, mus, k, time.time() - t0 + wall0, resumed)
            except Exception as e:  # a periodic save that fails costs a checkpoint, not the run
                if stop.requested or low:
                    raise
                print("checkpoint after call %d failed (%s: %s); going on" % (k, type(e).__name__, e), flush=True)
                continue
            print("checkpoint after call %d: %.1f s" % (k, time.time() - t1), flush=True)
            if stop.requested or low:
                lane.close()
                why = ("signal %s" % stop.signum) if stop.requested else ("under %g GB free disk" % a.min_free_gb)
                print("stopped (%s) after call %d; the same command resumes" % (why, k), flush=True)
                sys.exit(ckpt.EXIT_CHECKPOINTED)
    wall = time.time() - t0 + wall0
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "table.tmp.npz"), labels=np.array([label_str(*l) for l in labels]),
                        high_nA=high, **rec)
    os.replace(os.path.join(out, "table.tmp.npz"), os.path.join(out, "table.npz"))
    code1 = code_state(a.root)
    meta = dict(kind="biswas2024-twin", dtype=a.dtype, seeds=seeds, **code0, code_changed_during_run=code1 != code0,
                duration_s=a.duration_s, wall_s=wall, copies=B, root=os.path.abspath(a.root), reading=a.reading,
                controllers=[c.describe() for c in ctrls[:: max(1, len(seeds))]],
                variants=[dict(name=nm, set=sets, controllers=cs) for nm, sets, cs in plan],
                variants_file=os.path.abspath(a.variants) if a.variants else None,
                jax=jax.__version__, backend=jax.default_backend(), device=jax.devices()[0].device_kind)
    if store is not None:
        meta["resumed_after_calls"] = resumed
        meta["checkpoints"] = pck.provenance(store, store.session)
    with open(os.path.join(out, "table.tmp.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(os.path.join(out, "table.tmp.json"), os.path.join(out, "table.json"))
    if lane is not None:
        lane.finish()
    print("wall %.0f s -> %s" % (wall, out))


# ---------------------------------------------------------------- summary and compare

# (metric, controllers, delta rule): the pre-registered primary numbers (PARITY.md § Biswas & An 2024)
PRIMARY = (
    ("beta_mean_uV", ("off", "open_loop", "onoff_lif", "dual_lif", "dual_lif_reset"), "B"),
    ("amp_mean_mA", ("onoff_lif", "dual_lif", "dual_lif_reset"), "A"),
    ("power_pct_pulse", ("onoff_lif", "dual_lif", "dual_lif_reset"), "P"),
    ("mse_pct_rectified", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset"), "MSE"),
    ("se_printed_uW_pulse", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset"), "SE"),
)
SECONDARY = (
    ("mse_pct_signed", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")),
    ("power_uW_pulse", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")),
    ("power_uW_envelope", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")),
    ("se_suppression_uW_pulse", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")),
    ("se_printed_pct_of_open_loop", ("open_loop", "onoff_lif", "dual_lif", "dual_lif_reset")),
    ("amp_min_mA", ("onoff_lif", "dual_lif", "dual_lif_reset")),
    ("amp_max_mA", ("onoff_lif", "dual_lif", "dual_lif_reset")),
    ("amp_increases", ("onoff_lif", "dual_lif", "dual_lif_reset")),
    ("amp_decreases", ("dual_lif", "dual_lif_reset")),
)


def delta(rule, neuron_mean, neuron_off_beta):
    if rule == "B":
        return max(0.15 * abs(neuron_mean), 0.05 * neuron_off_beta)
    if rule == "A":
        return max(0.15 * abs(neuron_mean), 0.1)
    if rule == "P":
        return 0.25 * abs(neuron_mean)
    if rule == "MSE":
        return max(0.25 * abs(neuron_mean), 5.0)
    if rule == "SE":
        return 0.25 * abs(neuron_mean)
    raise ValueError(rule)


def column(ms, metric, c):
    return np.array([m[c][metric] for m in ms], float)


def summary(a):
    tm = twin_measures(a.root, a.out, a.allow_code_root)
    rows = []
    print("%-14s %-15s %-28s %5s %12s %10s" % ("variant", "controller", "metric", "seeds", "mean", "sd"))
    for v in sorted({v for v, _ in tm}, key=lambda x: (x != FIRST_PASS, x)):
        ms = [m for (vv, _), m in sorted(tm.items()) if vv == v]
        for metric, cs, *_ in PRIMARY + SECONDARY:
            for c in cs:
                if c not in ms[0]:
                    continue
                x = column(ms, metric, c)
                sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
                rows.append(dict(variant=v, controller=c, metric=metric, n=len(x), mean=float(np.mean(x)), sd=sd,
                                 seeds=[s for (vv, s) in sorted(tm) if vv == v], values=list(map(float, x))))
                print("%-14s %-15s %-28s %5d %12.5g %10.3g" % (v, c, metric, len(x), np.mean(x), sd))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(out=os.path.abspath(a.out), rows=rows), fh, indent=1)


def seed_range(text):
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def compare(a):
    from parity.stats import welch_ci, verdict
    nseeds = seed_range(a.neuron_seeds)
    held = [s for s in nseeds if s >= 5]
    chunks = []
    for path in sorted(glob.glob(os.path.join(a.out, "seeds*", "table.json"))):
        with open(path) as fh:
            chunks.append(json.load(fh))
    if not chunks:
        raise SystemExit("no finished chunk in %s" % a.out)
    dtypes = {c["dtype"] for c in chunks}
    if len(dtypes) != 1:
        raise SystemExit("chunks of mixed precision: %s" % sorted(dtypes))
    if any(c["variants"] != [dict(name=FIRST_PASS, set={}, controllers=list(LABELS))] for c in chunks):
        raise SystemExit("compare takes the first pass of all five controllers only")
    vpath = os.path.join(a.out, VERDICT)
    tseeds = sorted(s for c in chunks for s in c["seeds"])
    judged = bool(held) or any(s in JUDGMENT_SEEDS for s in tseeds)
    # the judgment itself: NEURON 5-9 against twin 100-131 in double-single, once; any other look at the
    # held-out NEURON seeds or the judgment's twin seeds (the float64 spot check, all 10 NEURON seeds
    # pooled, development seeds against the judgment run) only after it, with its verdict file
    primary = (judged and nseeds == list(range(5, 10)) and tseeds == list(JUDGMENT_SEEDS)
               and dtypes == {"f64+cableds"} and not a.after_verdict)
    if judged:
        if not a.held_out_final:
            raise SystemExit("held-out NEURON seeds (5-9) or the judgment's twin seeds (%d-%d): only with "
                             "--held-out-final <frozen twin commit>" % (JUDGMENT_SEEDS[0], JUDGMENT_SEEDS[-1]))
        now = code_state(a.root)
        for c in chunks:
            bad = [k for k in ("twin_dirty", "root_dirty", "code_changed_during_run") if c.get(k, True)]
            if not c["twin_commit"].startswith(a.held_out_final) or bad:
                raise SystemExit("a chunk ran on twin %s (%s), not the frozen %s, clean" % (
                    c["twin_commit"][:12], ", ".join(bad) or "other commit", a.held_out_final))
            if c["root_commit"] != now["root_commit"] or now["root_dirty"]:
                raise SystemExit("--root is not the clean checkout the run used (%s): the measures come from it" % (
                    c["root_commit"][:12]))
        if primary and os.path.exists(vpath):
            raise SystemExit("%s exists: the held-out judgment has run (judged once)" % vpath)
        if not primary:
            if not a.after_verdict:
                raise SystemExit("this look at held-out data isn't the judgment (NEURON 5-9, twin %d-%d, f64+cableds): "
                                 "it comes after it, with --after-verdict <its %s>" % (
                                     JUDGMENT_SEEDS[0], JUDGMENT_SEEDS[-1], VERDICT))
            with open(a.after_verdict) as fh:
                v0 = json.load(fh)
            if v0.get("kind") != "biswas2024_twin_vs_neuron" or not v0.get("judgment") or \
                    not v0.get("twin_commit", "").startswith(a.held_out_final):
                raise SystemExit("%s is not the judgment's verdict for twin %s" % (a.after_verdict, a.held_out_final))
    tm = twin_measures(a.root, a.out, a.allow_code_root)
    twin = [m for (_, _), m in sorted(tm.items())]
    ref = list(neuron_measures(a.root, a.neuron, nseeds, allow_code=a.allow_code_root).values())
    off_b = float(np.mean(column(ref, "beta_mean_uV", "off")))
    rows = []
    for group, table in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for metric, cs, *rule in table:
            for c in cs:
                x, y = column(twin, metric, c), column(ref, metric, c)
                diff, lo, hi = welch_ci(x, y)
                dl = delta(rule[0], float(np.mean(y)), off_b) if rule else None
                v = verdict(lo, hi, dl) if dl is not None else "report"
                rows.append(dict(group=group, metric=metric, controller=c, twin_mean=float(x.mean()),
                                 twin_sd=float(x.std(ddof=1)), neuron_mean=float(y.mean()),
                                 neuron_sd=float(y.std(ddof=1)), diff=float(diff), lo=float(lo), hi=float(hi),
                                 delta=dl, verdict=v))
    prim = [r for r in rows if r["group"] == "primary"]
    overall = "pass" if all(r["verdict"] == "pass" for r in prim) else (
        "fail" if any(r["verdict"] == "fail" for r in prim) else "inconclusive")
    res = dict(kind="biswas2024_twin_vs_neuron", judgment=primary, overall=overall, neuron_seeds=nseeds,
               twin_seeds=sorted(s for _, s in tm), twin_dtype=chunks[0]["dtype"], twin_commit=chunks[0]["twin_commit"],
               root_commit=chunks[0]["root_commit"], held_out_final=a.held_out_final, after_verdict=a.after_verdict,
               wall_s=[c["wall_s"] for c in chunks], copies=[c["copies"] for c in chunks], rows=rows)
    if primary:  # locked before anything is shown, so a failure after this can't leave an unlocked look
        with open(vpath, "x") as fh:
            json.dump(res, fh, indent=1)
    print("twin %s, %d seeds; NEURON seeds %s%s" % (res["twin_dtype"], len(twin), a.neuron_seeds,
                                                    " (the held-out judgment)" if primary else ""))
    for r in rows:
        print("%-9s %-26s %-15s twin %-10.4g ref %-10.4g diff %+.3g  CI90 [%+.3g, %+.3g]  delta %-8s %s" % (
            r["group"], r["metric"], r["controller"], r["twin_mean"], r["neuron_mean"], r["diff"], r["lo"], r["hi"],
            "-" if r["delta"] is None else "%.3g" % r["delta"], r["verdict"]))
    print("overall (%d primary): %s" % (len(prim), overall))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


# ---------------------------------------------------------------- gap tests (phase 2)

# The paper's printed values (§IV text; spec claim.mse, claim.power, claim.se). Dual reset is compared
# with the dual's. Open loop's 0.13 % MSE is a bar label only and isn't used.
PRINTED = {("mse_pct_rectified", "onoff_lif"): 11.0, ("mse_pct_rectified", "dual_lif"): 30.0,
           ("power_pct_pulse", "onoff_lif"): 81.0, ("power_pct_pulse", "dual_lif"): 44.0,
           ("se_printed_uW_pulse", "open_loop"): 1.8, ("se_printed_uW_pulse", "onoff_lif"): 6.5,
           ("se_printed_uW_pulse", "dual_lif"): 8.57}
GAP_METRICS = ("mse_pct_rectified", "power_pct_pulse", "se_printed_uW_pulse")
LIF = ("onoff_lif", "dual_lif", "dual_lif_reset")
QUESTIONS = (("B1", "tau_m unit (gap.lif_tau_unit)"), ("B2", "Eq. (2) law (gap.lif_law)"),
             ("B3", "starting current (gap.lif_initial)"), ("B4", "cortical drive (gap.beta_drive)"))
PESD_OFF_UV = 0.18  # PESD's parkinsonian ARV (ledger gap.pesd): picks B4's matched level


def printed(metric, c):
    return PRINTED.get((metric, "dual_lif" if c == "dual_lif_reset" else c))


def gap_judge(metric, c, fp, var, sd, paper):
    """One reading against the in-batch first pass on one number: the Fleming gap tests' row
    (``gaptests.judge``), with the in-batch first pass's seed sd as the threshold."""
    fp, var = np.asarray(fp, float), np.asarray(var, float)
    d = var - fp
    fm, vm = float(fp.mean()), float(var.mean())
    lf = abs(math.log(fm / paper)) if fm > 0 else math.inf
    lv = abs(math.log(vm / paper)) if vm > 0 else math.inf
    return dict(kind=metric.split("_")[0], cell=c, n=int(fp.size), paper=paper, first=fm, variant=vm,
                diff=float(d.mean()), diff_sd=float(d.std(ddof=1)) if d.size > 1 else 0.0, sd=sd,
                matters=bool(abs(d.mean()) > sd), closer=bool(lv < lf), log_first=lf, log_variant=lv)


def gaps(a):
    import gaptests as gt  # the pre-registered verdict rule, shared with the Fleming gap tests
    tm = twin_measures(a.root, a.out, a.allow_code_root)
    seeds = sorted(s for v, s in tm if v == FIRST_PASS)
    if len(seeds) < 2:
        raise SystemExit("no in-batch first pass with 2+ seeds in %s" % a.out)
    variants = sorted({v for v, _ in tm if v != FIRST_PASS})
    for v in variants:
        if sorted(s for vv, s in tm if vv == v) != seeds:
            raise SystemExit("variant %s ran on other seeds than the first pass" % v)
    fp = [tm[(FIRST_PASS, s)] for s in seeds]

    def numbers(extra_ol=False):
        out = [(m, c) for m in GAP_METRICS for c in LIF if printed(m, c) is not None]
        return out + ([("se_printed_uW_pulse", "open_loop")] if extra_ol else [])

    def sd_of(m, c):
        return float(column(fp, m, c).std(ddof=1))

    report = dict(out=os.path.abspath(a.out), seeds=seeds, questions={})
    print("in-batch first pass, %d seeds (twin seeds %d-%d):" % (len(seeds), seeds[0], seeds[-1]))
    for m, c in numbers(True):
        x = column(fp, m, c)
        print("  %-22s %-15s mean %8.3f  sd %6.3f   printed %s" % (m, c, x.mean(), x.std(ddof=1), printed(m, c)))
    for q, title in QUESTIONS:
        results = {}
        for v in [v for v in variants if v.startswith(q + "-")]:
            vs = [tm[(v, s)] for s in seeds]
            results[v] = [gap_judge(m, c, column(fp, m, c), column(vs, m, c), sd_of(m, c), printed(m, c))
                          for m, c in numbers(q == "B4") if c in vs[0]]
        extra = None
        if q == "B4" and results:
            offs = {v: float(np.mean(column([tm[(v, s)] for s in seeds], "beta_mean_uV", "off"))) for v in results}
            pick = min(offs, key=lambda v: abs(offs[v] - PESD_OFF_UV))
            extra = dict(off_beta_uV={v: round(x, 4) for v, x in offs.items()},
                         first_pass_off_beta_uV=float(np.mean(column(fp, "beta_mean_uV", "off"))), pesd_matched=pick)
        if not results:
            print("== %s %s: no runs ==\n" % (q, title))
            report["questions"][q] = dict(title=title, verdict="not run")
            continue
        lines = None if extra is None else [
            "DBS-off mean beta (uV): first pass %.4f; %s; PESD-matched (nearest %.2f uV): %s" % (
                extra["first_pass_off_beta_uV"], ", ".join("%s %.4f" % kv for kv in extra["off_beta_uV"].items()),
                PESD_OFF_UV, extra["pesd_matched"])]
        report["questions"][q] = dict(gt.print_question("%s %s" % (q, title), results, lines), extra=extra)
    # re-scores of the first pass (no new runs)
    rs_q = {}
    rs_q["B5"] = ("dual decrease: ramp (first pass) vs reset (gap.lif_decrease)", {"B5-reset": [
        gap_judge(m, "dual_lif", column(fp, m, "dual_lif"), column(fp, m, "dual_lif_reset"), sd_of(m, "dual_lif"),
                  printed(m, "dual_lif")) for m in GAP_METRICS]})
    rs_q["B6"] = ("MSE error: rectified (first pass) vs signed (gap.mse_error)", {"B6-signed": [
        gap_judge("mse_pct_rectified", c, column(fp, "mse_pct_rectified", c), column(fp, "mse_pct_signed", c),
                  sd_of("mse_pct_rectified", c), printed("mse_pct_rectified", c)) for c in LIF]})
    se_forms = {"B7-%s-%s" % (num, den): "se_%s_%s" % (num, den) for num in ("printed", "suppression")
                for den in ("uW_pulse", "uW_envelope", "pct_of_open_loop", "fraction_of_open_loop")}
    se_forms.pop("B7-printed-uW_pulse")
    rs_q["B7"] = ("SE reading: printed numerator over uW pulse (first pass) vs the other seven (gap.se_reading)", {
        name: [gap_judge("se_printed_uW_pulse", c, column(fp, "se_printed_uW_pulse", c), column(fp, key, c),
                         sd_of("se_printed_uW_pulse", c), printed("se_printed_uW_pulse", c))
               for c in ("open_loop",) + LIF] for name, key in se_forms.items()})
    for q, (title, results) in rs_q.items():
        report["questions"][q] = dict(gt.print_question("%s %s (re-score)" % (q, title), results), rescore=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=1)


# ---------------------------------------------------------------- the drive x ramp map

# studies/README.md § Biswas & An 2024: drive x ramp sensitivity map. The four headline numbers, then
# the ones reported beside them; signed MSE and dual reset are scored against the printed MSE and dual.
GRID_HEADLINE = (("power_pct_pulse", "onoff_lif"), ("power_pct_pulse", "dual_lif"),
                 ("mse_pct_rectified", "onoff_lif"), ("mse_pct_rectified", "dual_lif"))
GRID_OTHER = (("se_printed_uW_pulse", "open_loop"), ("se_printed_uW_pulse", "onoff_lif"),
              ("se_printed_uW_pulse", "dual_lif"), ("mse_pct_signed", "onoff_lif"), ("mse_pct_signed", "dual_lif"),
              ("power_pct_pulse", "dual_lif_reset"), ("mse_pct_rectified", "dual_lif_reset"),
              ("se_printed_uW_pulse", "dual_lif_reset"))
GRID_INFO = (("beta_mean_uV", "off"), ("amp_mean_mA", "onoff_lif"), ("amp_mean_mA", "dual_lif"))
TAU_FIRST = 5.0  # the first pass's tau_m (s): the controllers' default, as the panels run them


def grid_printed(metric, c):
    return printed("mse_pct_rectified" if metric == "mse_pct_signed" else metric, c)


def variant_sets(out):
    """{variant: its settings} from the chunks' table.json."""
    sets = {}
    for path in sorted(glob.glob(os.path.join(out, "seeds*", "table.json"))):
        with open(path) as fh:
            for v in json.load(fh)["variants"]:
                if sets.setdefault(v["name"], v["set"]) != v["set"]:
                    raise SystemExit("variant %s has other settings in %s" % (v["name"], path))
    return sets


def grid_cell(ms, metric, c):
    x = column(ms, metric, c)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    row = dict(metric=metric, controller=c, mean=m, sd=sd, values=list(map(float, x)))
    paper = grid_printed(metric, c)
    if paper is not None:
        d = abs(m - paper)
        row.update(printed=paper, hit=bool(d <= sd), near=bool(d <= 2 * sd), log_ratio=math.log(m / paper) if m > 0 else None)
    return row


def grid(a):
    """Every cell of the map with its hits (pre-registered rule); no ranking, no best cell."""
    tm = twin_measures(a.root, a.out, a.allow_code_root)
    sets = variant_sets(a.out)
    seeds = sorted(s for v, s in tm if v == FIRST_PASS)
    cells = sorted(((float(sets[v].get("high_nA", HIGH_NA)), float(sets[v].get("tau_m_s", TAU_FIRST)), v)
                    for v in {v for v, _ in tm}), key=lambda x: (x[2] == FIRST_PASS, x[0], x[1]))
    report = dict(out=os.path.abspath(a.out), seeds=seeds, rule="hit: |mean - printed| <= seed sd; near: <= 2 sd",
                  cells=[])
    print("drive x ramp map, twin seeds %s (%d); hit = |mean - printed| <= seed sd, near = within 2 sd" % (
        ",".join(map(str, seeds)) if len(seeds) < 5 else "%d-%d" % (seeds[0], seeds[-1]), len(seeds)))
    print("every cell in grid order; headline: on-off power (81), dual power (44), on-off MSE (11), dual MSE (30)")
    for hi, tau, v in cells:
        vs = sorted(s for vv, s in tm if vv == v)
        if vs != seeds:
            raise SystemExit("variant %s ran on seeds %s, the first pass on %s" % (v, vs, seeds))
        ms = [tm[(v, s)] for s in seeds]
        head = [grid_cell(ms, m, c) for m, c in GRID_HEADLINE]
        other = [grid_cell(ms, m, c) for m, c in GRID_OTHER]
        info = [grid_cell(ms, m, c) for m, c in GRID_INFO]
        n_hit = sum(r["hit"] for r in head)
        report["cells"].append(dict(variant=v, high_nA=hi, tau_m_s=tau, headline=head, other=other, info=info,
                                    headline_hits=n_hit, hits_all_four=n_hit == 4,
                                    headline_near=sum(r["near"] for r in head)))
        print("\n%s  drive %.4f nA, tau_m %g s: headline hits %d of 4, near %d of 4%s" % (
            v, hi, tau, n_hit, sum(r["near"] for r in head), "  (hits all four)" if n_hit == 4 else ""))
        for r in head + other + info:
            mark = "" if "printed" not in r else "  printed %-6g %s" % (
                r["printed"], "HIT" if r["hit"] else "near" if r["near"] else "-")
            print("  %-20s %-15s %9.3f +- %-7.3f%s" % (r["metric"], r["controller"], r["mean"], r["sd"], mark))
    print("\ncells hitting all four headline numbers: %d of %d" % (
        sum(c["hits_all_four"] for c in report["cells"]), len(report["cells"])))
    if a.repeat_of:
        report["repeat"] = grid_repeat(tm, sets, twin_measures(a.root, a.repeat_of, a.allow_code_root),
                                       variant_sets(a.repeat_of), seeds)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=1)


def grid_repeat(tm, sets, old, old_sets, seeds):
    """The pre-registered run check: cells with the same settings as another run's variants (the gap
    tests' first pass and B4 levels), per seed, on every number the map reports."""
    rows = []
    for v, st_ in sorted(sets.items()):
        twins = [w for w, ws in old_sets.items() if ws == st_]
        if not twins:
            continue
        for s in seeds:
            if (twins[0], s) not in old:
                continue
            for m, c in GRID_HEADLINE + GRID_OTHER + GRID_INFO:
                x, y = tm[(v, s)][c][m], old[(twins[0], s)][c][m]
                rows.append(dict(variant=v, other=twins[0], seed=s, metric=m, controller=c, diff=float(x - y)))
    worst = max(rows, key=lambda r: abs(r["diff"])) if rows else None
    print("\nrepeat check: %d numbers in %d cells against the earlier run; identical: %d; largest difference %s" % (
        len(rows), len({r["variant"] for r in rows}), sum(r["diff"] == 0 for r in rows),
        "none" if worst is None else "%.3g (%s %s, %s, seed %d)" % (
            worst["diff"], worst["metric"], worst["controller"], worst["variant"], worst["seed"])))
    return dict(rows=rows, identical=sum(r["diff"] == 0 for r in rows), n=len(rows))


# ---------------------------------------------------------------- replay (development check)


def replay(a):
    """Each NEURON run's logged ARV through the controllers this runner builds: the commands must match the
    logged ones call by call (the controllers and their settings are the plant runner's)."""
    bz, fs = root_modules(a.root, a.allow_code_root)
    from adapters.interface import Observation
    worst = 0.0
    for s in seed_range(a.neuron_seeds):
        for c in LABELS:
            r = fs.load_result(os.path.join(a.neuron, "biswas30s-high-%s-s%d.json" % (c, s)))
            ctrl = make_controller(bz, c)
            ctrl.reset(0)
            if ctrl.describe() != r.controller:
                raise SystemExit("%s/%d: the controller differs from the run's: %s vs %s" % (
                    c, s, ctrl.describe(), r.controller))
            x1 = r.column("x1_in")
            # the call-0 input of a constant controller isn't logged (no `last`): read the end-of-step
            # ARV of the step before, as the controller saw it
            prev = np.concatenate([[np.nan], r.column("beta_end")[:-1]])
            mu_log = r.column("mu_mA")
            amp_log = r.column("delivered_mA")
            mus = []
            for k in range(r.n_steps):
                x = x1[k] if np.isfinite(x1[k]) else prev[k]
                vals = np.array([x]) if np.isfinite(x) else np.array([])
                cmd = ctrl.act(Observation(t_start_s=k * PERIOD_S - PERIOD_S, t_end_s=k * PERIOD_S,
                                           values={"beta_arv": vals}, specs={}))
                mus.append(cmd.amplitude)
            mus = np.array(mus, float)
            d_mu = float(np.max(np.abs(mus - mu_log)))
            d_amp = float(np.max(np.abs(np.clip(mus, 0, 3) - amp_log)))
            # the controller's input is the previous step's end-of-step ARV
            d_in = float(np.nanmax(np.abs(x1[1:] - r.column("beta_end")[:-1]))) if np.isfinite(x1[1:]).any() else 0.0
            worst = max(worst, d_mu, d_amp)
            print("%-15s s%d  steps %d  max|mu - log| %.3g  max|I - log| %.3g  max|x1_in(k) - beta_end(k-1)| %.3g" % (
                c, s, r.n_steps, d_mu, d_amp, d_in))
    print("worst %.3g: %s" % (worst, "exact" if worst == 0.0 else "DIFFERS"))
    if worst != 0.0:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, help="repo checkout holding adapters/ and controllers/ (paper-only)")
    r.add_argument("--out", required=True)
    r.add_argument("--controllers", nargs="*", default=list(LABELS))
    r.add_argument("--seed-start", type=int, default=0)
    r.add_argument("--seeds", type=int, default=16)
    r.add_argument("--dtype", default=st.DEFAULT_DTYPE, type=st.dtype_arg,
                   help="f64+cableds (default), f64 (the float64 spot check) or f32")
    r.add_argument("--duration-s", type=float, default=DURATION_S)
    r.add_argument("--reading", default="first-pass", help="label stored in the chunk's table.json")
    r.add_argument("--variants", help="JSON list of variants run in one batch ({name, set, controllers?}); "
                                      "it carries the in-batch first pass (name 'first-pass')")
    r.add_argument("--checkpoint-every-s", type=float, default=1800.0)
    r.add_argument("--checkpoint-every-steps", type=int, default=0)
    r.add_argument("--checkpoint-keep", type=int, default=2, help="checkpoints kept (newest first)")
    r.add_argument("--min-free-gb", type=float, default=0.0,
                   help="refuse to start, or checkpoint and exit 75, under this much free disk (0: off)")
    r.add_argument("--fresh", action="store_true")
    r.add_argument("--no-checkpoints", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--json")
    c = sub.add_parser("compare")
    c.add_argument("--root", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--neuron", required=True, help="the plant runner's runs/biswas2024")
    c.add_argument("--neuron-seeds", required=True, help="a-b; seeds 5-9 are the held-out set")
    c.add_argument("--held-out-final", help="the frozen twin commit the held-out judgment runs on")
    c.add_argument("--after-verdict", help="the judgment's VERDICT-heldout.json: required for any other look at "
                                           "held-out data (the float64 spot check, all 10 NEURON seeds pooled)")
    c.add_argument("--json")
    g = sub.add_parser("gaps", help="the phase-2 gap tests on a --variants run (studies/README.md)")
    g.add_argument("--root", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--json")
    m = sub.add_parser("grid", help="the drive x ramp sensitivity map (studies/README.md)")
    m.add_argument("--root", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--repeat-of", help="an earlier run's out dir (the gap tests) for the run check")
    m.add_argument("--json")
    p = sub.add_parser("replay")
    p.add_argument("--root", required=True)
    p.add_argument("--neuron", required=True)
    p.add_argument("--neuron-seeds", required=True)
    for q in (r, s, c, g, m, p):
        q.add_argument("--allow-code-root", action="store_true")
    a = ap.parse_args()
    {"run": run, "summary": summary, "compare": compare, "gaps": gaps, "grid": grid, "replay": replay}[a.cmd](a)


if __name__ == "__main__":
    main()
