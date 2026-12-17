# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2 of the self-tuning paper (its three 130 s scenarios) on the twin, many seeds at once.

    twin/.venv/bin/python twin/studies/selftuning.py run --root <repo checkout with the selftuning
        controllers> --out DIR [--scenarios s1 s2 s3] [--controllers ...] [--low 0.218 ...]
        [--seed-start 0] [--seeds 4] [--dtype f64+cableds|f64|f32] [--duration-s 130]
    twin/.venv/bin/python twin/studies/selftuning.py summary --out DIR

Sensitivity variants (the gap tests, twin/studies/README.md § Gap tests): ``run --set key=JSON ...
--variant NAME`` runs every copy under one variant; ``run --variants FILE.json`` runs several in one
batch (copies = variants x labels), each a dict ``{"name", "set", "scenarios"?, "controllers"?,
"low"?, "borrow_off"?}``. A variant copy's label ends in ``@NAME``, which ``parse_label`` refuses, so
``summary``/``rescore.py`` can't mix it into a first-pass table; ``gaptests.py reruns`` scores them.
Without --set/--variant/--variants the run is the first pass, unchanged.

``run`` writes one chunk, ``DIR/seeds<a>-<b>/`` (``table.npz``, ``table.json``), and skips a chunk
that is already there, so a long study is several short jobs (seed ranges) that can stop and
restart between chunks. ``summary`` pools every chunk in DIR.

Checkpoints (pawtrace's store, ``DIR/checkpoints/seeds<a>-<b>/``, or ``pawtrace run``'s): a chunk saves
its full state (the twin, the loop, the controllers, the records so far) every
``--checkpoint-every-s`` (default 30 min of wall time) after a controller call, keeps the newest two,
and deletes them once ``table.json`` is written. Run the same command after a stop and the chunk
resumes from its newest checkpoint, bit for bit (``parity/resume_check.py``); ``--fresh`` starts over.
A checkpoint made with other settings or code (the key: labels, variants, precision, twin and runner
source, the --root commit and diff, JAX, backend and device) is refused. SIGUSR1 or SIGTERM asks the
run to checkpoint after the current call and exit 75 (``fleming_twin.checkpoint.StopRequest``); a
second signal stops it at once. Only the controller loop saves, and the signals are caught only there:
a stop during the steady state or the 2.02 s pre-roll ends the run at once and the chunk starts over.
A queue can't pass --fresh to one chunk: ``env PAWTRACE_CHECKPOINTS_FRESH=1`` starts every chunk over.
A venv without pawtrace runs without checkpoints (with a note); ``uv sync`` brings it.

Mirrors ``adapters.scenarios.fleming2020_selftuning.run_scenario`` with ``FlemingPlant`` (the
controllers and the scenarios come from ``--root``, unchanged): a 6 s steady state at the script's
bias (0.245 nA), the first drive level set from the steady state on, 2.02 s DBS off to the first
call, then one call per 20 ms. The controller sees the script's beta ARV (mV, x1000 for uV) and
commands mu (mA); the tissue gets mu Z0 / Z(t), Z at the step's start, clipped to 0..3 mA. The drive
for [t_k, t_k+1) follows the scenario (high = 0.245 nA; low = each --low, scenario 2's only). Scores
as ``score()``: relative signed MSE of the end-of-step ARV against the target at the step's end, as
% of the same seed's DBS-off run (scenario 3 has none: scenario 1's, scored against scenario 3's
target, as Table 2's ``dbs_off_from``); pulse power Z I^2 f PW (uW) averaged over every step.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SS_MS = 6000.0
HIGH_NA = 0.245
PERIOD_S = 0.02
FREQ_HZ, PW_MS = 130.0, 0.06
OFF_FROM = {"s3": "s1"}
FIRST_PASS = "first-pass"
# --set keys: the controller's (passed to make_controller over {"to_uV": 1000}) and the runner's own.
CONTROLLER_KEYS = {"tau_theta_s", "sigma", "theta0", "control_period_s", "integrator", "amplitude_range_mA",
                   "error", "rectify", "read", "to_uV", "signal_units", "amplitude_units"}
RUNNER_KEYS = {"impedance_mode", "z0_kohm", "high_nA", "control_period_s", "read", "settle_s"}


DTYPES = ("f32", "f64", "f64+cableds")
# The study runs' default precision: the double-single cable (the maintainers, dec 17 2026; PARITY.md
# § Double-single cable). Float64 is one flag away (--dtype f64); each study keeps a float64 spot check.
DEFAULT_DTYPE = "f64+cableds"


def dtype_arg(spec):
    """--dtype: one of DTYPES (a ``mixed:`` prefix is accepted), stored by its canonical name."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from fleming_twin import precision
    try:
        name = precision.parse(spec).name
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    if name not in DTYPES:
        raise argparse.ArgumentTypeError("%s: the Table 2 runs take %s" % (spec, ", ".join(DTYPES)))
    return name


SEAL = "SEALED"


def seal(out):
    """Mark a study sealed: its runs may be stored but not scored until step (c) has passed
    (the maintainers' rule for the Table 2 rerun, dec 11; twin/studies/README.md)."""
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, SEAL)
    if not os.path.exists(path):
        with open(path, "w") as fh:
            fh.write("Sealed: no scores, tables or comparisons until step (c) has a verdict. Unseal with\n"
                     "--unseal <stats.py compare --json output> showing a pass for this run's precision.\n")


def check_unsealed(out, verdict_path):
    """Refuse to score a sealed study unless ``verdict_path`` is a step (c) twin-vs-NEURON pass at the
    precision every chunk ran in."""
    if not os.path.exists(os.path.join(out, SEAL)):
        return
    if not verdict_path:
        raise SystemExit("%s is sealed until step (c) passes: pass --unseal <verdict.json>" % out)
    with open(verdict_path) as fh:
        v = json.load(fh)
    dtypes = set()
    for path in glob.glob(os.path.join(out, "seeds*", "table.json")):
        with open(path) as fh:
            dtypes.add(json.load(fh)["dtype"])
    if v.get("kind") != "twin_vs_neuron" or v.get("overall") != "pass" or v.get("nseeds", 0) < 16:
        raise SystemExit("not unsealing %s: %s is not a 16-seed step (c) pass (overall %s)" % (out, verdict_path, v.get("overall")))
    if dtypes != {v.get("twin_dtype")}:
        raise SystemExit("not unsealing %s: it ran in %s, the verdict is for %s" % (out, sorted(dtypes), v.get("twin_dtype")))


def paper_only_root(root, allow_code=False):
    """The controllers' checkout, refused when it is a code-stage branch or worktree: these runs are
    the paper-only score for the self-tuning paper, so they must not use code-stage work."""
    import subprocess
    root = os.path.abspath(root)
    branch = subprocess.run(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if not allow_code and ("code" in branch.split("/")[-1].split("-") or os.path.basename(root).endswith("-code")):
        raise SystemExit("refusing %s (branch %s): a code-stage checkout; the paper-only score needs the paper-only "
                         "branch (--allow-code-root only after the paper-only results are frozen)" % (root, branch))
    return root


def level_at(sc, t):
    return [v for t0, v in sc.drive if t0 <= t + 1e-9][-1]


def runs_for(fs, scenarios, controllers, lows, seeds, borrow_off=True):
    """(scenario, low, controller, seed) for every copy; low is None where the drive never goes low.
    A scenario borrowing its DBS-off run (OFF_FROM) gets that scenario's off copy added (unless not
    ``borrow_off``). ``controllers``: one list for every scenario, or {scenario: list}."""
    want = []
    for sid in scenarios:
        sc = fs.SCENARIOS[sid]
        has_low = any(v == "low" for _, v in sc.drive)
        per = controllers.get(sid) if isinstance(controllers, dict) else controllers
        ctrls = list(per or fs.TABLE2_CONTROLLERS[sid])
        for low in (lows if has_low else [None]):
            for c in ctrls:
                want.append((sid, low, c))
        if borrow_off and "off" not in ctrls and sid in OFF_FROM:
            src = OFF_FROM[sid]
            if any(v == "low" for _, v in fs.SCENARIOS[src].drive):
                raise ValueError("a borrowed DBS-off run with a low drive is not supported")
            if (src, None, "off") not in want:
                want.append((src, None, "off"))
    return [(sid, low, c, s) for (sid, low, c) in want for s in seeds]


def parse_set(items):
    """--set key=JSON (a bare word that isn't JSON is taken as a string)."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit("--set wants key=JSON, got %r" % item)
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def check_set(name, sets):
    bad = set(sets) - CONTROLLER_KEYS - RUNNER_KEYS
    if bad:
        raise SystemExit("variant %s: unknown --set keys %s (controller: %s; runner: %s)" % (
            name, sorted(bad), sorted(CONTROLLER_KEYS), sorted(RUNNER_KEYS)))
    if sets.get("impedance_mode", "voltage") not in ("voltage", "current"):
        raise SystemExit("variant %s: impedance_mode is voltage or current" % name)
    settle = sets.get("settle_s", 0.0)
    if not isinstance(settle, (int, float)) or settle < 0 or abs(settle / PERIOD_S - round(settle / PERIOD_S)) > 1e-9:
        raise SystemExit("variant %s: settle_s is extra DBS-off time at the first drive level, >= 0, whole 20 ms" % name)
    m = sets.get("control_period_s", PERIOD_S) / PERIOD_S
    if abs(m - round(m)) > 1e-9 or round(m) < 1:
        raise SystemExit("variant %s: control_period_s must be a whole number of 20 ms calls" % name)


def variants_of(a):
    """[(name or None, set, scenarios, controllers, lows, borrow_off)]; [(None, {}, ...)] is the first pass."""
    if a.variants:
        if a.set or a.variant:
            raise SystemExit("--variants excludes --set and --variant")
        with open(a.variants) as fh:
            spec = json.load(fh)
        out, seen = [], set()
        for v in spec:
            name = v["name"]
            if name in seen or "/" in name or "@" in name:
                raise SystemExit("variant names must be unique, without '/' or '@': %r" % name)
            seen.add(name)
            sets = dict(v.get("set") or {})
            check_set(name, sets)
            if name == FIRST_PASS and sets:
                raise SystemExit("the first-pass variant takes no settings")
            out.append((name, sets, v.get("scenarios", a.scenarios), v.get("controllers", a.controllers),
                        v.get("low", a.low), bool(v.get("borrow_off", False))))
        return out
    sets = parse_set(a.set)
    if sets or (a.variant and a.variant != FIRST_PASS):
        name = a.variant or "set"
        check_set(name, sets)
        return [(name, sets, a.scenarios, a.controllers, a.low, True)]
    return [(None, {}, a.scenarios, a.controllers, a.low, True)]


# The controllers' state between calls (SelfTuningController: reset() sets these, act() changes them);
# everything else in a controller is built the same from its settings. A checkpoint records the
# controller's attribute names too and is refused by a controller with others.
CONTROLLER_STATE = ("k", "theta", "_x1")


def controller_state(c):
    return dict(attrs=sorted(vars(c)), last=None if c.last is None else c.last.to_dict(),
                **{k: getattr(c, k) for k in CONTROLLER_STATE})


def load_controller_state(ctrls, states):
    if len(ctrls) != len(states):
        raise SystemExit("checkpoint holds %d controllers, this run %d" % (len(states), len(ctrls)))
    for c, st in zip(ctrls, states):
        if sorted(vars(c)) != st["attrs"]:
            raise SystemExit("controller %s carries other state than the checkpoint's (%s vs %s)" % (
                c.label, sorted(vars(c)), st["attrs"]))
        for k in CONTROLLER_STATE:
            setattr(c, k, st[k])
        c.last = None if st["last"] is None else sys.modules[type(c).__module__].SelfTuningStep(**st["last"])


def _git(path, *args):
    return subprocess.run(["git", "-C", path] + list(args), capture_output=True, text=True).stdout


def run_key(a, labels, vsets, jax):
    """What a chunk's checkpoints are valid for: every setting that shapes its state, and the code."""
    twin_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(twin_dir, "fleming_twin", "*.py"))) + [os.path.abspath(__file__)]:
        code.update(os.path.relpath(p, twin_dir).encode() + b"\0")
        with open(p, "rb") as fh:
            code.update(fh.read() + b"\0")
    return dict(dtype=a.dtype, labels=[label_str(l, name) for l, (name, _) in zip(labels, vsets)],
                sets={name or "": sets for name, sets in vsets}, duration_s=a.duration_s, mu_max_mA=a.mu_max_ma,
                twin_code_sha256=code.hexdigest(), root_commit=_git(a.root, "rev-parse", "HEAD").strip(),
                root_diff_sha256=hashlib.sha256((_git(a.root, "diff", "HEAD") + _git(
                    a.root, "status", "--porcelain", "--untracked-files=all")).encode()).hexdigest(),
                jax=jax.__version__, backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                kernel_env={k: os.environ.get(k) for k in ("FLEMING_TWIN_BLK", "FLEMING_TWIN_WARPS")})


def save_run(folder, tw, loop, ctrls, rec, mus, k, wall, resumed):
    """A chunk's checkpoint after call k: the twin, the loop, the controllers, the records so far."""
    from fleming_twin import checkpoint as ckpt
    st = dict(k=k, wall_s=wall, resumed=resumed, twin=ckpt.save_twin(tw, folder), loop=ckpt.save_loop(loop, folder),
              controllers=[controller_state(c) for c in ctrls])
    np.savez(os.path.join(folder, "runner.npz"), mus=mus, **{name: v[:, :k + 1] for name, v in rec.items()})
    with open(os.path.join(folder, "runner.json"), "w") as fh:
        json.dump(st, fh)


def run(a):
    sys.path.insert(0, paper_only_root(a.root, a.allow_code_root))
    from adapters.interface import Observation
    from adapters.scenarios import fleming2020_selftuning as fs
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network, precision
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    if a.sealed:
        seal(a.out)
    out = os.path.join(a.out, "seeds%d-%d" % (seeds[0], seeds[-1]))
    if os.path.exists(os.path.join(out, "table.json")):
        with open(os.path.join(out, "table.json")) as fh:
            done = json.load(fh).get("dtype")
        if done != a.dtype:
            raise SystemExit("%s is done in %s, not %s: use another --out" % (out, done, a.dtype))
        print("done already: %s" % out)
        return
    plan = variants_of(a)
    labels, vsets = [], []
    for name, sets, scen, ctrls, lows, borrow in plan:
        for l in runs_for(fs, scen, ctrls, lows, seeds, borrow):
            labels.append(l)
            vsets.append((name, sets))
    prec = precision.parse(a.dtype)
    dtype = prec["input"]  # (the noise, bias and DBS waveform; float64 in f64+cableds)
    if prec.cable_ds and jax.default_backend() != "gpu":
        print("note: no GPU, so the double-single cable kernel runs in Pallas' interpret mode (slow); "
              "--dtype f64 runs plain JAX", file=sys.stderr, flush=True)
    from fleming_twin import checkpoint as ckpt
    store = lane = ck = stop = None
    pck = None
    if not a.no_checkpoints:
        try:
            from pawtrace import checkpoint as pck
        except ImportError:
            print("note: no pawtrace in this environment, so no checkpoints (uv sync in twin/ brings it)",
                  file=sys.stderr, flush=True)
    if pck is not None:
        store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s,
                            every_steps=a.checkpoint_every_steps, keep=2, fresh=a.fresh)
        # unique per --out and chunk, also in a store shared by several runs (pawtrace run's)
        lane_name = "%s.%s" % (os.path.basename(os.path.normpath(a.out)), os.path.basename(out))
        lane = store.lane("".join(ch if ch.isalnum() or ch in "._+=-" else "_" for ch in lane_name),
                          key=run_key(a, labels, vsets, jax))
        try:
            ck = lane.latest()
        except pck.KeyMismatch as e:
            raise SystemExit("%s: its checkpoints were made with other settings or code (%s); --fresh starts over" % (out, e))
    t0 = time.time()
    if ck is None:
        ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
        ss.advance_to(int(round(SS_MS / network.DT)))
        print("steady states: %d, %.0f s wall; %d copies" % (ss.B, time.time() - t0, len(labels)), flush=True)
        # one noise key per seed, the same for every scenario, controller and drive
        tw = batch.copies(ss, [seeds.index(s) for *_, s in labels],
                          jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for *_, s in labels]))
        del ss
    B = len(labels)
    scs = [fs.SCENARIOS[sid] for sid, *_ in labels]
    cfg = {"to_uV": 1000.0}
    if a.mu_max_ma is not None:  # paper-only reading 2: bound the delivered current (the 3 mA clip below), not mu
        cfg["amplitude_range_mA"] = [0.0, a.mu_max_ma]
    ctrls = [fs.make_controller(c, fs.SCENARIOS[sid], {**cfg, **{k: v for k, v in sets.items() if k in CONTROLLER_KEYS}})
             for (sid, _, c, _), (_, sets) in zip(labels, vsets)]
    for c in ctrls:
        c.reset(0)
    # per copy runner settings (the first pass: voltage control at Z0, high = 0.245 nA, a call every 20 ms)
    current = np.array([sets.get("impedance_mode", "voltage") == "current" for _, sets in vsets])
    z0 = np.array([float(sets.get("z0_kohm", fs.Z0_KOHM)) for _, sets in vsets])
    high = [float(sets.get("high_nA", HIGH_NA)) for _, sets in vsets]
    every = np.array([int(round(sets.get("control_period_s", PERIOD_S) / PERIOD_S)) for _, sets in vsets])
    mean_read = [sets.get("read", "latest") == "mean" for _, sets in vsets]

    def drive_bias(t):
        return np.array([hi if level_at(sc, t) == "high" else low for sc, (_, low, _, _), hi in zip(scs, labels, high)])

    # settle_s (gap test G11): extra DBS-off time at the first drive level between the steady state and the
    # 2.02 s pre-roll. One time axis per batch, so every copy of a run shares it.
    settles = {float(sets.get("settle_s", 0.0)) for _, sets in vsets}
    if len(settles) > 1:
        raise SystemExit("settle_s differs between copies (%s): one time axis per batch, run it as its own job" % sorted(settles))
    ss_ms = SS_MS + 1000.0 * settles.pop()  # ClosedLoop.start runs the twin on to ss_ms, then the pre-roll
    n = int(round(a.duration_s / PERIOD_S))
    rec = {k: np.zeros((B, n)) for k in ("x1_in", "mu", "theta", "amp", "z", "beta_end", "bias")}
    if ck is None:
        tw.bias = jnp.asarray(drive_bias(0.0), dtype)  # the first level holds from the steady state through t = 0
        loop = batch.ClosedLoop(tw, ss_ms)
        obs = loop.start()
        mus = np.zeros(B)
        k0, wall0, resumed = 0, 0.0, []
    else:  # rebuilt as above, then the saved state put back
        st = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, st["twin"])
        loop = ckpt.load_loop(tw, ck.path, st["loop"])
        if loop.train.ss_ms != ss_ms or tw.B != B or st["k"] != ck.step:
            raise SystemExit("checkpoint %s doesn't fit this run (ss_ms %s, copies %d, call %d)" % (
                ck.id, loop.train.ss_ms, tw.B, st["k"]))
        load_controller_state(ctrls, st["controllers"])
        with np.load(ck.file("runner.npz")) as z:
            mus = z["mus"].copy()
            for name in rec:
                rec[name][:, :ck.step + 1] = z[name]
        obs = dict(beta=loop.history["beta"][-1])
        k0, wall0, resumed = ck.step + 1, st["wall_s"], st["resumed"] + [ck.step]
        lane.resumed(ck)
        print("resumed after call %d of %d from checkpoint %s (%.0f s wall before)" % (ck.step, n, ck.id, wall0), flush=True)
    if lane is not None:  # from here on a stop request waits for the next call's checkpoint
        stop = ckpt.StopRequest().install()
    for k in range(k0, n):
        t = k * PERIOD_S
        rec["x1_in"][:, k] = obs["beta"]
        for i, c in enumerate(ctrls):
            m = every[i]
            if k % m:  # a slower controller holds its output between calls
                rec["theta"][i, k] = rec["theta"][i, k - 1]
                continue
            # the ARV samples of the controller's period (one per 20 ms call); "latest" reads the last
            vals = rec["x1_in"][i, max(0, k - m + 1):k + 1] if mean_read[i] else rec["x1_in"][i, k:k + 1]
            o = Observation(t_start_s=t - m * PERIOD_S, t_end_s=t, values={"beta_arv": vals}, specs={})
            mus[i] = float(c.act(o).amplitude)
            rec["theta"][i, k] = c.last.theta
        z = np.array([sc.impedance_at(t) for sc in scs])
        amp = np.clip(np.where(current, mus, mus * z0 / z), 0.0, 3.0)
        b = drive_bias(t)
        tw.bias = jnp.asarray(b, dtype)
        obs = loop.step(amp)
        rec["mu"][:, k], rec["amp"][:, k], rec["z"][:, k] = mus, amp, z
        rec["beta_end"][:, k], rec["bias"][:, k] = obs["beta"], b
        if k % 500 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0 + wall0), flush=True)
        if lane is not None and k < n - 1 and (stop.requested or lane.due(k)):
            t1 = time.time()
            try:
                with lane.save(k) as folder:
                    save_run(folder, tw, loop, ctrls, rec, mus, k, time.time() - t0 + wall0, resumed)
            except Exception as e:  # a periodic save that fails (disk full) costs a checkpoint, not the run
                if stop.requested:
                    raise
                print("checkpoint after call %d failed (%s: %s); going on" % (k, type(e).__name__, e), flush=True)
                continue
            print("checkpoint after call %d: %.1f s" % (k, time.time() - t1), flush=True)
            if stop.requested:
                lane.close()
                print("stopped on request (signal %s) after call %d; the same command resumes" % (stop.signum, k), flush=True)
                sys.exit(ckpt.EXIT_CHECKPOINTED)
    wall = time.time() - t0 + wall0
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "table.tmp.npz"),
                        labels=np.array([label_str(l, name) for l, (name, _) in zip(labels, vsets)]), **rec)
    os.replace(os.path.join(out, "table.tmp.npz"), os.path.join(out, "table.npz"))
    import subprocess
    head = subprocess.run(["git", "-C", a.root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    twin = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(dtype=a.dtype, seeds=seeds, twin_commit=twin, duration_s=a.duration_s, wall_s=wall, root=os.path.abspath(a.root),
                root_commit=head, labels=len(labels), mu_max_mA=a.mu_max_ma, reading=a.reading)
    if store is not None:
        meta["resumed_after_calls"] = resumed
        meta["checkpoints"] = pck.provenance(store, store.session)
    if plan[0][0] is not None:
        meta["variants"] = [dict(name=name, set=sets, copies=sum(1 for v, _ in vsets if v == name))
                            for name, sets, *_ in plan]
        meta["variants_file"] = os.path.abspath(a.variants) if a.variants else None
    with open(os.path.join(out, "table.tmp.json"), "w") as fh:  # last: table.json marks the chunk done
        json.dump(meta, fh, indent=1)
    os.replace(os.path.join(out, "table.tmp.json"), os.path.join(out, "table.json"))
    if lane is not None:
        lane.finish()  # the chunk is complete: its checkpoints go
    print("wall %.0f s -> %s" % (wall, out))


def label_str(l, variant=None):
    sid, low, c, s = l
    base = "%s/%s/%s/%d" % (sid, "-" if low is None else "%g" % low, c, s)
    return base if variant is None else "%s@%s" % (base, variant)


def parse_label(x):
    """A first-pass label; a variant label (``...@NAME``) fails here on purpose (``parse_vlabel``)."""
    sid, low, c, s = str(x).split("/")
    return sid, None if low == "-" else float(low), c, int(s)


def parse_vlabel(x):
    """(variant, (scenario, low, controller, seed)); a label without ``@NAME`` is the first pass."""
    base, _, variant = str(x).partition("@")
    return variant or FIRST_PASS, parse_label(base)


def score(root, out, window_s=None, allow_code=False):
    """Per copy: MSE % of its DBS-off run and pulse power (uW), over [0, window_s) (all steps: None)."""
    sys.path.insert(0, paper_only_root(root, allow_code))
    from adapters.scenarios import fleming2020_selftuning as fs
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "seeds*", "table.npz"))):
        z = np.load(path)
        labels = [parse_label(x) for x in z["labels"]]
        n = z["beta_end"].shape[1] if window_s is None else int(round(window_s / PERIOD_S))
        t_end = (np.arange(n) + 1) * PERIOD_S
        beta = z["beta_end"][:, :n] * 1000.0
        amp, zk = z["amp"][:, :n], z["z"][:, :n]

        def mse(i, sid):
            tgt = np.array([fs.SCENARIOS[sid].target_at(t) for t in t_end])
            return float(np.mean(((beta[i] - tgt) / tgt) ** 2))

        for i, (sid, low, c, s) in enumerate(labels):
            src = sid if any(l[0] == sid and l[2] == "off" for l in labels) else OFF_FROM.get(sid)
            off = [j for j, l in enumerate(labels) if l[0] == src and l[2] == "off" and l[3] == s
                   and (l[1] == low or l[1] is None)]
            m = mse(i, sid)
            pct = 100.0 * m / mse(off[0], sid) if off else float("nan")
            p = float(np.mean(np.where(amp[i] > 0, zk[i] * amp[i] ** 2 * 1e3 * FREQ_HZ * PW_MS * 1e-3, 0.0)))
            rows.append(dict(scenario=sid, low_nA=low, controller=c, seed=s, mse_rel_signed=m, mse_pct=pct, power_uW=p))
    return rows


def summary(a):
    check_unsealed(a.out, a.unseal)
    rows = score(a.root, a.out, a.window_s, a.allow_code_root)
    groups = sorted({(r["scenario"], -1.0 if r["low_nA"] is None else r["low_nA"], r["controller"]) for r in rows})
    print("scen  low nA   controller    seeds  MSE %% of off: mean  sd  [min, max]      power uW: mean  [min, max]")
    for sid, low, c in groups:
        r = [x for x in rows if x["scenario"] == sid and x["controller"] == c
             and (x["low_nA"] if x["low_nA"] is not None else -1.0) == low]
        p, w = np.array([x["mse_pct"] for x in r]), np.array([x["power_uW"] for x in r])
        print("%-4s  %-7s  %-12s  %5d  %7.1f %5.1f [%6.1f, %6.1f]   %7.2f [%6.2f, %6.2f]" % (
            sid, "-" if low < 0 else "%.4f" % low, c, len(r), p.mean(), p.std(ddof=1) if len(p) > 1 else 0.0,
            p.min(), p.max(), w.mean(), w.min(), w.max()))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(window_s=a.window_s, rows=rows), fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, help="repo checkout holding controllers/ and adapters/ (the selftuning branch)")
    r.add_argument("--out", required=True)
    r.add_argument("--scenarios", nargs="*", default=["s1", "s2", "s3"])
    r.add_argument("--controllers", nargs="*", help="default: Table 2's for each scenario")
    r.add_argument("--low", type=float, nargs="*", default=[0.218], help="low drive (nA), each a set of copies")
    r.add_argument("--seed-start", type=int, default=0)
    r.add_argument("--seeds", type=int, default=4)
    r.add_argument("--dtype", default=DEFAULT_DTYPE, type=dtype_arg,
                   help="f64+cableds (default: the double-single cable kernel, PARITY.md § Double-single cable), "
                        "f64 (the float64 spot check) or f32")
    r.add_argument("--duration-s", type=float, default=130.0)
    r.add_argument("--sealed", action="store_true", help="mark DIR sealed: no scoring until step (c) passes")
    r.add_argument("--mu-max-mA", dest="mu_max_ma", type=float,
                   help="the controllers' bound on mu (default: the scenario module's, 3 mA). The delivered current "
                        "stays clipped at 3 mA, so a larger value bounds the current instead of mu (reading 2)")
    r.add_argument("--reading", default="first-pass", help="label stored in the chunk's table.json")
    r.add_argument("--set", action="append", metavar="KEY=JSON",
                   help="a sensitivity variant: override a controller setting (make_controller's config, e.g. "
                        "rectify, theta0, integrator, error, control_period_s, read, to_uV) or a runner one "
                        "(impedance_mode, z0_kohm, high_nA); repeatable. Labels get @NAME (--variant)")
    r.add_argument("--variant", help="the variant's name (default 'set' when --set is given)")
    r.add_argument("--variants", help="JSON list of variants run in one batch (copies = variants x labels)")
    r.add_argument("--checkpoint-every-s", type=float, default=1800.0,
                   help="checkpoint every this many seconds of wall time (default 30 min; 0: off)")
    r.add_argument("--checkpoint-every-steps", type=int, default=0, help="and/or every this many controller calls (0: off)")
    r.add_argument("--fresh", action="store_true", help="drop this chunk's saved checkpoints and start over")
    r.add_argument("--no-checkpoints", action="store_true", help="no checkpoint store (and no resume)")
    s = sub.add_parser("summary")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--window-s", type=float, help="score [0, window) only (default: every step)")
    s.add_argument("--json")
    s.add_argument("--unseal", help="a step (c) verdict json (stats.py compare --json) that unseals a sealed DIR")
    for p in (r, s):
        p.add_argument("--allow-code-root", action="store_true", help="accept a code-stage --root (after the paper-only freeze)")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a)


if __name__ == "__main__":
    main()
