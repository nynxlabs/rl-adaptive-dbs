# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2 of the self-tuning paper (its three 130 s scenarios) on the twin, many seeds at once.

    twin/.venv/bin/python twin/studies/selftuning.py run --root <repo checkout with the selftuning
        controllers> --out DIR [--scenarios s1 s2 s3] [--controllers ...] [--low 0.218 ...]
        [--seed-start 0] [--seeds 4] [--dtype f32] [--duration-s 130]
    twin/.venv/bin/python twin/studies/selftuning.py summary --out DIR

``run`` writes one chunk, ``DIR/seeds<a>-<b>/`` (``table.npz``, ``table.json``), and skips a chunk
that is already there, so a long study is several short jobs (seed ranges) that can stop and
restart between chunks. ``summary`` pools every chunk in DIR.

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
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SS_MS = 6000.0
HIGH_NA = 0.245
PERIOD_S = 0.02
FREQ_HZ, PW_MS = 130.0, 0.06
OFF_FROM = {"s3": "s1"}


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


def runs_for(fs, scenarios, controllers, lows, seeds):
    """(scenario, low, controller, seed) for every copy; low is None where the drive never goes low.
    A scenario borrowing its DBS-off run (OFF_FROM) gets that scenario's off copy added."""
    want = []
    for sid in scenarios:
        sc = fs.SCENARIOS[sid]
        has_low = any(v == "low" for _, v in sc.drive)
        ctrls = list(controllers or fs.TABLE2_CONTROLLERS[sid])
        for low in (lows if has_low else [None]):
            for c in ctrls:
                want.append((sid, low, c))
        if "off" not in ctrls and sid in OFF_FROM:
            src = OFF_FROM[sid]
            if any(v == "low" for _, v in fs.SCENARIOS[src].drive):
                raise ValueError("a borrowed DBS-off run with a low drive is not supported")
            if (src, None, "off") not in want:
                want.append((src, None, "off"))
    return [(sid, low, c, s) for (sid, low, c) in want for s in seeds]


def run(a):
    sys.path.insert(0, paper_only_root(a.root, a.allow_code_root))
    from adapters.interface import Observation
    from adapters.scenarios import fleming2020_selftuning as fs
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    if a.sealed:
        seal(a.out)
    out = os.path.join(a.out, "seeds%d-%d" % (seeds[0], seeds[-1]))
    if os.path.exists(os.path.join(out, "table.json")):
        print("done already: %s" % out)
        return
    labels = runs_for(fs, a.scenarios, a.controllers, a.low, seeds)
    dtype = jnp.float64 if a.dtype == "f64" else jnp.float32
    t0 = time.time()
    ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), dtype)
    ss.advance_to(int(round(SS_MS / network.DT)))
    print("steady states: %d, %.0f s wall; %d copies" % (ss.B, time.time() - t0, len(labels)), flush=True)
    # one noise key per seed, the same for every scenario, controller and drive
    tw = batch.copies(ss, [seeds.index(s) for *_, s in labels],
                      jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for *_, s in labels]))
    del ss
    B = tw.B
    scs = [fs.SCENARIOS[sid] for sid, *_ in labels]
    cfg = {"to_uV": 1000.0}
    if a.mu_max_ma is not None:  # paper-only reading 2: bound the delivered current (the 3 mA clip below), not mu
        cfg["amplitude_range_mA"] = [0.0, a.mu_max_ma]
    ctrls = [fs.make_controller(c, fs.SCENARIOS[sid], cfg) for sid, _, c, _ in labels]
    for c in ctrls:
        c.reset(0)

    def drive_bias(t):
        return np.array([HIGH_NA if level_at(sc, t) == "high" else low for sc, (_, low, _, _) in zip(scs, labels)])

    tw.bias = jnp.asarray(drive_bias(0.0), dtype)  # the first level holds from the steady state through t = 0
    loop = batch.ClosedLoop(tw, SS_MS)
    obs = loop.start()
    n = int(round(a.duration_s / PERIOD_S))
    rec = {k: np.zeros((B, n)) for k in ("x1_in", "mu", "theta", "amp", "z", "beta_end", "bias")}
    for k in range(n):
        t = k * PERIOD_S
        mus = np.zeros(B)
        for i, c in enumerate(ctrls):
            o = Observation(t_start_s=t - PERIOD_S, t_end_s=t, values={"beta_arv": np.array([obs["beta"][i]])}, specs={})
            mus[i] = float(c.act(o).amplitude)
            rec["theta"][i, k] = c.last.theta
        z = np.array([sc.impedance_at(t) for sc in scs])
        amp = np.clip(mus * fs.Z0_KOHM / z, 0.0, 3.0)
        b = drive_bias(t)
        tw.bias = jnp.asarray(b, dtype)
        rec["x1_in"][:, k] = obs["beta"]
        obs = loop.step(amp)
        rec["mu"][:, k], rec["amp"][:, k], rec["z"][:, k] = mus, amp, z
        rec["beta_end"][:, k], rec["bias"][:, k] = obs["beta"], b
        if k % 500 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0), flush=True)
    wall = time.time() - t0
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "table.tmp.npz"), labels=np.array([label_str(l) for l in labels]), **rec)
    os.replace(os.path.join(out, "table.tmp.npz"), os.path.join(out, "table.npz"))
    import subprocess
    head = subprocess.run(["git", "-C", a.root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(dtype=a.dtype, seeds=seeds, duration_s=a.duration_s, wall_s=wall, root=os.path.abspath(a.root),
                root_commit=head, labels=len(labels), mu_max_mA=a.mu_max_ma, reading=a.reading)
    with open(os.path.join(out, "table.tmp.json"), "w") as fh:  # last: table.json marks the chunk done
        json.dump(meta, fh, indent=1)
    os.replace(os.path.join(out, "table.tmp.json"), os.path.join(out, "table.json"))
    print("wall %.0f s -> %s" % (wall, out))


def label_str(l):
    sid, low, c, s = l
    return "%s/%s/%s/%d" % (sid, "-" if low is None else "%g" % low, c, s)


def parse_label(x):
    sid, low, c, s = str(x).split("/")
    return sid, None if low == "-" else float(low), c, int(s)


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
    r.add_argument("--dtype", default="f32", choices=["f32", "f64"])
    r.add_argument("--duration-s", type=float, default=130.0)
    r.add_argument("--sealed", action="store_true", help="mark DIR sealed: no scoring until step (c) passes")
    r.add_argument("--mu-max-mA", dest="mu_max_ma", type=float,
                   help="the controllers' bound on mu (default: the scenario module's, 3 mA). The delivered current "
                        "stays clipped at 3 mA, so a larger value bounds the current instead of mu (reading 2)")
    r.add_argument("--reading", default="first-pass", help="label stored in the chunk's table.json")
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
