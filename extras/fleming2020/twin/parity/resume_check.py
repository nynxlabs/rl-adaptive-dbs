# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Kill-and-resume check for the Table 2 runner's checkpoints: pawtrace's ``resume-check`` procedure
(docs/checkpoints.md there), run on ``studies/selftuning.py run`` (or, ``--runner biswas2024``,
``studies/biswas2024.py run``) as a command line.

    twin/.venv/bin/python twin/parity/resume_check.py --root <paper-only selftuning checkout> --out DIR
        [--dtype f64] [--scenarios s1] [--controllers self_tuning p10] [--seeds 1] [--duration-s 1]
        [--every-steps 10] [--kill-after-saves 2] [--kill-delay-s 3] [--timeout-s 3600] [-- extra run args]

Four lineages, each with its own ``--out`` under DIR:

- **plain**: start to end with ``--no-checkpoints`` (saving must not change a run either);
- **straight**: start to end, saving a checkpoint every ``--every-steps`` controller calls;
- **killed**: SIGKILLed (its whole process group) ``--kill-delay-s`` after its ``--kill-after-saves``-th
  checkpoint, so it dies part way between checkpoints, then run again: the new process must resume;
- **signalled**: sent ``--stop-signal`` (SIGUSR1; SIGTERM is what our job queue's stop and systemd send)
  ``--kill-delay-s`` after its first checkpoint: it must checkpoint after the current call and exit 75
  (``fleming_twin.checkpoint.StopRequest``), then run again and resume.

The first legs run side by side. Pass: every array of the four ``table.npz`` is identical bit for bit
(same dtype, same bytes), each resumed leg logged a resume, and the ``table.json`` agree except wall
time and the checkpoint records. The report (kill points, where each resumed, per-array result,
save sizes and times) goes to DIR/report.json; exit 0 on a pass, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNERS = {name: os.path.join(os.path.dirname(HERE), "studies", name + ".py") for name in ("selftuning", "biswas2024")}
SKIP_META = {"wall_s", "checkpoints", "resumed_after_calls"}


def events(out):
    try:
        with open(os.path.join(out, "checkpoints", "journal.jsonl")) as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def saves(out):
    return [e for e in events(out) if e.get("event") == "save"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runner", default="selftuning", choices=sorted(RUNNERS),
                    help="studies/<runner>.py: the Table 2 runner (default) or the Biswas & An 2024 one")
    ap.add_argument("--dtype", default="f64")
    ap.add_argument("--scenarios", nargs="*", default=["s1"], help="selftuning only")
    ap.add_argument("--controllers", nargs="*", help="default: self_tuning p10 (selftuning), "
                                                     "onoff_lif dual_lif (biswas2024)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=1.0)
    ap.add_argument("--every-steps", type=int, default=10)
    ap.add_argument("--kill-after-saves", type=int, default=2)
    ap.add_argument("--kill-delay-s", type=float, default=3.0)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--stop-signal", default="USR1", choices=["USR1", "TERM"])
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    os.makedirs(a.out, exist_ok=True)

    def cmd(lineage):
        ck = ["--no-checkpoints"] if lineage == "plain" else ["--checkpoint-every-s", "0", "--checkpoint-every-steps",
                                                              str(a.every_steps)]
        scen = ["--scenarios"] + a.scenarios if a.runner == "selftuning" else []
        ctrls = a.controllers or (["self_tuning", "p10"] if a.runner == "selftuning" else ["onoff_lif", "dual_lif"])
        return ([sys.executable, "-I", RUNNERS[a.runner], "run", "--root", a.root, "--out", os.path.join(a.out, lineage),
                 "--dtype", a.dtype] + scen + ["--controllers"] + ctrls +
                ["--seeds", str(a.seeds), "--duration-s", str(a.duration_s), "--reading", "resume-check"] + ck + extra)

    def start(lineage, leg):
        log = open(os.path.join(a.out, "%s.%s.log" % (lineage, leg)), "w")
        return subprocess.Popen(cmd(lineage), stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log

    report = dict(cmd=cmd("<lineage>"), stop_signal=a.stop_signal, lineages={})
    t_end = time.time() + a.timeout_s
    procs = {name: start(name, "first") for name in ("plain", "straight", "killed", "signalled")}
    acted = {"killed": None, "signalled": None}
    due = {"killed": a.kill_after_saves, "signalled": 1}
    while any(p.poll() is None for p, _ in procs.values()):
        if time.time() > t_end:
            for p, _ in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
            raise SystemExit("timed out after %.0f s" % a.timeout_s)
        for name in acted:
            p = procs[name][0]
            if acted[name] is None and p.poll() is None and len(saves(os.path.join(a.out, name))) >= due[name]:
                time.sleep(a.kill_delay_s)
                if p.poll() is None:
                    sv = saves(os.path.join(a.out, name))
                    if name == "killed":
                        os.killpg(p.pid, signal.SIGKILL)
                    else:
                        os.kill(p.pid, getattr(signal, "SIG" + a.stop_signal))
                    acted[name] = dict(after_save_step=sv[-1]["step"], saves_before=len(sv), at=time.time())
        time.sleep(0.2)
    for name, (p, log) in procs.items():
        log.close()
        report["lineages"][name] = dict(first_rc=p.returncode, acted=acted.get(name))
    ok = True
    problems = []
    for name in ("plain", "straight"):
        if procs[name][0].returncode != 0:
            problems.append("%s run failed (rc %s)" % (name, procs[name][0].returncode))
    for name, want_rc in (("killed", -signal.SIGKILL), ("signalled", 75)):
        r = report["lineages"][name]
        if acted[name] is None or r["first_rc"] != want_rc:
            problems.append("%s: first leg rc %s (want %s; acted %s): nothing to resume" % (name, r["first_rc"], want_rc, acted[name]))
            continue
        p, log = start(name, "resumed")
        try:
            rc = p.wait(timeout=max(1.0, t_end - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            rc = "timeout"
        log.close()
        res = [e for e in events(os.path.join(a.out, name)) if e.get("event") == "resume"]
        r.update(resumed_rc=rc, resumed_from=res[-1] if res else None)
        if rc != 0 or not res:
            problems.append("%s: resumed leg rc %s, resume events %d" % (name, rc, len(res)))
    tables, metas = {}, {}
    for name in ("plain", "straight", "killed", "signalled"):
        chunk = [d for d in os.listdir(os.path.join(a.out, name)) if d.startswith("seeds")]
        if len(chunk) != 1 or not os.path.exists(os.path.join(a.out, name, chunk[0], "table.json")):
            problems.append("%s: no finished chunk" % name)
            continue
        with np.load(os.path.join(a.out, name, chunk[0], "table.npz")) as z:
            tables[name] = {k: z[k] for k in z.files}
        with open(os.path.join(a.out, name, chunk[0], "table.json")) as fh:
            metas[name] = json.load(fh)
        sv = saves(os.path.join(a.out, name))
        report["lineages"][name]["saves"] = [dict(step=e["step"], bytes=e.get("bytes"), save_s=e.get("save_s"),
                                                  commit_s=e.get("commit_s")) for e in sv]
    arrays = {}
    if "straight" in tables:
        ref = tables["straight"]
        for name in ("plain", "killed", "signalled"):
            if name not in tables:
                continue
            got = tables[name]
            if sorted(got) != sorted(ref):
                problems.append("%s: arrays %s vs straight %s" % (name, sorted(got), sorted(ref)))
                continue
            for k in ref:
                same = ref[k].dtype == got[k].dtype and ref[k].shape == got[k].shape and ref[k].tobytes() == got[k].tobytes()
                diff = None
                if not same and ref[k].dtype.kind == "f" and ref[k].shape == got[k].shape:
                    diff = float(np.nanmax(np.abs(ref[k] - got[k])))
                arrays.setdefault(name, {})[k] = dict(identical=same, max_abs_diff=diff)
                if not same:
                    problems.append("%s: %s differs (max |diff| %s)" % (name, k, diff))
            m0 = {k: v for k, v in metas["straight"].items() if k not in SKIP_META}
            m1 = {k: v for k, v in metas[name].items() if k not in SKIP_META}
            if m0 != m1:
                problems.append("%s: table.json differs in %s" % (name, sorted(k for k in set(m0) | set(m1) if m0.get(k) != m1.get(k))))
    report.update(arrays=arrays, problems=problems, passed=not problems and ok,
                  resumed_after_calls={n: m.get("resumed_after_calls") for n, m in metas.items()})
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    for name, r in report["lineages"].items():
        print("%-10s first rc %s, acted %s, resumed %s, saves %s" % (
            name, r["first_rc"], (r.get("acted") or {}).get("after_save_step"), (r.get("resumed_from") or {}).get("step"),
            [(s["step"], s["bytes"], round(s["save_s"] or 0, 2)) for s in r.get("saves", [])]))
    for name, d in arrays.items():
        print("%-10s %d arrays, %d identical to straight" % (name, len(d), sum(v["identical"] for v in d.values())))
    print("PASS" if report["passed"] else "FAIL: " + "; ".join(problems))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
