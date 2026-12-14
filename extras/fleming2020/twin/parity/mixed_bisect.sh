#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Mixed-precision bisection, as one GPU job (it runs python itself; queue it, don't nest scruff):
#   scruff --gpu -n fleming-mixed-bisect -- bash twin/parity/mixed_bisect.sh [OUT] [REF_F64] [NEURON_C]
#   bash twin/parity/mixed_bisect.sh --smoke [OUT] ...   # CPU plumbing check: tiny runs, no GPU
#
# For each precision spec in CONFIGS, in order (fleming_twin/precision.py; PARITY.md § Mixed precision):
# 1. step (c)'s twin runs on seeds 0-15 (stats.py twin: a 6 s steady state per seed, then OL and CL,
#    3.52 s) into OUT/<spec>/twin.npz; a spec whose twin.npz is already there is kept (re-queue to resume);
# 2. stats.py compare-twin against the float64 twin (REF_F64, step (c)'s twin-c2/f64): the tuning
#    criterion. Tuning uses seeds 0-15 and the float64 twin only (PARITY.md § Held-out set);
# 3. stats.py compare against NEURON's step (c) runs (NEURON_C, seeds 0-15): reported, not a tuning
#    criterion;
# 4. speed.py: one 20 ms chunk at 256 copies, timed (median of 3, after one to compile).
# Then a summary table (OUT/summary.txt, OUT/summary.json). Every python call runs under `timeout`.
#
# Seeds 16-47 are never touched: the twin runs are pinned to seeds 0-15, and NEURON_C must hold exactly
# step (c)'s ol-s0..15 / cl-s0..15 runs and no HELD-OUT marker, or the job refuses to start.
#
# GPU time, from step (c)'s twin runs before the speed pushes (twin-c2-f32.log 1,360 s, twin-c2-f64.log
# 2,892 s, 16 seeds each): at most ~23 min a spec with the cable in float32 (six of them) and ~48 min with
# it in float64 (two), ~3.6 h of twin runs; the compares take seconds and the eight speed runs ~3 min each,
# so about 4 h at most. Round 1 made a float64 step 1.5x faster at 12 copies, so likely nearer 3 h.
set -u
SMOKE=0
if [[ ${1:-} == --smoke ]]; then SMOKE=1; shift; fi
cd "$(dirname "$0")/../.." || exit 1   # extras/fleming2020
HERE=$PWD
OUT=${1:-twin/runs/mixed}
RUNS=/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin/runs
REF=${2:-$RUNS/twin-c2/f64}
NEURON=${3:-$RUNS/neuron/c}
PY=$HERE/twin/.venv/bin/python
# The order is the plan: the float32 baseline, each suspect alone in float64, then the combinations
# that keep the cable (71% of a float64 step) in float32, then float64 itself under this code (its
# distance from the reference twin-c2/f64 is the noise floor of the comparison, and its speed the
# baseline). The beta readout and the PI run on the host in float64 in every spec (precision.py).
CONFIGS=(
  f32
  f32+lfp64
  f32+syn64
  f32+cells64
  f32+cable64
  f32+cells64+syn64+lfp64+input64
  f32+cells64+lfp64
  f64
)
TWINARGS=(--seeds 16 --seed-start 0)
SPEEDARGS=(--copies 256 --reps 3)
T_TWIN=6000; T_CMP=1200; T_SPEED=1800
if (( SMOKE )); then
  # tiny twin runs (one seed, a 10 ms steady state, two controller calls) on the CPU; the compare steps,
  # which need full-length runs, judge step (c)'s existing float32 twin as a stand-in (plumbing only)
  CONFIGS=(f32 f32+lfp64)
  TWINARGS=(--seeds 1 --seed-start 0 --ss-ms 10 --runtime-ms 2040)
  SPEEDARGS=(--copies 1 --reps 1 --cpu)
  T_TWIN=900; T_CMP=600; T_SPEED=600
  export JAX_PLATFORMS=cpu
fi
# MIXED_CONFIGS="f32 f32+lfp64" (set with env inside the scruff command) runs a subset, in that order
if [[ -n ${MIXED_CONFIGS:-} ]]; then read -r -a CONFIGS <<< "$MIXED_CONFIGS"; fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
log() { echo "$(date -Is) $*" | tee -a "$OUT/bisect.log"; }
step() {  # name (log file under OUT), timeout seconds, then the command
  local name=$1 secs=$2; shift 2
  log "start $name"
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  return $rc
}

# guards: the inputs are step (c)'s seeds 0-15 and nothing else
[[ -f $REF/twin.npz ]] || { log "refusing: no float64 reference at $REF"; exit 2; }
[[ -e $NEURON/HELD-OUT ]] && { log "refusing: $NEURON is a held-out set"; exit 2; }
bad=$(ls "$NEURON" | grep -Ev '^(ol|cl)-s([0-9]|1[0-5])$')
n_ok=$(ls "$NEURON" | grep -Ec '^(ol|cl)-s([0-9]|1[0-5])$')
if [[ -n $bad || $n_ok -ne 32 ]]; then
  log "refusing: $NEURON must hold exactly ol-s0..15 and cl-s0..15 (found ${n_ok}; others: $(echo $bad))"; exit 2
fi
"$PY" -I -c "import json,sys,numpy as np; m=json.loads(str(np.load(sys.argv[1])['meta'])); sys.exit(0 if (m['dtype'], m['nseeds'], m.get('seed_start', 0)) == ('f64', 16, 0) else 1)" \
  "$REF/twin.npz" || { log "refusing: $REF is not a float64 twin on seeds 0-15"; exit 2; }

git -C "$HERE" rev-parse HEAD > "$OUT/commit.txt"
git -C "$HERE" status --short -- twin >> "$OUT/commit.txt"
log "configs: ${CONFIGS[*]}; reference $REF; NEURON $NEURON; smoke $SMOKE"

for spec in "${CONFIGS[@]}"; do
  D=$OUT/$spec
  mkdir -p "$D"
  if [[ -f $D/twin.npz ]]; then
    log "keep $spec/twin.npz"
  else
    step "$spec/run" "$T_TWIN" "$PY" -I twin/parity/stats.py twin --out "$D" --dtype "mixed:$spec" "${TWINARGS[@]}"
  fi
  TW=$D
  (( SMOKE )) && TW=$RUNS/twin-c2/f32  # the stand-in (see above)
  step "$spec/vs-f64" "$T_CMP" "$PY" -I twin/parity/stats.py compare-twin --twin "$TW" --ref "$REF" --json "$D/vs-f64.json"
  step "$spec/vs-neuron" "$T_CMP" "$PY" -I twin/parity/stats.py compare --twin "$TW" --neuron "$NEURON" --json "$D/vs-neuron.json"
  step "$spec/speed" "$T_SPEED" "$PY" -I twin/parity/speed.py --out "$D/speed.json" --dtypes "$spec" "${SPEEDARGS[@]}"
done

# summary
timeout 300 "$PY" -I - "$OUT" "$SMOKE" "${CONFIGS[@]}" <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
import numpy as np
out, smoke, configs = sys.argv[1], sys.argv[2] == "1", sys.argv[3:]
if smoke:
    print("SMOKE (CPU, tiny runs): the twin runs are plumbing only; every comparison below judges step (c)'s "
          "existing float32 twin as a stand-in, and the speeds are one CPU copy")

def load(*p):
    try:
        return json.load(open(os.path.join(out, *p)))
    except (OSError, ValueError):
        return None

KEYS = (("CL", "A"), ("CL", "P"), ("CL", "B_ctrl"), ("OL", "B_ctrl"))

def pick(js):
    if not js:
        return None
    rows = {(r["cond"], r["metric"]): r for r in js["rows"]}
    return dict(verdict=js["overall"], **{"%s %s" % k: rows.get(k) for k in KEYS})

table = []
for spec in configs:
    row = dict(spec=spec)
    try:
        z = np.load(os.path.join(out, spec, "twin.npz"))
        meta = json.loads(str(z["meta"]))
        row["run_wall_s"], row["run_dtype"] = meta["wall_s"], meta["dtype"]
    except (OSError, KeyError, ValueError):
        row["run_wall_s"] = None
    sp = load(spec, "speed.json")
    sp = sp[0] if sp else {}
    row["sim_ms_per_s"] = sp.get("sim_ms_per_s_total")
    row["wall_s_per_20ms"] = sp.get("wall_s_per_20ms")
    row["speed_error"] = sp.get("error")
    row["vs_f64"] = pick(load(spec, "vs-f64.json"))
    row["vs_neuron"] = pick(load(spec, "vs-neuron.json"))
    table.append(row)
f64 = next((r for r in table if r["spec"] == "f64" and r["sim_ms_per_s"]), None)
f32 = next((r for r in table if r["spec"] == "f32" and r["sim_ms_per_s"]), None)

def cell(r, rel=False):
    if r is None:
        return "-"
    lo, hi = r["ci90"]
    if rel:  # % of the reference mean
        m = r["neuron_mean"]
        return "%+5.1f%% [%+.1f, %+.1f]%s" % (100 * r["diff"] / m, 100 * lo / m, 100 * hi / m, "*" if lo > 0 or hi < 0 else " ")
    return "%+.3f [%+.3f, %+.3f]%s" % (r["diff"], lo, hi, "*" if lo > 0 or hi < 0 else " ")

def fmt_time(s):
    return "-" if s is None else "%5.0f min" % (s / 60)

for title, key in (("against the float64 twin (twin-c2/f64): the tuning criterion", "vs_f64"),
                   ("against NEURON step (c), seeds 0-15: reported only, not a tuning criterion", "vs_neuron")):
    print()
    print("== %s ==" % title)
    print("diff = config - reference, 90% CI; * = the CI excludes 0 (a lean). B_ctrl in % of the reference mean.")
    print("%-34s %-26s %-26s %-26s %-26s %-12s" % ("config", "CL A (mA)", "CL P (mA^2)", "CL B_ctrl", "OL B_ctrl", "verdict"))
    for r in table:
        v = r[key]
        if v is None:
            print("%-34s no result" % r["spec"])
            continue
        print("%-34s %-26s %-26s %-26s %-26s %-12s" % (r["spec"], cell(v["CL A"]), cell(v["CL P"]), cell(v["CL B_ctrl"], True),
                                                     cell(v["OL B_ctrl"], True), v["verdict"]))
print()
print("== speed (one 20 ms chunk at %s copies; sim ms/s summed over copies) and step (c) run wall time ==" % ("1 CPU" if smoke else "256"))
print("%-34s %-12s %-12s %-10s %-10s %-10s" % ("config", "sim ms/s", "s per 20ms", "x f64", "x f32", "run wall"))
for r in table:
    s = r["sim_ms_per_s"]
    if s is None:
        print("%-34s %-12s %-12s %-10s %-10s %-10s" % (r["spec"], "error" if r["speed_error"] else "-", "", "", "", fmt_time(r["run_wall_s"])))
        continue
    print("%-34s %-12.1f %-12.3f %-10s %-10s %-10s" % (r["spec"], s, r["wall_s_per_20ms"],
          "%.2f" % (s / f64["sim_ms_per_s"]) if f64 else "-", "%.2f" % (s / f32["sim_ms_per_s"]) if f32 else "-",
          fmt_time(r["run_wall_s"])))
for r in table:
    if r["speed_error"]:
        print("speed error, %s: %s" % (r["spec"], r["speed_error"]))
print()
print("The f64 row is this code's float64 twin against twin-c2/f64: two float64 samples, the comparison's noise floor.")
print("Pass/fail is step (c)'s pre-registered test (PARITY.md (c)); which config is frozen is the maintainers' call.")
json.dump(dict(smoke=smoke, rows=table), open(os.path.join(out, "summary.json"), "w"), indent=1)
EOF
log "done"
