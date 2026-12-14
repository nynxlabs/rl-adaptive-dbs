#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Gate for a faster float64 cable step, as one GPU job (it runs python itself; queue it, don't nest scruff):
#   scruff --gpu -n fleming-speed-gate -- bash twin/parity/speed_gate.sh [OUT] [NEURON_NET_NPZ] [OLD_COMMIT]
#   bash twin/parity/speed_gate.sh --smoke [OUT] ...   # CPU plumbing check: 5 ms runs, no GPU, no profile
#
# 1. step (b) on this tree: net.py --pallas against NEURON (pass: no divergence in the run and identical
#    spike counts, as PARITY.md (b) records);
# 2. the same on OLD_COMMIT (default 599dcd4, before the speed push), from a `git archive` copy in /tmp,
#    and the two twins compared step by step (twin_diff.py: voltages, LFP, rasters);
# 3. speed.py float64 at 12 96 256 1024 copies (3 reps) and profile_step.py at 256 copies float64;
# 4. extras, after the gate: float32 at 256 copies, and the kernel's block shape at 256 copies float64.
# Results go to OUT (default twin/runs/speed-push/gate-<time>); the summary prints at the end.
set -u
SMOKE=0
if [[ ${1:-} == --smoke ]]; then SMOKE=1; shift; fi
cd "$(dirname "$0")/../.." || exit 1   # extras/fleming2020
HERE=$PWD
OUT=${1:-twin/runs/speed-push/gate-$(date +%m%d-%H%M)}
NET=${2:-/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin/runs/neuron/b/base/net.npz}
OLD=${3:-599dcd4}
PY=$HERE/twin/.venv/bin/python
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# scruff passes no custom environment: set it per command. Reserve the card up front (WSL2 slows badly
# when the pool grows on demand).
GPUENV=(env XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.95)
NETARGS=(--pallas)
if (( SMOKE )); then
  GPUENV=(env JAX_PLATFORMS=cpu)
  NETARGS=(--cpu --pallas --tstop 5)  # the kernel in interpret mode
fi
log() { echo "$(date -Is) $*" | tee -a "$OUT/gate.log"; }
step() {  # name, timeout seconds, then the command (run from the current directory)
  local name=$1 secs=$2; shift 2
  log "start $name"
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  return $rc
}

# 1. this tree
step b-new 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NET" "${NETARGS[@]}" \
  --json "$OUT/b-new.json" --save "$OUT/b-new.npz"

# 2. the old tree: its twin package with this tree's net.py (same replay, plus --save / --tstop)
OLDTREE=$(mktemp -d /tmp/fleming-speed-old.XXXXXX)
trap 'rm -rf "$OLDTREE"' EXIT
git -C "$(git -C "$HERE" rev-parse --show-toplevel)" archive "$OLD:$(git -C "$HERE" rev-parse --show-prefix)" twin | tar -x -C "$OLDTREE"
ln -s "$(readlink -f "$HERE/.upstream")" "$OLDTREE/.upstream"
cp twin/parity/net.py "$OLDTREE/twin/parity/net.py"
OLDARGS=("${NETARGS[@]}")
if (( SMOKE )); then OLDARGS=(--cpu --tstop 5); fi  # the old kernel has no interpret mode: both run XLA on the CPU
(cd "$OLDTREE" && step b-old 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NET" "${OLDARGS[@]}" \
  --json "$OUT/b-old.json" --save "$OUT/b-old.npz")
step b-diff 600 "$PY" -I twin/parity/twin_diff.py "$OUT/b-new.npz" "$OUT/b-old.npz" --json "$OUT/b-diff.json"

# 3. speed and profile (speed.py reserves the card in its own child processes)
if (( SMOKE )); then
  step speed-f64 1800 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64.json" --copies 1 --dtypes f64 --reps 1 --cpu
else
  step speed-f64 5400 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64.json" --copies 12 96 256 1024 --dtypes f64 --reps 3
  step profile-f64-256 1800 "${GPUENV[@]}" "$PY" -I twin/parity/profile_step.py --copies 256 --dtype f64 \
    --out "$OUT/profile-f64-256"
  # 4. extras
  step speed-f32-256 1800 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f32-256.json" --copies 256 --dtypes f32 --reps 3
  for shape in "64 2" "256 4" "256 8"; do
    set -- $shape
    step "speed-f64-256-blk$1-w$2" 1800 env FLEMING_TWIN_BLK=$1 FLEMING_TWIN_WARPS=$2 \
      "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64-256-blk$1-w$2.json" --copies 256 --dtypes f64 --reps 3
  done
fi

# summary
"$PY" -I - "$OUT" "$SMOKE" <<'EOF' | tee "$OUT/summary.txt"
import glob, json, os, sys
out = sys.argv[1]
if sys.argv[2] == "1":
    print("SMOKE (CPU, 5 ms): step (b) counts cover NEURON's whole run, so they can't match here")
def load(name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None
ok = True
for tag in ("new", "old"):
    r = load("b-%s.json" % tag)
    if r is None:
        print("step (b) %s: no result" % tag); ok = False; continue
    same = all(a == b for a, b in r["counts"].values())
    passed = r["t_div_twin_ms"] is None and same
    ok &= passed or tag == "old"
    print("step (b) %s: %s  t_div %s  identical counts %s  max|dv| vs NEURON %.3g mV  LFP rel %.3g" % (
        tag, "PASS" if passed else "FAIL", r["t_div_twin_ms"], same, max(r["max_abs_dv_before_div_mV"].values()),
        r["lfp_max_rel_diff_before_div"]))
d = load("b-diff.json")
if d is None:
    print("new vs old: no result"); ok = False
else:
    ok &= d["pass"]
    print("new vs old: %s  max|dv| %.3g mV (%s)  LFP max rel %.3g  rasters identical %s" % (
        "PASS" if d["pass"] else "FAIL", max(d["max_abs_dv_mV"].values()),
        ", ".join("%s %.2g" % kv for kv in d["max_abs_dv_mV"].items()), d["lfp_max_rel_diff"],
        all(d["spikes_identical"].values())))
for p in sorted(glob.glob(os.path.join(out, "speed-*.json"))):
    for row in json.load(open(p)):
        print("%-28s %s x%-5s %s" % (os.path.basename(p)[:-5], row.get("dtype"), row.get("copies"),
              "%8.2f sim ms/s total, %.1f s compile, %.3f GB" % (row["sim_ms_per_s_total"], row["compile_s"], row["peak_vram_GB"])
              if "error" not in row else "error: " + row["error"]))
k = load("profile-f64-256/kernels.json")
if k:
    print("profile 256 f64: %.2f s GPU per %d steps" % (k["gpu_s"], k["steps"]))
    for row in k["rows"][:6]:
        print("  %5.1f%%  %8.1f ms  %6d calls  %s" % (100 * row["share"], row["us"] / 1e3, row["calls"], row["name"][:80]))
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
exit "${PIPESTATUS[0]}"
