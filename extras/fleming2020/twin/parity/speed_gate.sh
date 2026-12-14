#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Gate for a faster float64 step, as one GPU job (it runs python itself; queue it, don't nest scruff):
#   scruff --gpu -n fleming-speed-gate -- bash twin/parity/speed_gate.sh [OUT] [NEURON_NET_NPZ] [OLD_COMMIT]
#   bash twin/parity/speed_gate.sh --smoke [OUT] ...   # CPU plumbing check: tiny runs, no GPU, no profile
#
# 1. step (b) on this tree: net.py --pallas against NEURON (pass: no divergence in the run and identical
#    spike counts, as PARITY.md (b) records);
# 2. the same on OLD_COMMIT (default 3f643e2, the end of speed push round 1), from a `git archive` copy in
#    /tmp, and the two twins compared step by step (twin_diff.py: voltages, LFP, rasters); then the two
#    builds on a batched run with DBS on (build_ab.py: 12 copies, 4000 steps, every state leaf);
# 3. speed.py float64 at 12 96 256 1024 copies (3 reps) and profile_step.py at 256 copies float64;
# 4. the kernel's block shape (lanes per program / warps) at 256 copies float64, and the step without the
#    arrivals barrier (FLEMING_TWIN_SPLIT=0), for the defaults to follow the best measured values;
# 5. batch identity (batch_identity.py): one seed alone against the same seed in 12 and 256 copies, float64,
#    the Pallas kernel, 300 ms steady state + 100 ms DBS off + 100 ms closed loop, bit for bit;
# 6. float32 at 256 copies.
# Every python call runs under `timeout`. Results go to OUT (default twin/runs/speed-push/gate-<time>); the
# summary prints at the end. Exit 0 when the gate (1, 2) and the batch identity (5) pass.
set -u
SMOKE=0
if [[ ${1:-} == --smoke ]]; then SMOKE=1; shift; fi
cd "$(dirname "$0")/../.." || exit 1   # extras/fleming2020
HERE=$PWD
OUT=${1:-twin/runs/speed-push/gate-$(date +%m%d-%H%M)}
NET=${2:-/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin/runs/neuron/b/base/net.npz}
OLD=${3:-3f643e2}
PY=$HERE/twin/.venv/bin/python
SHAPES=("32 1" "32 2" "64 1" "64 2" "64 4" "128 2" "128 4")
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# scruff passes no custom environment: set it per command. Reserve the card up front (WSL2 slows badly
# when the pool grows on demand).
GPUENV=(env XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.95)
NETARGS=(--pallas)
SPEEDARGS=()
ABARGS=(--copies 12 --steps 4000 --lanes 100 300 25600 --kernel-steps 200)
BIARGS=(--sizes 1 12 256)
if (( SMOKE )); then
  GPUENV=(env JAX_PLATFORMS=cpu)
  NETARGS=(--cpu --pallas --tstop 5)  # the kernel in interpret mode
  SPEEDARGS=(--cpu)
  ABARGS=(--copies 2 --steps 300 --lanes 100 --kernel-steps 20 --kernel xla)
  BIARGS=(--sizes 1 3 --ss-ms 4 --off-ms 2 --loop-ms 4 --seg-ms 2)
  SHAPES=("32 1")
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
git -C "$HERE" rev-parse HEAD > "$OUT/commit.txt"
git -C "$HERE" status --short -- twin >> "$OUT/commit.txt"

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
if (( SMOKE )) && ! grep -q "def _interpret" "$OLDTREE/twin/fleming_twin/kernels.py"; then
  OLDARGS=(--cpu --tstop 5)  # an old kernel without interpret mode: both run XLA on the CPU
  NETARGS=(--cpu --tstop 5)
  step b-new 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NET" "${NETARGS[@]}" --json "$OUT/b-new.json" --save "$OUT/b-new.npz"
fi
(cd "$OLDTREE" && step b-old 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NET" "${OLDARGS[@]}" \
  --json "$OUT/b-old.json" --save "$OUT/b-old.npz")
step b-diff 600 "$PY" -I twin/parity/twin_diff.py "$OUT/b-new.npz" "$OUT/b-old.npz" --json "$OUT/b-diff.json"
step build-ab 1800 "${GPUENV[@]}" "$PY" -I twin/parity/build_ab.py --old "$OLDTREE/twin" "${ABARGS[@]}" --json "$OUT/build-ab.json"

# 3. speed and profile (speed.py reserves the card in its own child processes)
if (( SMOKE )); then
  step speed-f64 1800 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64.json" --copies 1 --dtypes f64 --reps 1 --cpu
else
  step speed-f64 5400 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64.json" --copies 12 96 256 1024 --dtypes f64 --reps 3
  step profile-f64-256 1800 "${GPUENV[@]}" "$PY" -I twin/parity/profile_step.py --copies 256 --dtype f64 \
    --out "$OUT/profile-f64-256"
fi

# 4. block shapes, and the arrivals barrier off
C256=256; REPS=3
if (( SMOKE )); then C256=1; REPS=1; fi
for shape in "${SHAPES[@]}"; do
  set -- $shape
  step "blk-f64-$C256-blk$1-w$2" 1800 env FLEMING_TWIN_BLK=$1 FLEMING_TWIN_WARPS=$2 \
    "$PY" -I twin/parity/speed.py --out "$OUT/blk-f64-$C256-blk$1-w$2.json" --copies $C256 --dtypes f64 --reps $REPS "${SPEEDARGS[@]}"
done
step "speed-f64-$C256-nosplit" 1800 env FLEMING_TWIN_SPLIT=0 \
  "$PY" -I twin/parity/speed.py --out "$OUT/speed-f64-$C256-nosplit.json" --copies $C256 --dtypes f64 --reps $REPS "${SPEEDARGS[@]}"

# 5. batch identity
step batch-identity 2400 "${GPUENV[@]}" "$PY" -I twin/parity/batch_identity.py "${BIARGS[@]}" --json "$OUT/batch-identity.json"

# 6. float32
step "speed-f32-$C256" 1800 "$PY" -I twin/parity/speed.py --out "$OUT/speed-f32-$C256.json" --copies $C256 --dtypes f32 --reps $REPS "${SPEEDARGS[@]}"

# summary
timeout 300 "$PY" -I - "$OUT" "$SMOKE" <<'EOF' | tee "$OUT/summary.txt"
import glob, json, os, sys
out = sys.argv[1]
smoke = sys.argv[2] == "1"
if smoke:
    print("SMOKE (CPU, tiny runs): step (b) counts cover NEURON's whole run, so they can't match here; "
          "against NEURON only the plumbing is judged")
def load(name):
    p = os.path.join(out, name)
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
ok = True
for tag in ("new", "old"):
    r = load("b-%s.json" % tag)
    if r is None:
        print("step (b) %s: no result" % tag); ok = False; continue
    same = all(a == b for a, b in r["counts"].values())
    passed = r["t_div_twin_ms"] is None and same
    ok &= passed or tag == "old" or smoke
    print("step (b) %s: %s  t_div %s  identical counts %s  max|dv| vs NEURON %.3g mV  LFP rel %.3g" % (
        tag, "(smoke)" if smoke else "PASS" if passed else "FAIL",r["t_div_twin_ms"], same, max(r["max_abs_dv_before_div_mV"].values()),
        r["lfp_max_rel_diff_before_div"]))
d = load("b-diff.json")
if d is None:
    print("new vs old: no result"); ok = False
else:
    ok &= d["pass"]
    print("new vs old, step (b), %d steps: %s  max|dv| %.3g mV (%s)  LFP max rel %.3g  rasters identical %s" % (
        d["steps"], "PASS" if d["pass"] else "FAIL", max(d["max_abs_dv_mV"].values()),
        ", ".join("%s %.2g" % kv for kv in d["max_abs_dv_mV"].items()), d["lfp_max_rel_diff"],
        all(d["spikes_identical"].values())))
d = load("build-ab.json")
if d is None:
    print("new vs old, batched with DBS: no result"); ok = False
else:
    ok &= d["pass"]
    kv = {L: r["v"] for L, r in d["kernel_check"].items()}
    print("new vs old, batched with DBS (%d copies, %d steps, %s %s): %s  max|dv| %.3g mV  max state diff %.3g  "
          "LFP rel %.3g  spikes identical %s  bit-identical %s; cable step alone, %d steps, max|dv| by lanes %s" % (
          d["copies"], d["steps"], d["kernel"], d["backend"], "PASS" if d["pass"] else "FAIL", d["max_abs_dv_mV"],
          d["max_abs_state_diff"], d["lfp_max_rel_diff"], d["spikes_identical"], d["bit_identical"], d["kernel_steps"],
          ", ".join("%s: %.2g" % x for x in kv.items())))
def rows(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return []
def fmt(row):
    if "error" in row:
        return "error: " + row["error"]
    return "%8.2f sim ms/s total, %.1f s compile, %.3f GB" % (row["sim_ms_per_s_total"], row["compile_s"], row["peak_vram_GB"])
for p in sorted(glob.glob(os.path.join(out, "speed-*.json"))):
    for row in rows(p):
        print("%-28s %s x%-5s %s" % (os.path.basename(p)[:-5], row.get("dtype"), row.get("copies"), fmt(row)))
blk = []
for p in sorted(glob.glob(os.path.join(out, "blk-*.json"))):
    name = os.path.basename(p)[:-5]
    shape = name.split("-blk")[1]
    for row in rows(p):
        print("%-28s %s x%-5s %s" % (name, row.get("dtype"), row.get("copies"), fmt(row)))
        if "error" not in row:
            blk.append((row["sim_ms_per_s_total"], shape))
if blk:
    best = max(blk)
    print("block shapes (lanes-w-warps), fastest first: " + ", ".join("%s %.0f" % (s, v) for v, s in sorted(blk, reverse=True)))
    print("best block shape: %s (%.2f sim ms/s); the default is 64 lanes, 2 warps (FLEMING_TWIN_BLK / FLEMING_TWIN_WARPS)" % (best[1], best[0]))
k = load("profile-f64-256/kernels.json")
if k:
    print("profile 256 f64: %.2f s GPU per %d steps" % (k["gpu_s"], k["steps"]))
    for row in k["rows"][:8]:
        print("  %5.1f%%  %8.1f ms  %6d calls  %s" % (100 * row["share"], row["us"] / 1e3, row["calls"], row["name"][:80]))
b = load("batch-identity.json")
bi = bool(b and b["pass"])
if b is None:
    print("batch identity: no result")
else:
    print("batch identity (%s, %s, %s; sizes %s; %d LFP samples, %d steps): %s" % (
        b["dtype"], b["kernel"], b["backend"], [r["copies"] for r in b["runs"]], b["lfp_samples"], b["runs"][0]["steps"],
        "PASS" if bi else "FAIL"))
    for c in b["compared"]:
        if not c["identical"]:
            print("  %d copies, position %d: lfp %s (max %.3g%s), spikes %s, amps %s, steady state %s (%d leaves), end %s (%d leaves) %s" % (
                c["copies"], c["position"], c["lfp_identical"], c["lfp_max_abs_diff"],
                ", first at %.1f ms (%s)" % (c["lfp_first_diff"]["t_ms"], c["lfp_first_diff"]["phase"]) if "lfp_first_diff" in c else "",
                c["spikes_identical"], c["amps_identical"], c["ss_state_identical"], c["ss_state_leaves_differing"],
                c["end_state_identical"], c["end_state_leaves_differing"], json.dumps(c["ss_state_worst"] or c["end_state_worst"])))
print("GATE", "PASS" if ok else "FAIL")
print("BATCH IDENTITY", "PASS" if bi else "FAIL")
sys.exit(0 if ok and bi else 1)
EOF
exit "${PIPESTATUS[0]}"
