#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Gates 1-3 of the double-single cable spike (PARITY.md § Double-single cable), as one GPU job (it runs
# python itself; queue it, don't nest scruff):
#   scruff --bg --gpu --research --priority low --time-limit 4h -n fleming-ds-gate -- \
#     bash twin/parity/ds_gate.sh [OUT] [NEURON_B_DIR]
#   bash twin/parity/ds_gate.sh --smoke [OUT] ...   # CPU plumbing check: tiny runs, no GPU; judges nothing
#
# 0. smoke: the double-single kernel compiles, and 200 steps of the cable step at 64 lanes stay within
#    the development bounds of the float64 kernel (ds_check.py kernel: one step <= 1e-11 mV, 200 steps
#    <= 3.5e-6 mV), and 20 steps of the kernel on the GPU against the same kernel in interpret mode on
#    the CPU (expected bit-identical; gross error stops). A failure here stops the job before any gate.
# 1. speed: speed.py f64 and f64+cableds at 96, 256 and 1024 copies in this job (3 reps); the ratio at 256
#    copies goes to speed-ratio.txt. Below 1.5 the spike stops here (STOP-gate1, exit 2).
# 2. step (b) on seed 0, 1.5 s against NEURON with the double-single kernel (net.py --dtype f64+cableds),
#    the float64 twin beside it (net.py --pallas) and the two compared step by step (twin_diff.py).
#    Pass: t_div(twin, NEURON) >= t_div(NEURON, NEURON + 1e-6 mV) (none in 1.5 s: none) and spike counts
#    identical to NEURON's in every population, as float64 had. Fail stops the job (STOP-gate2, exit 2).
# 3. batch identity on the GPU (batch_identity.py --dtype f64+cableds): 1, 12 and 256 copies, 50,000 steps
#    (300 ms steady state + 100 ms DBS off + 100 ms closed loop), every state leaf, LFP sample, spike bin
#    and amplitude bit for bit.
# Every python call runs under `timeout`. Results go to OUT (default twin/runs/ds-gate/gate-<time>);
# summary.txt has a PASS / FAIL line per gate. Exit 0 when all three pass.
set -u
SMOKE=0
if [[ ${1:-} == --smoke ]]; then SMOKE=1; shift; fi
cd "$(dirname "$0")/../.." || exit 1   # extras/fleming2020
HERE=$PWD
OUT=${1:-twin/runs/ds-gate/gate-$(date +%m%d-%H%M)}
NB=${2:-/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin/runs/neuron/b}
PY=$HERE/twin/.venv/bin/python
SPEC=f64+cableds
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# scruff passes no custom environment: set it per command. Reserve the card up front (WSL2 slows badly
# when the pool grows on demand); speed.py does it in its own children.
GPUENV=(env XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.95)
SMOKEENV=("${GPUENV[@]}" JAX_PLATFORMS=cuda,cpu)  # the interpret-mode reference runs on the CPU device
SMOKEARGS=(--lanes 64 --steps 200 --interpret-steps 20)
SPEEDARGS=(--copies 96 256 1024 --reps 3)
NETARGS=()
BIARGS=(--sizes 1 12 256)
if (( SMOKE )); then
  GPUENV=(env JAX_PLATFORMS=cpu)
  SMOKEENV=("${GPUENV[@]}")
  SMOKEARGS=(--lanes 8 --steps 5 --interpret-steps 2)
  SPEEDARGS=(--copies 1 --reps 1 --cpu)
  NETARGS=(--cpu --tstop 5)
  BIARGS=(--sizes 1 3 --ss-ms 4 --off-ms 2 --loop-ms 4 --seg-ms 2)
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
summary() {  # writes summary.txt from whatever ran; exit code: 0 when gates 1-3 all passed
  timeout 300 "$PY" -I - "$OUT" "$SMOKE" <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
out, smoke = sys.argv[1], sys.argv[2] == "1"
def load(name):
    try:
        return json.load(open(os.path.join(out, name)))
    except (OSError, ValueError):
        return None
print("double-single cable gates (PARITY.md § Double-single cable), commit %s" % open(os.path.join(out, "commit.txt")).read().split()[0])
if smoke:
    print("SMOKE (CPU, tiny runs): plumbing only; no gate is judged")
res = {}
k = load("smoke.json")
if k is None:
    res[0] = None
    print("gate 0 (smoke): no result")
else:
    res[0] = k["pass"]
    for L, r in k["lanes"].items():
        t = r["trace"]
        print("gate 0 (smoke) %s lanes, %d steps, %s: ds vs f64 kernel first step %.3g mV / gates %.3g, last %.3g mV / %.3g "
              "(f64 kernel vs XLA, last: %.3g mV)" % (L, k["steps"], k["backend"], t[0]["ds_f64_dv_mV"], t[0]["ds_f64_gate"],
                                                      r["max_abs_dv_mV"], r["max_abs_gate"], t[-1]["f64_xla_dv_mV"]))
    for L, r in k["interpret"].items():
        print("gate 0 (smoke) %s lanes, %d steps of the kernel alone: %s vs interpret mode on the CPU: %s, %d values differ, "
              "max %.3g mV / gates %.3g" % (L, r["steps"], r["backend"], "bit-identical" if r["bit_identical"] else "NOT identical",
                                             r["values_differing"], r["max_abs_dv_mV"], r["max_abs_gate"]))
    print("gate 0 (smoke): %s" % ("PASS" if res[0] else "FAIL"))
rows = load("speed.json")
if rows is None:
    res[1] = None
    print("gate 1 (speed): not run")
else:
    by = {(r.get("dtype"), r.get("copies")): r for r in rows}
    for B in sorted({r.get("copies") for r in rows}):
        a, b = by.get(("f64", B), {}), by.get(("f64+cableds", B), {})
        if "sim_ms_per_s_total" in a and "sim_ms_per_s_total" in b:
            print("gate 1 (speed) %5d copies: f64 %8.2f, f64+cableds %8.2f sim ms/s total: %.3fx  (%.1f / %.1f s compile, %.3f / %.3f GB)" % (
                B, a["sim_ms_per_s_total"], b["sim_ms_per_s_total"], b["sim_ms_per_s_total"] / a["sim_ms_per_s_total"],
                a["compile_s"], b["compile_s"], a["peak_vram_GB"], b["peak_vram_GB"]))
        else:
            print("gate 1 (speed) %5d copies: error %s / %s" % (B, a.get("error"), b.get("error")))
    try:
        ratio = float(open(os.path.join(out, "speed-ratio.txt")).read().split()[0])
    except (OSError, ValueError, IndexError):
        ratio = None
    res[1] = None if smoke or ratio is None else ratio >= 1.5
    print("gate 1 (speed): ratio at 256 copies %s (needs >= 1.5): %s" % (
        "?" if ratio is None else "%.3f" % ratio, "(smoke)" if smoke else "PASS" if res[1] else "FAIL"))
b, f, d = load("b-ds.json"), load("b-f64.json"), load("b-diff.json")
if b is None:
    res[2] = None
    print("gate 2 (step (b)): not run")
else:
    floor = b.get("t_div_neuron_perturb_1e-06_ms")
    tdiv = b["t_div_twin_ms"]
    no_div = tdiv is None or (floor is not None and tdiv >= floor)
    same = all(n == t for n, t in b["counts"].values())
    same_f64 = f is not None and all(b["counts"][k] == f["counts"][k] for k in b["counts"])
    res[2] = None if smoke else bool(no_div and same)
    print("gate 2 (step (b)) %.0f ms: t_div(twin, NEURON) %s, t_div(NEURON, NEURON + 1e-6 mV) %s; counts identical to NEURON %s, "
          "to the float64 twin %s; max |dv| vs NEURON %.3g mV, LFP rel %.3g: %s" % (
          b["tstop_ms"], tdiv, floor, same, same_f64, max(b["max_abs_dv_before_div_mV"].values()),
          b["lfp_max_rel_diff_before_div"], "(smoke)" if smoke else "PASS" if res[2] else "FAIL"))
    if f is not None:
        print("  float64 twin, same job: t_div %s, counts identical to NEURON %s, max |dv| vs NEURON %.3g mV" % (
            f["t_div_twin_ms"], all(n == t for n, t in f["counts"].values()), max(f["max_abs_dv_before_div_mV"].values())))
    if d is not None:
        print("  step by step from the float64 twin (%d steps): max |dv| %.3g mV (%s), LFP rel %.3g, rasters identical %s, "
              "first step over 3.5e-6 mV %s (reported, decides nothing)" % (
              d["steps"], max(d["max_abs_dv_mV"].values()), ", ".join("%s %.2g" % kv for kv in d["max_abs_dv_mV"].items()),
              d["lfp_max_rel_diff"], all(d["spikes_identical"].values()), d["first_step_dv_over_tol"]))
bi = load("batch-identity.json")
if bi is None:
    res[3] = None
    print("gate 3 (batch identity): not run")
else:
    res[3] = None if smoke else bool(bi["pass"])
    print("gate 3 (batch identity) %s, %s, %s; sizes %s; %d LFP samples, %d steps: %s" % (
        bi["dtype"], bi["kernel"], bi["backend"], [r["copies"] for r in bi["runs"]], bi["lfp_samples"],
        bi["runs"][0]["steps"], ("(smoke) identical " + str(bi["pass"])) if smoke else "PASS" if res[3] else "FAIL"))
    for c in bi["compared"]:
        if not c["identical"]:
            print("  %d copies, position %d differs: lfp %s, spikes %s, amps %s, steady state %s, end %s" % (
                c["copies"], c["position"], c["lfp_identical"], c["spikes_identical"], c["amps_identical"],
                c["ss_state_identical"], c["end_state_identical"]))
for g in (1, 2, 3):
    print("GATE %d %s" % (g, {True: "PASS", False: "FAIL", None: "NOT JUDGED"}[res.get(g)]))
for name in sorted(os.listdir(out)):
    if name.startswith("STOP"):
        print(name + ": " + open(os.path.join(out, name)).read().strip())
if smoke:  # plumbing: every step left its result
    sys.exit(0 if all(x is not None for x in (k, rows, b, f, d, bi)) else 1)
sys.exit(0 if all(res.get(g) for g in (1, 2, 3)) else 1)
EOF
  return "${PIPESTATUS[0]}"
}
stop() {  # marker name, message, exit code
  echo "$2" > "$OUT/$1"
  log "$1: $2"
  summary
  exit "$3"
}
git -C "$HERE" rev-parse HEAD > "$OUT/commit.txt"
git -C "$HERE" status --short -- twin >> "$OUT/commit.txt"

# 0. smoke
step smoke 1800 "${SMOKEENV[@]}" "$PY" -I twin/parity/ds_check.py kernel "${SMOKEARGS[@]}" --json "$OUT/smoke.json" \
  || stop STOP-smoke "the double-single kernel failed the smoke step (smoke.log): no gate was run" 3

# 1. speed, both specs in this job
step speed 5400 "$PY" -I twin/parity/speed.py --out "$OUT/speed.json" --dtypes f64 "$SPEC" "${SPEEDARGS[@]}"
C=256; (( SMOKE )) && C=1
timeout 60 "$PY" -I - "$OUT/speed.json" "$C" > "$OUT/speed-ratio.txt" <<'EOF'
import json, sys
rows = {(r.get("dtype"), r.get("copies")): r for r in json.load(open(sys.argv[1]))}
c = int(sys.argv[2])
print(rows[("f64+cableds", c)]["sim_ms_per_s_total"] / rows[("f64", c)]["sim_ms_per_s_total"])
EOF
if (( ! SMOKE )); then
  "$PY" -I -c "import sys; sys.exit(0 if float(open(sys.argv[1]).read().split()[0]) >= 1.5 else 1)" "$OUT/speed-ratio.txt" \
    || stop STOP-gate1 "gate 1 failed: f64+cableds / f64 at 256 copies is $(cat "$OUT/speed-ratio.txt" 2>/dev/null || echo '?') (< 1.5 or no result); the spike stops here" 2
fi

# 2. step (b): the double-single twin, the float64 twin beside it, and the two step by step
step b-ds 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NB/base/net.npz" --floor "$NB/pert1e-6/net.npz" \
  --dtype "$SPEC" "${NETARGS[@]}" --json "$OUT/b-ds.json" --save "$OUT/b-ds.npz"
step b-f64 3600 "${GPUENV[@]}" "$PY" -I twin/parity/net.py "$NB/base/net.npz" --pallas "${NETARGS[@]}" \
  --json "$OUT/b-f64.json" --save "$OUT/b-f64.npz"
step b-diff 600 "$PY" -I twin/parity/twin_diff.py "$OUT/b-ds.npz" "$OUT/b-f64.npz" --json "$OUT/b-diff.json"
if (( ! SMOKE )); then
  "$PY" -I - "$OUT/b-ds.json" <<'EOF' || stop STOP-gate2 "gate 2 failed: step (b) diverged from NEURON or the spike counts differ (b-ds.json); the spike stops here" 2
import json, sys
b = json.load(open(sys.argv[1]))
floor = b.get("t_div_neuron_perturb_1e-06_ms")
t = b["t_div_twin_ms"]
ok = (t is None or (floor is not None and t >= floor)) and all(n == m for n, m in b["counts"].values())
sys.exit(0 if ok else 1)
EOF
fi

# 3. batch identity
step batch-identity 3600 "${GPUENV[@]}" "$PY" -I twin/parity/batch_identity.py --dtype "$SPEC" "${BIARGS[@]}" \
  --json "$OUT/batch-identity.json"

summary
exit $?
