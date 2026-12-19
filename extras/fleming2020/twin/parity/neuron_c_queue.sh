#!/usr/bin/env bash
# Step (c) NEURON runs (PARITY.md, as amended dec 11): seed s continues from its own steady state
# ss(s), OL and CL, s = FIRST..LAST, as ONE job in our job queue's normal lane, SCRUFF_MEM_SLOTS (the queue's memory-bandwidth slots) at a time.
# ss0..ss4 are the existing ones under FLEMING_SS_ROOT; ss5 and up are made here first, by the same
# runner with seed s, under <out-root>/ss/. Start detached (from extras/fleming2020):
#   (in our job queue: 3 memory-bandwidth slots, low priority, 40h limit) \
#     bash twin/parity/neuron_c_queue.sh <out-root> 5 15
#
# Pauses: the job queue freezes the job's cgroup for other work. Nothing here reads the wall clock (the runner
# gets no timeout; the DBS script runs in-process via twin/neuron_net.py), and `limit` (per
# steady state and per run) stops its clock while paused, so a paused job carries on where it was.
# Patches: steady states need .upstream current except for the DBS scripts (runner.py checks it).
# Stops: steady_state.json (the runner's stamp) and dbs.npz are written last, so they exist only for
# finished work. A rerun skips that and redoes the rest.
# FLEMING_C_DRY=1 prints what would run instead of running it.
# The held-out set (PARITY.md § Held-out set), pinned to step (c)'s patches:
#   ... bash twin/parity/neuron_c_queue.sh twin/runs/neuron-heldout 16 31 \
#     b1b25983ad70cd63f736235ab0de1b9eeb7b46d91ce4263be7d236c9b91f8910
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
OUT=$(realpath -m "${1:?out root}")
FIRST=${2:-0}
LAST=${3:-15}
PIN=${4:-}   # optional: the sha256 the patch set must have (the job queue passes no custom env to jobs)
WIDTH=${SCRUFF_MEM_SLOTS:-${HEAVY_MEM_SLOTS:-1}}
OLD_SS=${FLEMING_SS_ROOT:-$PWD/../../runs/fleming2020/opri2025-dlep}
DRY=${FLEMING_C_DRY:-0}
ss_dir() {  # seed -> its steady-state folder
  if (( $1 < 5 )); then echo "$OLD_SS/steady-state-ss$1"; else echo "$OUT/ss/steady-state-ss$1"; fi
}
make_ss() {  # seed
  local s=$1 dir; dir=$(ss_dir "$s")
  [[ -f $dir/steady_state.json ]] && { echo "skip ss$s"; return 0; }
  (( s < 5 )) && { echo "missing $dir (an existing steady state)"; return 1; }
  if [[ $DRY == 1 ]]; then echo "steady state ss$s -> $dir"; return 0; fi
  mkdir -p "$dir"
  local t0; t0=$(date +%s)
  limit 3h .venv/bin/python -I runner.py steady-state --out "$dir" --seed "$s" > "$dir.log" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) ss$s"
}
one() {  # seed, kind, controller
  local s=$1 kind=$2 ctl=$3 name=$2-s$1 out=$OUT/c/$2-s$1
  [[ -f $out/dbs.npz ]] && { echo "skip $name"; return 0; }
  if [[ $DRY == 1 ]]; then echo "run $name ($(ss_dir "$s"), $ctl)"; return 0; fi
  [[ -f $(ss_dir "$s")/steady_state.json ]] || { echo "no steady state for $name"; return 1; }
  [[ $(cat .upstream/.applied-patches.json) == "$APPLIED0" ]] || { echo "refusing $name: .upstream's patches changed since the job started"; return 1; }
  rm -rf "$out"; mkdir -p "$out"
  local t0; t0=$(date +%s)
  limit 4h .venv/bin/python -I twin/neuron_net.py dbs --out "$out" --seed "$s" --ss "$(ss_dir "$s")/steady_state.bin" \
    --controller "$ctl" --runtime-ms 3520 > "$out/log.txt" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) $name"
}
# DBS runs use .upstream's DBS script as applied (the runs kept from the first design used patches
# 0001-0002): every run of this job must see the same, so the job pins what it found at start.
APPLIED0=$(cat .upstream/.applied-patches.json)
# A 4th argument pins the patch set to an earlier one (the held-out set uses step (c)'s): the job
# refuses to start if .upstream differs.
if [[ -n $PIN && $APPLIED0 != *"\"$PIN\""* ]]; then
  echo "refusing: .upstream's patches are $APPLIED0, not sha256 $PIN"; exit 1
fi
export -f ss_dir make_ss one; export OUT OLD_SS DRY APPLIED0
echo "$(date -Is) seeds $FIRST..$LAST, $WIDTH at a time; .upstream patches: $APPLIED0"
seq "$FIRST" "$LAST" | xargs -P "$WIDTH" -I{} bash -c 'make_ss {}'
for s in $(seq "$FIRST" "$LAST"); do
  printf '%s ol constant:2.5\n%s cl pi\n' "$s" "$s"
done | xargs -P "$WIDTH" -L 1 bash -c 'one "$@"' _
