#!/usr/bin/env bash
# Step (c) NEURON runs for seeds FIRST..LAST as ONE job in scruff's normal queue, SCRUFF_MEM_SLOTS runs
# at a time (each run whole, ~2 h here). PARITY.md splits the 16 seeds into two jobs, 0-7 then 8-15,
# with one interim look between them. Start each detached (from extras/fleming2020):
#   scruff --bg --mem-bound=3 --priority low --time-limit 30h -n fleming-c-neuron-a \
#     bash twin/parity/neuron_c_queue.sh <out-root> 0 7
#
# Pauses: scruff freezes the job's cgroup for dev work. Nothing in the run reads the wall clock (the
# DBS script runs in-process via twin/neuron_net.py, no watchdog), and `scruff timeout` (4 h per run; one run alone took ~2 h)
# stops its clock while paused, so a paused run carries on where it was.
# Stops: dbs.npz is written under another name and renamed whole, so it exists only for a finished
# run. A rerun skips those and starts the rest over (a run's own folder is cleared first).
# FLEMING_C_DRY=1 prints what would run instead of running it.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=${1:?out root}
FIRST=${2:-0}
LAST=${3:-15}
WIDTH=${SCRUFF_MEM_SLOTS:-${HEAVY_MEM_SLOTS:-1}}
SS=${FLEMING_SS_ROOT:-$HOME/research/rl-adaptive-dbs/runs/fleming2020/opri2025-dlep}
DRY=${FLEMING_C_DRY:-0}
one() {  # seed, kind, controller
  local s=$1 kind=$2 ctl=$3 name=$2-s$1 out=$OUT/c/$2-s$1
  [[ -f $out/dbs.npz ]] && { echo "skip $name"; return 0; }
  if [[ $DRY == 1 ]]; then echo "run $name (ss$((s % 5)), $ctl)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  local t0; t0=$(date +%s)
  scruff timeout 4h .venv/bin/python -I twin/neuron_net.py dbs --out "$out" --seed "$s" --ss "$SS/steady-state-ss$((s % 5))/steady_state.bin" \
    --controller "$ctl" --runtime-ms 3520 > "$out/log.txt" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) $name"
}
export -f one; export OUT SS DRY
echo "$(date -Is) seeds $FIRST..$LAST, $WIDTH at a time"
for s in $(seq "$FIRST" "$LAST"); do
  printf '%s ol constant:2.5\n%s cl pi\n' "$s" "$s"
done | xargs -P "$WIDTH" -L 1 bash -c 'one "$@"' _
