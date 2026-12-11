#!/usr/bin/env bash
# Step (c) NEURON runs as ONE job in scruff's normal queue, HEAVY_MEM_SLOTS runs at a time (each run
# whole, ~2 h here). Start it detached:
#   scruff --bg --mem-bound=3 --priority low --time-limit 30h -n fleming-c-neuron \
#     bash twin/parity/neuron_c_queue.sh <out-root> [nseeds]
# (from extras/fleming2020). Each run gets 3 h (scruff timeout: paused time doesn't count). A run whose dbs.npz exists is skipped, so a rerun resumes; a run's own
# work folder is cleared first, so a killed run starts over.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=${1:?out root}
NSEEDS=${2:-16}
WIDTH=${HEAVY_MEM_SLOTS:-1}
SS=${FLEMING_SS_ROOT:-$HOME/research/rl-adaptive-dbs/runs/fleming2020/opri2025-dlep}
one() {  # seed, kind, controller
  local s=$1 kind=$2 ctl=$3 name=$2-s$1 out=$OUT/c/$2-s$1
  [[ -f $out/dbs.npz ]] && { echo "skip $name"; return 0; }
  rm -rf "$out"; mkdir -p "$out"
  local t0; t0=$(date +%s)
  scruff timeout 3h .venv/bin/python -I twin/neuron_net.py dbs --out "$out" --seed "$s" --ss "$SS/steady-state-ss$((s % 5))/steady_state.bin" \
    --controller "$ctl" --runtime-ms 3520 > "$out/log.txt" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s $name"
}
export -f one; export OUT SS
for s in $(seq 0 $((NSEEDS - 1))); do
  printf '%s ol constant:2.5\n%s cl pi\n' "$s" "$s"
done | xargs -P "$WIDTH" -L 1 bash -c 'one "$@"' _
