#!/usr/bin/env bash
# Step (c) NEURON runs through scruff's test lane, one at a time, each under a hard timeout
# (the normal queue can be held for days by a long job). Start it as a light user service:
#   systemd-run --user --unit=fleming-c-lane bash twin/parity/neuron_c_lane.sh <out-root>
# A run whose dbs.npz exists is skipped, so a restart resumes.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=${1:?out root}
SS=${FLEMING_SS_ROOT:-$HOME/research/rl-adaptive-dbs/runs/fleming2020/opri2025-dlep}
for s in $(seq 0 15); do
  k=$((s % 5))
  for spec in "ol:constant:2.5" "cl:pi"; do
    name=${spec%%:*}-s$s; ctl=${spec#*:}; out=$OUT/c/$name
    [[ -f $out/dbs.npz ]] && { echo "skip $name"; continue; }
    mkdir -p "$out"
    t0=$(date +%s)
    scruff --test -n fleming-c-$name bash -c "timeout 3300 .venv/bin/python -I twin/neuron_net.py dbs --out $out --seed $s --ss $SS/steady-state-ss$k/steady_state.bin --controller $ctl --runtime-ms 3520 > $out/log.txt 2>&1"
    echo "$(date -Is) rc=$? $(( $(date +%s) - t0 ))s $name"
  done
done
