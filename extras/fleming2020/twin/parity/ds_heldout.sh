#!/usr/bin/env bash
# Double-single gate 5, the one held-out judgment (PARITY.md § Double-single cable): the frozen spec
# f64+cableds, twin code at 97dbaeb (the code gates 1-4 ran; checked below), step (c)'s twin design on the
# reserve seeds 32-47 against runs/neuron-reserve. Then, after the verdict is written, gate 6: the float64
# twin on the same seeds, --held-out-secondary (decides nothing). From extras/fleming2020:
#   scruff --bg --gpu --research --priority low --time-limit 14h -n fleming-ds-heldout bash twin/parity/ds_heldout.sh
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
FROZEN=97dbaeb
D=twin/runs/ds-gate/heldout
NEU=${FLEMING_RESERVE:-/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin/runs/neuron-reserve/c}
if ! git diff --quiet "$FROZEN" HEAD -- twin/fleming_twin twin/parity/stats.py; then echo "twin code differs from $FROZEN: refusing"; exit 2; fi
mkdir -p "$D/f64+cableds" "$D/f64"
echo "$(date -Is) gate 5: f64+cableds at $FROZEN, seeds 32-47, against $NEU"
scruff timeout 6h twin/.venv/bin/python -I twin/parity/stats.py twin --out "$D/f64+cableds" --dtype f64+cableds --seeds 16 --seed-start 32 \
  > "$D/f64+cableds/run.log" 2>&1 || { echo "twin run rc=$?"; exit 1; }
timeout 900 twin/.venv/bin/python -I twin/parity/stats.py compare --twin "$D/f64+cableds" --neuron "$NEU" --held-out-final "$FROZEN" \
  --json "$D/f64+cableds/verdict.json" > "$D/f64+cableds/verdict.txt" 2>&1
echo "$(date -Is) gate 5 compare rc=$?"
[[ -s $D/f64+cableds/verdict.json ]] || { echo "no verdict written: not running the secondary"; exit 1; }
echo "$(date -Is) gate 6 (secondary, decides nothing): f64 on seeds 32-47"
scruff timeout 8h twin/.venv/bin/python -I twin/parity/stats.py twin --out "$D/f64" --dtype f64 --seeds 16 --seed-start 32 \
  > "$D/f64/run.log" 2>&1 || { echo "f64 twin run rc=$?"; exit 1; }
timeout 900 twin/.venv/bin/python -I twin/parity/stats.py compare --twin "$D/f64" --neuron "$NEU" --held-out-secondary \
  --json "$D/f64/verdict.json" > "$D/f64/verdict.txt" 2>&1
echo "$(date -Is) gate 6 compare rc=$?"
