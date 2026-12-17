#!/usr/bin/env bash
# Double-single gate 4 (PARITY.md § Double-single cable): Table 2 under f64+cableds on seeds 0-15 (208
# copies, one batch), then the comparison against the stored float64 first pass. From extras/fleming2020:
#   scruff --bg --gpu --research --priority low --time-limit 14h -n fleming-ds-table2 \
#     bash twin/parity/ds_table2.sh <paper-only selftuning checkout>
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
ROOT=${1:?selftuning checkout (paper-only)}
JAX=${FLEMING_JAX:-/home/nynxbox/research/rl-adaptive-dbs/.worktrees/fleming-jax/extras/fleming2020/twin}
OUT=twin/runs/ds-gate/table2
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT.commit.txt"
echo "$(date -Is) gate 4: Table 2 f64+cableds seeds 0-15, twin $(git rev-parse --short HEAD), root $(git -C "$ROOT" rev-parse --short HEAD)"
t0=$(date +%s)
scruff timeout 13h twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT" \
  --seed-start 0 --seeds 16 --dtype f64+cableds --reading "double-single gate 4" > "$OUT.log" 2>&1
rc=$?
echo "$(date -Is) run rc=$rc $(( $(date +%s) - t0 ))s"
[[ $rc == 0 ]] || exit $rc
timeout 1800 twin/.venv/bin/python -I twin/parity/ds_table2.py --root "$ROOT" --ref "$JAX/runs/table2-f64/table2" \
  --unseal "$JAX/runs/verdict-c/f64.json" --new "$OUT" --json "$OUT.gate4.json" > "$OUT.gate4.txt" 2>&1
rc=$?
echo "$(date -Is) gate 4 rc=$rc -> $OUT.gate4.txt"
exit $rc
