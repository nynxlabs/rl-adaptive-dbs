#!/usr/bin/env bash
# The twin's Table 2 rerun (twin/studies/README.md § Table 2 rerun plan), SEALED: it stores runs and
# computes no scores. One GPU job, chunk after chunk (2 seeds each), so a stopped job loses at most a
# chunk; a finished chunk (its table.json) is skipped on a rerun. Start detached (from extras/fleming2020):
#   scruff --bg --gpu --priority low --time-limit 24h -n fleming-table2-twin   # f64: --time-limit 160h \
#     bash twin/studies/table2_queue.sh <selftuning checkout> [f32|f64]
# Pauses: nothing reads the wall clock but the progress lines; `scruff timeout` stops while paused.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
ROOT=${1:?selftuning checkout (paper-only)}
DT=${2:-f32}
RUNS=twin/runs/table2-$DT
# A 2-seed chunk took ~78 min in float32; float64 runs ~6-7x slower at this batch size (PARITY.md § Speed).
if [[ $DT == f64 ]]; then CHUNK_LIMIT=16h; else CHUNK_LIMIT=3h; fi
chunk() {  # out, seed-start, extra args...
  local out=$1 s0=$2; shift 2
  local t0; t0=$(date +%s)
  scruff timeout "$CHUNK_LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --sealed --root "$ROOT" --out "$out" \
    --seed-start "$s0" --seeds 2 --dtype "$DT" "$@" > "$out.seeds$s0.log" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) $out seeds $s0-$((s0 + 1))"
  return $rc
}
mkdir -p "$RUNS"
echo "$(date -Is) Table 2 rerun, $DT, root $ROOT ($(git -C "$ROOT" rev-parse --short HEAD)), sealed"
for s0 in 0 2 4 6 8 10 12 14; do   # Table 2: s1-s3, Table 2's controllers, low drive 0.218 nA
  chunk "$RUNS/table2" "$s0" --low 0.218 || exit 1
done
for s0 in 0 2; do                  # scenario 2 low-drive study: 0.212 and 0.2195 nA (0.218 is above)
  chunk "$RUNS/s2-low" "$s0" --scenarios s2 --low 0.212 0.2195 || exit 1
done
echo "$(date -Is) done"
