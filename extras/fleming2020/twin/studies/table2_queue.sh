#!/usr/bin/env bash
# The twin's Table 2 rerun (twin/studies/README.md § Table 2 rerun plan), SEALED: it stores runs and
# computes no scores. One GPU job, chunk after chunk; a finished chunk (its table.json) is skipped on a
# rerun, so a stopped job loses at most the chunk it was in. Start detached (from extras/fleming2020):
#   (in our job queue: GPU, low priority, 160h limit) \
#     bash twin/studies/table2_queue.sh <selftuning checkout> [f64|f32]
# Chunks (first seed:count): float32 ran 2-seed chunks. float64 is slow at small batches (PARITY.md
# § Speed), so after its first 2-seed chunk it runs 8-seed chunks (the maintainers' pick, dec 12 2026).
# Pauses: nothing reads the wall clock but the progress lines; the job queue's `limit` stops while paused.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
ROOT=${1:?selftuning checkout (paper-only)}
DT=${2:-f64}
RUNS=twin/runs/table2-$DT
if [[ $DT == f64 ]]; then
  TABLE2="0:2 2:8 10:6"; S2LOW="0:4"; LIMIT=30h   # measured dec 12: 2 seeds ~8 h in float64
else
  TABLE2="0:2 2:2 4:2 6:2 8:2 10:2 12:2 14:2"; S2LOW="0:2 2:2"; LIMIT=3h
fi
chunk() {  # out, first-seed:count, extra args...
  local out=$1 s0=${2%:*} n=${2#*:}; shift 2
  local t0; t0=$(date +%s)
  limit "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --sealed --root "$ROOT" --out "$out" \
    --seed-start "$s0" --seeds "$n" --dtype "$DT" "$@" > "$out.seeds$s0.log" 2>&1
  local rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) $out seeds $s0-$((s0 + n - 1))"
  return $rc
}
mkdir -p "$RUNS"
echo "$(date -Is) Table 2 rerun, $DT, root $ROOT ($(git -C "$ROOT" rev-parse --short HEAD)), sealed"
for c in $TABLE2; do   # Table 2: s1-s3, Table 2's controllers, low drive 0.218 nA
  chunk "$RUNS/table2" "$c" --low 0.218 || exit 1
done
for c in $S2LOW; do    # scenario 2 low-drive study, seeds 0-3: 0.212 and 0.2195 nA (0.218 is above)
  chunk "$RUNS/s2-low" "$c" --scenarios s2 --low 0.212 0.2195 || exit 1
done
echo "$(date -Is) done"
