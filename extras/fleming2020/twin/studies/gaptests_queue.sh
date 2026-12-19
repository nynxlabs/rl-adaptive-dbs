#!/usr/bin/env bash
# The Table 2 gap-test reruns (twin/studies/README.md § Gap tests, pre-registered dec 15 2026): every
# flip in gaptests_variants.json, only the scenarios and controllers each flip affects, in ONE batch per
# seed chunk with the in-batch first-pass control (copies = variants x labels: 62 per seed), then G11's
# own batch (gaptests_settle.json, 4 copies per seed; GAPTESTS_NO_SETTLE=1 skips it), then the CPU
# scoring; the script exits with the first failing rc. A finished chunk (its table.json) is skipped on
# a rerun. Start detached, from extras/fleming2020:
#   (in our job queue: GPU, low priority, 26h limit) \
#     bash twin/studies/gaptests_queue.sh <paper-only selftuning checkout>
# Settings (environment):
#   GAPTESTS_CHUNKS="first-seed:count ..."  main batches (default "0:4", the 4-seed pass of dec 16)
#   GAPTESTS_SETTLE=first-seed:count         G11's batch (default 0:4)
#   GAPTESTS_DTYPE                           f64 (default) or f64+cableds (PARITY.md § Double-single cable)
#   GAPTESTS_OUT                             variant chunks (default twin/runs/table2-f64-gaptests/reruns)
#   GAPTESTS_FIRST, GAPTESTS_VERDICT         the stored first pass and the step (c) verdict that unseals it
#   GAPTESTS_LIMIT                           time limit per batch (default 16h)
#   GAPTESTS_SCORE_EACH=1                    score after every batch too, so a stopped job leaves a reading
# The 16-seed sweep (README § Gap tests: the 16-seed sweep, pre-registered dec 17 2026) runs from the
# feature/fleming-gap-sweep worktree with GAPTESTS_DTYPE=f64+cableds, GAPTESTS_CHUNKS="4:4 8:4 12:4 0:4",
# GAPTESTS_SETTLE=0:16 and GAPTESTS_OUT/FIRST/VERDICT pointing at the fleming-jax worktree's runs.
# Launch for it (about 36 GPU h extrapolated, so a 50 h limit; absolute paths, since this script cd's into
# its own worktree, which has no runs):
#   J=<fleming-jax worktree>/extras/fleming2020/twin/runs
#   (in our job queue: GPU, low priority, 50h limit) env \
#     GAPTESTS_DTYPE=f64+cableds "GAPTESTS_CHUNKS=4:4 8:4 12:4 0:4" GAPTESTS_SETTLE=0:16 GAPTESTS_LIMIT=11h \
#     GAPTESTS_SCORE_EACH=1 GAPTESTS_OUT=$J/table2-ds-gapsweep/reruns GAPTESTS_FIRST=$J/table2-f64/table2 \
#     GAPTESTS_VERDICT=$J/verdict-c/f64.json bash twin/studies/gaptests_queue.sh <paper-only selftuning checkout>
# (`env` inside the command: our job queue passes no GAPTESTS_* from the caller's environment; without them the
# script runs its defaults, and here refuses the missing relative paths.)
# Pauses: `limit` (twin/parity/limit.sh) stops its clock while the job queue pauses the job.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
ROOT=${1:?selftuning checkout (paper-only)}
CHUNKS=${GAPTESTS_CHUNKS:-0:4}
SETTLE=${GAPTESTS_SETTLE:-0:4}
DTYPE=${GAPTESTS_DTYPE:-f64}
LIMIT=${GAPTESTS_LIMIT:-16h}
OUT=${GAPTESTS_OUT:-twin/runs/table2-f64-gaptests/reruns}
FIRST=${GAPTESTS_FIRST:-twin/runs/table2-f64/table2}
VERDICT=${GAPTESTS_VERDICT:-twin/runs/verdict-c/f64.json}
for f in "$FIRST" "$VERDICT"; do [[ -e $f ]] || { echo "missing: $f (relative paths resolve in $(pwd))"; exit 2; }; done
[[ $OUT == /* || -z ${GAPTESTS_OUT:-} ]] || { echo "GAPTESTS_OUT must be absolute: $OUT"; exit 2; }
if [[ -z ${GAPTESTS_NO_SETTLE:-} ]]; then  # G11 pairs with the main batches' control, so its seeds must be in CHUNKS
  for ((s = ${SETTLE%:*}; s < ${SETTLE%:*} + ${SETTLE#*:}; s++)); do
    hit=; for c in $CHUNKS; do (( s >= ${c%:*} && s < ${c%:*} + ${c#*:} )) && hit=1; done
    [[ -n $hit ]] || { echo "G11 seed $s is in no main chunk ($CHUNKS)"; exit 2; }
  done
fi
mkdir -p "$OUT"
echo "$(date -Is) gap-test reruns, $DTYPE, twin $(git rev-parse --short HEAD), root $ROOT ($(git -C "$ROOT" rev-parse --short HEAD)), chunks $CHUNKS, G11 $SETTLE, out $OUT"

score() {  # into .new files, moved over the last reading only when the scorer succeeds
  local base=${OUT%/reruns}/reruns
  rm -f "$base.new.json"
  timeout 1800 twin/.venv/bin/python -I twin/studies/gaptests.py reruns --root "$ROOT" --first "$FIRST" \
    --unseal "$VERDICT" --out "$OUT" --json "$base.new.json" > "$base.new.txt" 2>&1
  local rc=$?
  if [[ $rc == 0 ]]; then mv -f "$base.new.json" "$base.json"; mv -f "$base.new.txt" "$base.txt"; fi
  echo "$(date -Is) scored rc=$rc ($1) -> $base.txt$([[ $rc == 0 ]] || echo " (failed: see $base.new.txt; the last reading stays)")"
  return $rc
}
for c in $CHUNKS; do
  s0=${c%:*} n=${c#*:}
  t0=$(date +%s)
  limit "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT" \
    --seed-start "$s0" --seeds "$n" --dtype "$DTYPE" --variants twin/studies/gaptests_variants.json \
    --reading gap-tests > "$OUT.seeds$s0.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) seeds $s0-$((s0 + n - 1))"
  [[ $rc == 0 ]] || exit $rc
  [[ ${GAPTESTS_SCORE_EACH:-0} == 1 ]] && score "after seeds $s0-$((s0 + n - 1))"
done
# G11: scenario 2 with 6 s more at low drive before the pre-roll, its own batch (one time axis per batch),
# paired with the main batches' first-pass control (so its seeds must be in CHUNKS).
if [[ -z ${GAPTESTS_NO_SETTLE:-} ]]; then
  s0=${SETTLE%:*} n=${SETTLE#*:}
  t0=$(date +%s)
  limit "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT/settle" \
    --seed-start "$s0" --seeds "$n" --dtype "$DTYPE" --variants twin/studies/gaptests_settle.json \
    --reading gap-tests > "$OUT.settle.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) G11 settle, seeds $s0-$((s0 + n - 1))"
  [[ $rc == 0 ]] || exit $rc
fi
score "all batches"
