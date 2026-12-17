#!/usr/bin/env bash
# The Table 2 gap-test reruns (twin/studies/README.md § Gap tests, pre-registered dec 15 2026): every
# flip in gaptests_variants.json, only the scenarios and controllers each flip affects, in ONE batch per
# seed chunk with the in-batch first-pass control (copies = variants x labels: 62 per seed), then G11's
# own batch (gaptests_settle.json, 4 copies per seed; GAPTESTS_NO_SETTLE=1 skips it), then the CPU
# scoring; the script exits with the first failing rc. A finished chunk (its table.json) is skipped on
# a rerun. Start detached, from extras/fleming2020:
#   scruff --bg --gpu --research --priority low --time-limit 26h -n fleming-gaptests \
#     bash twin/studies/gaptests_queue.sh <paper-only selftuning checkout>
# Settings (environment):
#   GAPTESTS_CHUNKS="first-seed:count ..."  main batches (default "0:4", the 4-seed pass of dec 16)
#   GAPTESTS_SETTLE=first-seed:count         G11's batch (default 0:4)
#   GAPTESTS_DTYPE                           f64 (default) or f64+cableds (PARITY.md § Double-single cable)
#   GAPTESTS_OUT                             variant chunks (default twin/runs/table2-f64-gaptests/reruns)
#   GAPTESTS_FIRST, GAPTESTS_VERDICT         the stored first pass and the step (c) verdict that unseals it
#   GAPTESTS_LIMIT                           scruff timeout per batch (default 16h)
#   GAPTESTS_SCORE_EACH=1                    score after every batch too, so a stopped job leaves a reading
# The 16-seed sweep (README § Gap tests: the 16-seed sweep, pre-registered dec 17 2026) runs from the
# feature/fleming-gap-sweep worktree with GAPTESTS_DTYPE=f64+cableds, GAPTESTS_CHUNKS="4:4 8:4 12:4 0:4",
# GAPTESTS_SETTLE=0:16 and GAPTESTS_OUT/FIRST/VERDICT pointing at the fleming-jax worktree's runs.
# Pauses: `scruff timeout` stops its clock while scruff pauses the job.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
ROOT=${1:?selftuning checkout (paper-only)}
CHUNKS=${GAPTESTS_CHUNKS:-0:4}
SETTLE=${GAPTESTS_SETTLE:-0:4}
DTYPE=${GAPTESTS_DTYPE:-f64}
LIMIT=${GAPTESTS_LIMIT:-16h}
OUT=${GAPTESTS_OUT:-twin/runs/table2-f64-gaptests/reruns}
FIRST=${GAPTESTS_FIRST:-twin/runs/table2-f64/table2}
VERDICT=${GAPTESTS_VERDICT:-twin/runs/verdict-c/f64.json}
mkdir -p "$OUT"
echo "$(date -Is) gap-test reruns, $DTYPE, twin $(git rev-parse --short HEAD), root $ROOT ($(git -C "$ROOT" rev-parse --short HEAD)), chunks $CHUNKS, G11 $SETTLE, out $OUT"

score() {
  timeout 1800 twin/.venv/bin/python -I twin/studies/gaptests.py reruns --root "$ROOT" --first "$FIRST" \
    --unseal "$VERDICT" --out "$OUT" --json "${OUT%/reruns}/reruns.json" > "${OUT%/reruns}/reruns.txt" 2>&1
  local rc=$?
  echo "$(date -Is) scored rc=$rc ($1) -> ${OUT%/reruns}/reruns.txt"
  return $rc
}
for c in $CHUNKS; do
  s0=${c%:*} n=${c#*:}
  t0=$(date +%s)
  scruff timeout "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT" \
    --seed-start "$s0" --seeds "$n" --dtype "$DTYPE" --variants twin/studies/gaptests_variants.json \
    --reading gap-tests > "$OUT.seeds$s0.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) seeds $s0-$((s0 + n - 1))"
  [[ $rc == 0 ]] || exit $rc
  [[ -n ${GAPTESTS_SCORE_EACH:-} ]] && score "after seeds $s0-$((s0 + n - 1))"
done
# G11: scenario 2 with 6 s more at low drive before the pre-roll, its own batch (one time axis per batch),
# paired with the main batches' first-pass control (so its seeds must be in CHUNKS).
if [[ -z ${GAPTESTS_NO_SETTLE:-} ]]; then
  s0=${SETTLE%:*} n=${SETTLE#*:}
  t0=$(date +%s)
  scruff timeout "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT/settle" \
    --seed-start "$s0" --seeds "$n" --dtype "$DTYPE" --variants twin/studies/gaptests_settle.json \
    --reading gap-tests > "$OUT.settle.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) G11 settle, seeds $s0-$((s0 + n - 1))"
  [[ $rc == 0 ]] || exit $rc
fi
score "all batches"
