#!/usr/bin/env bash
# The Table 2 gap-test reruns (twin/studies/README.md § Gap tests, pre-registered dec 15 2026): every
# flip in gaptests_variants.json, seeds 0-3, only the scenarios and controllers each flip affects, in
# ONE batch per seed chunk with the in-batch first-pass control (copies = variants x labels: 62 per
# seed, 248 for seeds 0-3), then G11's own 16-copy batch (GAPTESTS_NO_SETTLE=1 skips it), then the
# CPU scoring; the script exits with the first failing rc. A finished chunk (its table.json) is
# skipped on a rerun. Start detached, from extras/fleming2020:
#   scruff --bg --gpu --research --priority low --time-limit 26h -n fleming-gaptests \
#     bash twin/studies/gaptests_queue.sh <paper-only selftuning checkout>
# Chunks: GAPTESTS_CHUNKS="first-seed:count ..." (default "0:4", one 248-copy batch, about 14 h of
# GPU extrapolated from the measured float64 throughput; "0:2 2:2" makes two 124-copy chunks of
# about 8 h each, if a lost chunk must stay well under 12 h).
# Pauses: `scruff timeout` stops its clock while scruff pauses the job.
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
ROOT=${1:?selftuning checkout (paper-only)}
CHUNKS=${GAPTESTS_CHUNKS:-0:4}
LIMIT=${GAPTESTS_LIMIT:-16h}
OUT=twin/runs/table2-f64-gaptests/reruns
FIRST=twin/runs/table2-f64/table2
VERDICT=twin/runs/verdict-c/f64.json
mkdir -p "$OUT"
echo "$(date -Is) gap-test reruns, f64, root $ROOT ($(git -C "$ROOT" rev-parse --short HEAD)), chunks $CHUNKS"
for c in $CHUNKS; do
  s0=${c%:*} n=${c#*:}
  t0=$(date +%s)
  scruff timeout "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT" \
    --seed-start "$s0" --seeds "$n" --dtype f64 --variants twin/studies/gaptests_variants.json \
    --reading gap-tests > "$OUT.seeds$s0.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) seeds $s0-$((s0 + n - 1))"
  [[ $rc == 0 ]] || exit $rc
done
# G11: scenario 2 with 6 s more at low drive before the pre-roll, its own batch (one time axis per batch):
# 16 copies, seeds 0-3, about 5 h of GPU (extrapolated); paired with the main batches' first-pass control.
if [[ -z ${GAPTESTS_NO_SETTLE:-} ]]; then
  t0=$(date +%s)
  scruff timeout "$LIMIT" twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT/settle" \
    --seed-start 0 --seeds 4 --dtype f64 --variants twin/studies/gaptests_settle.json \
    --reading gap-tests > "$OUT.settle.log" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s (wall, paused time included) G11 settle, seeds 0-3"
  [[ $rc == 0 ]] || exit $rc
fi
timeout 1800 twin/.venv/bin/python -I twin/studies/gaptests.py reruns --root "$ROOT" --first "$FIRST" \
  --unseal "$VERDICT" --out "$OUT" --json "${OUT%/reruns}/reruns.json" > "${OUT%/reruns}/reruns.txt" 2>&1
rc=$?
echo "$(date -Is) scored rc=$rc -> ${OUT%/reruns}/reruns.txt"
exit $rc
