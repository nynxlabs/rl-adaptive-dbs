#!/usr/bin/env bash
# Biswas & An 2024 gap tests on the twin (studies/README.md § Biswas & An 2024: gap tests), one GPU job,
# from extras/fleming2020 of a worktree at a committed twin; only after the parity judgment passed:
#   (in our job queue: GPU, low priority, 20h limit) \
#     bash twin/parity/biswas_gaps_gpu.sh <paper-only checkout> <out dir> <the judgment's VERDICT-heldout.json>
# Two 8-seed batches (twin seeds 0-7, 8-15) of every variant with the in-batch first pass (280 copies
# each, double-single), each scored as soon as it ends, then the float64 spot check (first pass and B1,
# seeds 0-3), reported only. The stages' limits add to 19 h, inside the job's 20 h.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
ROOT=${1:?paper-only checkout}
OUT=${2:?out dir}
VERDICT=${3:?the parity judgment verdict file}
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if ! python3 -c "import json,sys; v=json.load(open(sys.argv[1])); sys.exit(0 if v.get('judgment') and v.get('overall')=='pass' else 1)" "$VERDICT"; then
  echo "refusing: $VERDICT is not a passed parity judgment (the gap tests run only after a pass)"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ] || \
   [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted twin code or adapters/controllers; commit first"; exit 2
fi
mkdir -p "$OUT"
echo "$(date -Is) biswas gap tests, twin $(git rev-parse HEAD), root $(git -C "$ROOT" rev-parse --short HEAD)"
RUN="twin/.venv/bin/python -I twin/studies/biswas2024.py run --root $ROOT"
GAPS="twin/.venv/bin/python -I twin/studies/biswas2024.py gaps --root $ROOT"
rc_all=0
for first in 0 8; do
  t0=$(date +%s)
  limit 8h $RUN --out "$OUT/ds" --seed-start $first --seeds 8 --variants twin/studies/biswas2024_variants.json \
    --reading gap-tests > "$OUT/ds.seeds$first.log" 2>&1
  rc=$?; echo "$(date -Is) seeds $first-$((first + 7)) rc=$rc $(( $(date +%s) - t0 ))s"; (( rc )) && rc_all=$rc
  timeout 900 $GAPS --out "$OUT/ds" --json "$OUT/gaps.json.new" > "$OUT/gaps.txt.new" 2>&1 \
    && mv "$OUT/gaps.json.new" "$OUT/gaps.json" && mv "$OUT/gaps.txt.new" "$OUT/gaps.txt"
  echo "$(date -Is) scored rc=$?"
done
t0=$(date +%s)
limit 3h $RUN --out "$OUT/f64-spot" --seed-start 0 --seeds 4 --dtype f64 \
  --variants twin/studies/biswas2024_variants_spot.json --reading gap-tests-float64-spot > "$OUT/f64-spot.log" 2>&1
rc=$?; echo "$(date -Is) float64 spot rc=$rc $(( $(date +%s) - t0 ))s"; (( rc )) && rc_all=$rc
timeout 900 $GAPS --out "$OUT/f64-spot" --json "$OUT/f64-spot/gaps.json" > "$OUT/f64-spot/gaps.txt" 2>&1
echo "$(date -Is) float64 spot scored rc=$?"
exit $rc_all
