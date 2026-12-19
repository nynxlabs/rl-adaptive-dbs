#!/usr/bin/env bash
# Biswas & An 2024 drive x ramp sensitivity map on the twin (studies/README.md § Biswas & An 2024: drive
# x ramp sensitivity map), one GPU job, from extras/fleming2020 of a worktree at a committed twin:
#   (in our job queue: GPU, low priority, 20h limit) \
#     bash twin/parity/biswas_grid_gpu.sh <paper-only checkout> <out dir> <the judgment's VERDICT-heldout.json> \
#       <the gap tests' out dir>
# Four 4-seed batches (twin seeds 0-15, 300 copies each, double-single), each scored as soon as it ends
# (with the run check against the gap tests' copies), then the float64 spot check (first pass and the
# 0.230 nA row, seeds 0-3), reported only. Checkpoints every 30 min, newest one kept; each stage refuses
# to start, or checkpoints and exits 75, under 10 GB free disk, and the job stops there (the same
# command resumes). The stages' limits add to 19 h, inside the job's 20 h.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
ROOT=${1:?paper-only checkout}
OUT=${2:?out dir}
VERDICT=${3:?the parity judgment verdict file}
GAPS_OUT=${4:?the gap tests out dir}
MIN_FREE_GB=10
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if ! python3 -c "import json,sys; v=json.load(open(sys.argv[1])); sys.exit(0 if v.get('judgment') and v.get('overall')=='pass' else 1)" "$VERDICT"; then
  echo "refusing: $VERDICT is not a passed parity judgment"; exit 2
fi
JUDGED=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['twin_commit'])" "$VERDICT")
if ! git diff --quiet "$JUDGED" HEAD -- twin/fleming_twin; then
  echo "refusing: the twin model (twin/fleming_twin) changed since the judged commit $JUDGED"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ] || \
   [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted twin code or adapters/controllers; commit first"; exit 2
fi
mkdir -p "$OUT"
echo "$(date -Is) biswas drive x ramp map, twin $(git rev-parse HEAD), root $(git -C "$ROOT" rev-parse --short HEAD)"
RUN="twin/.venv/bin/python -I twin/studies/biswas2024.py run --root $ROOT --checkpoint-keep 1 --min-free-gb $MIN_FREE_GB"
GRID="twin/.venv/bin/python -I twin/studies/biswas2024.py grid --root $ROOT"
stage() {  # name limit log args...: one run; stop the job on a low-disk exit
  local name=$1 lim=$2 log=$3; shift 3
  local t0; t0=$(date +%s)
  limit "$lim" $RUN "$@" > "$log" 2>&1
  local rc=$?
  echo "$(date -Is) $name rc=$rc $(( $(date +%s) - t0 ))s, $(df -BG --output=avail "$OUT" | tail -1 | tr -d ' ') free"
  if grep -qE "under $MIN_FREE_GB GB free|refusing to start" "$log"; then
    echo "$(date -Is) stopping the job: low disk ($(grep -hE "under $MIN_FREE_GB GB free|refusing to start" "$log" | tail -1))"
    exit 75
  fi
  return $rc
}
rc_all=0
for first in 0 4 8 12; do
  stage "seeds $first-$((first + 3))" 4h "$OUT/ds.seeds$first.log" --out "$OUT/ds" --seed-start $first --seeds 4 \
    --variants twin/studies/biswas2024_grid.json --reading drive-x-ramp-map || rc_all=$?
  timeout 900 $GRID --out "$OUT/ds" --repeat-of "$GAPS_OUT/ds" --json "$OUT/grid.json.new" > "$OUT/grid.txt.new" 2>&1 \
    && mv "$OUT/grid.json.new" "$OUT/grid.json" && mv "$OUT/grid.txt.new" "$OUT/grid.txt"
  echo "$(date -Is) scored rc=$?"
done
stage "float64 spot" 3h "$OUT/f64-spot.log" --out "$OUT/f64-spot" --seed-start 0 --seeds 4 --dtype f64 \
  --variants twin/studies/biswas2024_grid_spot.json --reading drive-x-ramp-map-float64-spot || rc_all=$?
timeout 900 $GRID --out "$OUT/f64-spot" --repeat-of "$GAPS_OUT/f64-spot" --json "$OUT/f64-spot/grid.json" \
  > "$OUT/f64-spot/grid.txt" 2>&1
echo "$(date -Is) float64 spot scored rc=$?"
exit $rc_all
