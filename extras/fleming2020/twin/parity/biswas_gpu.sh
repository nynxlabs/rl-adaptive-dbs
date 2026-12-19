#!/usr/bin/env bash
# Biswas & An 2024 on the twin, the parity runs (PARITY.md § Biswas & An 2024 on the twin), one GPU job,
# from extras/fleming2020 of a worktree frozen at the twin commit to be judged:
#   (in our job queue: GPU, low priority, 16h limit) \
#     bash twin/parity/biswas_gpu.sh <paper-only checkout with adapters/ and controllers/> <out dir> \
#       <the plant runner's runs/biswas2024> [stages]
# stages (default "dev heldout spot"):
#   dev      twin seeds 0-15, double-single, the five controllers (against NEURON 0-4, development);
#   heldout  twin seeds 100-131, double-single (the judgment run; compared once, by hand, with
#            `biswas2024.py compare --held-out-final <commit>` after the development look);
#   spot     twin seeds 100-107 in float64 (the float64 spot check, reported only; compared after the
#            judgment, with --after-verdict).
# The stages' limits add to 15 h, inside the job's 16 h.
# Refuses to start with uncommitted twin code: the runs record the commit they ran on.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh   # limit: our job queue's timeout, or coreutils timeout
ROOT=${1:?paper-only checkout}
OUT=${2:?out dir}
NEURON=${3:?NEURON runs dir (the plant runner output, runs/biswas2024)}
STAGES=${4:-dev heldout spot}
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ]; then
  echo "uncommitted twin code; commit (and freeze) first"; git status --short -- twin; exit 2
fi
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted changes in $ROOT's adapters/ or controllers/ (the scenario, controllers and measures)"; exit 2
fi
mkdir -p "$OUT"
echo "$(date -Is) biswas parity runs ($STAGES), twin $(git rev-parse HEAD), root $(git -C "$ROOT" rev-parse --short HEAD)"
RUN="twin/.venv/bin/python -I twin/studies/biswas2024.py run --root $ROOT"
rc_all=0
step() {  # name, time limit, args...
  local name=$1 lim=$2; shift 2
  local t0; t0=$(date +%s)
  limit "$lim" $RUN "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) $name rc=$rc $(( $(date +%s) - t0 ))s"
  (( rc )) && rc_all=$rc
  return $rc
}
for s in $STAGES; do
  case $s in
    dev)     step dev 4h --out "$OUT/dev-ds" --seed-start 0 --seeds 16 --dtype f64+cableds --reading dev ;;
    heldout) step heldout 5h --out "$OUT/heldout-ds" --seed-start 100 --seeds 32 --dtype f64+cableds --reading heldout ;;
    spot)    step spot 6h --out "$OUT/heldout-f64" --seed-start 100 --seeds 8 --dtype f64 --reading float64-spot ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac
done
if [ -f "$OUT/dev-ds/seeds0-15/table.json" ]; then
  timeout 600 twin/.venv/bin/python -I twin/studies/biswas2024.py compare --root "$ROOT" --out "$OUT/dev-ds" \
    --neuron "$NEURON" --neuron-seeds 0-4 \
    --json "$OUT/dev-ds/compare-dev.json" > "$OUT/dev-ds/compare-dev.txt" 2>&1
  echo "$(date -Is) dev compare rc=$? (development set only; the held-out compare is run by hand)"
fi
exit $rc_all
