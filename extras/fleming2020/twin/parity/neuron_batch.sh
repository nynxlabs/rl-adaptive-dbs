#!/usr/bin/env bash
# Run the NEURON reference runs for parity steps (b) and (c), HEAVY_MEM_SLOTS at a time (the job queue's memory-bandwidth slots).
#   bash twin/parity/neuron_batch.sh <out-root> [b|c|bc]   # (in our job queue: 2 memory-bandwidth slots)
# Each run has its own timeout; a run whose npz already exists is skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=${1:?out root}; WHAT=${2:-bc}; PAR=${HEAVY_MEM_SLOTS:-1}
SS=${FLEMING_SS_ROOT:-$PWD/../../runs/fleming2020/opri2025-dlep}
PY=.venv/bin/python
jobs=()
if [[ $WHAT == *b* ]]; then
  jobs+=("net $OUT/b/base --seed 0 --tstop 1500")
  jobs+=("net $OUT/b/pert1e-10 --seed 0 --tstop 1500 --perturb-mv 1e-10")
  jobs+=("net $OUT/b/pert1e-6 --seed 0 --tstop 1500 --perturb-mv 1e-6")
fi
if [[ $WHAT == *c* ]]; then
  for s in $(seq 0 15); do
    k=$((s % 5))
    jobs+=("dbs $OUT/c/ol-s$s --seed $s --ss $SS/steady-state-ss$k/steady_state.bin --controller constant:2.5 --runtime-ms 3520")
    jobs+=("dbs $OUT/c/cl-s$s --seed $s --ss $SS/steady-state-ss$k/steady_state.bin --controller pi --runtime-ms 3520")
  done
fi
run_one() {
  set -- $1
  mode=$1; out=$2; shift 2
  [[ -f $out/$mode.npz ]] && { echo "skip $out"; return 0; }
  mkdir -p "$out"
  t0=$(date +%s)
  timeout 10800 "$PY" -I twin/neuron_net.py "$mode" --out "$out" "$@" > "$out/log.txt" 2>&1
  rc=$?
  echo "$(date -Is) rc=$rc $(( $(date +%s) - t0 ))s $out"
}
export -f run_one; export PY
printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
