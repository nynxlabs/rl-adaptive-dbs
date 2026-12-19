#!/usr/bin/env bash
# The GPU speed table through our job queue's test lane (60 min per job, so one job per group of
# configurations), one job at a time, after the given units finish (a quiet GPU). Start it as a light
# user service:
#   systemd-run --user --unit=fleming-speed bash twin/parity/speed_lane.sh <out-dir> [unit-or-glob-to-wait-for ...]
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=${1:?out dir}; shift
mkdir -p "$OUT"
for u in "$@"; do  # unit names or globs
  while [[ -n $(systemctl --user list-units --state=active,activating --no-legend "$u") ]]; do sleep 60; done
done
run() {  # name, then speed.py arguments
  local name=$1; shift
  [[ -f $OUT/$name.json ]] && { echo "skip $name"; return; }
  local cmd="timeout 3300 twin/.venv/bin/python twin/parity/speed.py --out $OUT/$name.json $* > $OUT/$name.log 2>&1"
  if command -v scruff >/dev/null 2>&1; then  # our job queue's test lane, on the GPU
    scruff --test --gpu -n "fleming-speed-$name" bash -c "$cmd"
  else
    bash -c "$cmd"
  fi
  local rc=$?
  echo "$(date -Is) rc=$rc $name"
}
run f64 --dtypes f64 --copies 1 12 64 256
run f32 --dtypes f32 --copies 1 12 64 256
run f64-big --dtypes f64 --copies 512 1024 1536 --reps 2
run f32-big --dtypes f32 --copies 1024 2048 3072 4096 --reps 2
