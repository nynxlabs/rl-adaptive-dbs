#!/usr/bin/env bash
# The checkpoints' GPU proof (PARITY.md § Checkpoints), one GPU job, from extras/fleming2020:
#   scruff --bg --gpu --research --priority low --time-limit 3h -n fleming-ckpt-gpu \
#     bash twin/parity/ckpt_gpu.sh <paper-only selftuning checkout> <out dir>
# 1. the checkpoint tests on the GPU (the closed-loop one runs only there);
# 2. the kill-and-resume check in f64+cableds, the stop sent as SIGTERM (what `scruff stop` sends);
# 3. size and time per save at a real batch: the gap tests' 248 copies (seeds 0-3), 1 s, a save every
#    20 calls (the journal keeps each save's bytes and seconds after the chunk deletes its checkpoints).
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
ROOT=${1:?selftuning checkout (paper-only)}
OUT=${2:?out dir}
mkdir -p "$OUT"
echo "$(date -Is) checkpoint GPU proof, twin $(git rev-parse --short HEAD), root $(git -C "$ROOT" rev-parse --short HEAD)"
rc_all=0
(cd twin && timeout 1800 .venv/bin/python -m pytest -q tests -k checkpoint) > "$OUT/tests.log" 2>&1
rc=$?; echo "$(date -Is) tests rc=$rc"; (( rc )) && rc_all=$rc
timeout 3600 twin/.venv/bin/python -I twin/parity/resume_check.py --root "$ROOT" --out "$OUT/resume" \
  --dtype f64+cableds --stop-signal TERM --timeout-s 3300 > "$OUT/resume.txt" 2>&1
rc=$?; echo "$(date -Is) resume check rc=$rc"; (( rc )) && rc_all=$rc
t0=$(date +%s)
timeout 3600 twin/.venv/bin/python -I twin/studies/selftuning.py run --root "$ROOT" --out "$OUT/scale" \
  --seed-start 0 --seeds 4 --dtype f64+cableds --variants twin/studies/gaptests_variants.json --duration-s 1 \
  --checkpoint-every-s 0 --checkpoint-every-steps 20 --reading checkpoint-scale > "$OUT/scale.log" 2>&1
rc=$?; echo "$(date -Is) scale run rc=$rc $(( $(date +%s) - t0 ))s"; (( rc )) && rc_all=$rc
grep '"event": "save"' "$OUT/scale/checkpoints/journal.jsonl" > "$OUT/scale.saves.jsonl" 2>/dev/null
echo "$(date -Is) saves at 248 copies:"; cat "$OUT/scale.saves.jsonl"
exit $rc_all
