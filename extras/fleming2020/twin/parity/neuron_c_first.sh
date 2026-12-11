#!/usr/bin/env bash
# Step (c), first NEURON job: seeds 0-7, then the one interim look PARITY.md pre-registers, then (only
# without a clear failure) seeds 8-15 queued as a second job of their own. Start detached (from
# extras/fleming2020):
#   scruff --bg --mem-bound=3 --priority low --time-limit 40h -n fleming-c-neuron-a \
#     bash twin/parity/neuron_c_first.sh <out-root>
# Writes <out-root>/c-interim.json (the test on seeds 0-7) and <out-root>/c-interim.status:
# "queued" (seeds 8-15 queued), "stop" (a clear failure) or "incomplete" (a run failed; rerun this).
set -u
export PATH="$HOME/.local/bin:$HOME/scruff/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
OUT=$(realpath "${1:?out root}")
TWIN=${FLEMING_C_TWIN:-twin/runs/twin-c/f64}
bash twin/parity/neuron_c_queue.sh "$OUT" 0 7
n=$(ls "$OUT"/c/{ol,cl}-s[0-7]/dbs.npz 2>/dev/null | wc -l)
if (( n < 16 )); then
  echo "incomplete: $n of 16 runs finished" | tee "$OUT/c-interim.status"; exit 1
fi
twin/.venv/bin/python -I twin/parity/stats.py compare --twin "$TWIN" --neuron "$OUT/c" \
  --interim-below 8 --json "$OUT/c-interim.json" | tee "$OUT/c-interim.txt"
look=$(twin/.venv/bin/python -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["overall"])' "$OUT/c-interim.json")
if [[ $look == continue ]]; then
  scruff --bg --mem-bound=3 --priority low --time-limit 40h -n fleming-c-neuron-b \
    bash twin/parity/neuron_c_queue.sh "$OUT" 8 15
  echo queued > "$OUT/c-interim.status"
else
  echo "$look" > "$OUT/c-interim.status"
fi
