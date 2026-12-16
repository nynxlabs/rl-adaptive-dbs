#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Install the opt-in Fleming 2020 module: fetch the authors' code (pinned), build its Python 3.8
# environment, then follow the authors' own setup steps (README "Model Setup" 1-2):
#   1. copy their Updated_PyNN_Files over the installed PyNN 0.9.4
#   2. compile the NEURON mechanisms with nrnivmodl (PyNN's own, then the model's)
# Re-running is safe. The compile and solver installs load the CPU for a while:
#   bash extras/fleming2020/install.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

python3 -I fetch.py
uv sync --project "$HERE" --frozen

VENV="$HERE/.venv"
PYNN="$("$VENV/bin/python" -I -c 'import os, pyNN; print(os.path.dirname(pyNN.__file__))')"

# Step 1: the authors' PyNN overlay (adds run_to_steady_state / run_from_steady_state and
# multi-compartment current injection; based on PyNN 0.9.3/0.9.4)
for f in common/control.py neuron/__init__.py neuron/simulator.py neuron/standardmodels/electrodes.py; do
    install -m 644 ".upstream/Updated_PyNN_Files/$f" "$PYNN/$f"
done
find "$PYNN" -name '__pycache__' -prune -exec rm -rf {} +

# Ours: accessors on PyNN's VecStim (the spike sources), so a checkpoint can save and put back
# where each one is in its spike train (stepper.py § Checkpoints). Functions only: the
# mechanism's state and behaviour are unchanged. uv hardlinks installed files to its cache and
# to other environments, so we write a new file and rename it into place, never edit in place.
VECSTIM="$PYNN/neuron/nmodl/vecstim.mod"
if ! grep -q 'fleming2020 checkpoint accessors' "$VECSTIM"; then
    cp "$VECSTIM" "$VECSTIM.new"
    cat >> "$VECSTIM.new" <<'NMODL'

: fleming2020 checkpoint accessors (rl-adaptive-dbs extras/fleming2020/install.sh)
FUNCTION get_index() {
    get_index = index
}
FUNCTION get_etime() (ms) {
    get_etime = etime
}
PROCEDURE set_state(i, e (ms)) {
    index = i
    etime = e
}
NMODL
    mv -f "$VECSTIM.new" "$VECSTIM"
fi

# Step 2: compile mechanisms
(cd "$PYNN/neuron/nmodl" && "$VENV/bin/nrnivmodl" >/dev/null)
(cd "$HERE/.upstream" && "$VENV/bin/nrnivmodl" >/dev/null)

"$VENV/bin/python" -I "$HERE/runner.py" --check
