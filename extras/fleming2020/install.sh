#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
#
# Install the opt-in Fleming 2020 module: fetch the authors' code (pinned), build its Python 3.8
# environment, then follow the authors' own setup steps (README "Model Setup" 1-2):
#   1. copy their Updated_PyNN_Files over the installed PyNN 0.9.4
#   2. compile the NEURON mechanisms with nrnivmodl (PyNN's own, then the model's)
# Re-running is safe. On nynxbox run it through `heavy` (the compile and solver installs load the CPU):
#   heavy timeout 1800 bash extras/fleming2020/install.sh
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

# Step 2: compile mechanisms
(cd "$PYNN/neuron/nmodl" && "$VENV/bin/nrnivmodl" >/dev/null)
(cd "$HERE/.upstream" && "$VENV/bin/nrnivmodl" >/dev/null)

"$VENV/bin/python" -I "$HERE/runner.py" --check
