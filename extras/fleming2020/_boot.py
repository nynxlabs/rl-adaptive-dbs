# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Run one of the authors' scripts as ``__main__`` from the current work folder, with numpy's
global RNG seeded first.

The authors' scripts never seed numpy's global RNG, which PyNN 0.9.4's NoisyCurrentSource
(the cortical and interneuron membrane noise) draws from, so unseeded runs differ every time.
Seeding it here, before the script builds the network, makes a run reproducible per seed and
gives the paper's "initial random seeds varied" a knob, without changing the script.

    python _boot.py <seed> <script.py>
"""
import os
import runpy
import sys

seed, script = int(sys.argv[1]), sys.argv[2]
sys.path.insert(0, os.getcwd())  # the work folder: the authors' modules and data files

import numpy  # noqa: E402

numpy.random.seed(seed)
sys.argv = [script, "neuron"]  # the scripts' documented command line: python <script> neuron
runpy.run_path(script, run_name="__main__")
