# SPDX-License-Identifier: GPL-3.0-only
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # extras/fleming2020
ROOT = HERE.parents[1]                      # repo root
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
