# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""pawtrace panel entry: Table 2 of Fleming, Orłowski, Lowery & Chaillet (2020, Front Neurosci
14:639), the self-tuning controller's three 130 s scenarios, on the Fleming 2020 circuit.

Panel: the fleming2020selftuning paper's ``table2`` panel in our private pawtrace project,
``run.entry: extras.fleming2020.selftuning_panel:table2``.

Thin glue: the scenarios, the controllers, the impedance model and the metrics are the core's
(written from the paper only); this module only hands the core runner a factory for our
``FlemingPlant``. It runs in the core environment and imports the core, never the reverse.
"""
from __future__ import annotations

from pathlib import Path

from extras.fleming2020.plant import STEADY_STATES, FlemingPlant

# Ours, for the plant (a panel's run.configs may override them under ``plant``)
PLANT_DEFAULTS = {
    "steady_state_root": None,   # None: runs/fleming2020/steady-states/ss<seed> (one per seed, reused by key)
    "bounded": True,             # flat memory; a 130 s run unbounded would need over 20 GB
    "max_duration_s": 130.0,     # the paper's scenario length; sets the script's runtime
    "work_root": None,           # None: runs/fleming2020/selftuning/model/<scenario>-s<seed>-<n>
    "timeout_s_per_sim_ms": 3.0,
}


def plant_factory_for(seed: int, settings: dict | None = None):
    """``plant_factory(drive_schedule) -> FlemingPlant`` for the core runner (one model process each)."""
    cfg = {**PLANT_DEFAULTS, **(settings or {})}
    unknown = set(settings or {}) - set(PLANT_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown plant settings: {sorted(unknown)}")
    root = Path(cfg["work_root"]) if cfg["work_root"] else STEADY_STATES.parent / "selftuning" / "model"
    made = {"n": 0}

    def factory(drive_schedule):
        made["n"] += 1
        tag = "-".join(f"{t:g}{lv[0]}" for t, lv in drive_schedule)
        return FlemingPlant(seed, tuple(drive_schedule), max_duration_s=float(cfg["max_duration_s"]),
                            ss_root=cfg["steady_state_root"], bounded=bool(cfg["bounded"]),
                            out=root / f"s{int(seed)}-{tag}-{made['n']}",
                            timeout_s_per_sim_ms=float(cfg["timeout_s_per_sim_ms"]))

    return factory


def table2(config: dict, seed: int) -> dict:
    """Run (or reuse) every scenario x controller of the config through the core runner; return
    the table2 series it builds (MSE % of DBS off, power in uW, per scenario)."""
    config = dict(config or {})
    plant_settings = config.pop("plant", None)
    # TODO(integration): the core scenario runner's final module and entry names. It must accept
    # (config, seed, plant_factory=...) and call plant_factory(drive_schedule) per run, where
    # drive_schedule is a tuple of (t_start_s, "high"|"low") from DBS onset.
    from adapters.scenarios.fleming2020_selftuning import run_table2  # TODO(integration)

    return run_table2(config, int(seed), plant_factory=plant_factory_for(seed, plant_settings))
