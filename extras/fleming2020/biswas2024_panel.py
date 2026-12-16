# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""pawtrace panel entry: the controller comparison of Biswas & An 2024 (arXiv 2407.17756), DBS
off, open-loop 2.5 mA, on-off LIF and dual LIF, 30 s each, on the Fleming 2020 circuit.

Panels: the biswas2024 paper's ``onoff-lif`` and ``dual-lif`` panels in our private pawtrace
project, ``run.entry: extras.fleming2020.biswas2024_panel:comparison``.

Thin glue: the scenario, the controllers and the measures are the core's
(``adapters.scenarios.biswas2024``, written from the paper only); this module hands the core
runner a factory for our ``FlemingPlant`` (the self-tuning entry's, with a 30 s run length and
its own model folders). It runs in the core environment and imports the core, never the reverse.
"""
from __future__ import annotations

from pathlib import Path

from extras.fleming2020.plant import STEADY_STATES
from extras.fleming2020.selftuning_panel import PLANT_DEFAULTS, _panel_config, plant_factory_for

PLANT = {**PLANT_DEFAULTS, "max_duration_s": 30.0,
         "work_root": str(STEADY_STATES.parent / "biswas2024" / "model")}


def comparison(config: dict, seed: int, fresh: bool = False) -> dict:
    """Run (or reuse) every controller of the config through the core runner; return its series.
    A stopped run resumes from its newest checkpoint unless ``fresh``."""
    config = dict(config or {})
    plant_settings = {**PLANT, **(config.pop("plant", None) or {})}
    from adapters.scenarios.biswas2024 import run_comparison

    return run_comparison(config, int(seed), plant_factory=plant_factory_for(seed, plant_settings), fresh=fresh)


def main(argv: list[str] | None = None) -> int:
    """Run (or reuse) ONE controller of a panel config, so the runs can go side by side in separate
    processes; `pawtrace run` then finds them saved and only scores."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--panel", required=True, type=Path, help="the onoff-lif or dual-lif panel yaml")
    ap.add_argument("--config", default="paper_only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", required=True, metavar="LABEL", help="e.g. off, open_loop, onoff_lif")
    ap.add_argument("--fresh", action="store_true",
                    help="start over: delete the run's checkpoints and progress file (default: resume from the newest checkpoint)")
    args = ap.parse_args(argv)
    config = _panel_config(args.panel, args.config)
    plant_settings = {**PLANT, **(config.pop("plant", None) or {})}
    from adapters.scenarios.biswas2024 import checkpoint_store, labels_of, run_one

    if args.only not in labels_of(config):
        raise SystemExit(f"{args.only} is not a controller of config {args.config!r}: {labels_of(config)}")
    factory = plant_factory_for(args.seed, plant_settings)
    run_one(args.only, config, args.seed, factory, checkpoints=checkpoint_store(config, factory, fresh=args.fresh),
            fresh=args.fresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
