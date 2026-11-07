"""SEA-DBS (Ravivarapu et al., arXiv 2507.06326, CC BY 4.0): a skeleton built from
.pawtrace/papers/ravivarapu/spec.yaml only. See README.md for which spec items live where.

This package imports without torch; the learner (`agent`, `networks`, `controller`) needs the
`rl` extra: `from controllers.parkinsons.rl.sea_dbs.controller import SeaDbsController`.
"""
from .action_map import SeaDbsActionMap
from .config import SeaDbsConfig
from .equations import anneal_tau, mean_beta, reward

__all__ = ["SeaDbsActionMap", "SeaDbsConfig", "anneal_tau", "mean_beta", "reward"]
