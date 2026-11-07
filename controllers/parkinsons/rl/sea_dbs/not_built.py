"""Pieces of the SEA-DBS paper we can't build from the spec yet. Each raises NotImplementedError
naming the spec items that block it, so nothing gets made up."""
from __future__ import annotations

from .config import not_built


def gpi_beta_power(*_args, **_kwargs):
    """P_beta from GPi spiking (obs.beta_power.eq1, obs.beta_band 13-35 Hz, obs.gpi_source).

    Eq. (1) is stated, but not the PSD estimator, the signal it runs on, or its window. Until
    then the controller reads a ready P_beta signal from the plant (`SeaDbsConfig.beta_signal`).
    """
    raise not_built("obs.psd_method, obs.psd_window", "the PSD estimator, its input signal and "
                    "window are not stated")


def q_target_eq3(*_args, **_kwargs):
    """The plain DDPG target (Eq. 3), used only without the predictive model."""
    raise not_built("algo.q_target.eq3", "contradicted: Q_actor vs the critic target")


def ablation_variant(name: str):
    """Baseline, Baseline+PM, Baseline+GS (ablation.variants). SEA-DBS itself is PM+GS."""
    raise not_built("baseline.ddpg, ablation.gs_name, ablation.training_budget, algo.q_target.eq3",
                    f"the {name!r} variant needs the DDPG baseline's exploration and binary "
                    "action, which are not stated")


def quantize_fp16(*_args, **_kwargs):
    """FP16 post-training quantization (Fig. 6)."""
    raise not_built("eval.ptq_fp16", "which networks and tensors are cast, and how, is not stated")


def evaluate(*_args, **_kwargs):
    """The Table II / Fig. 4-7 evaluation protocols."""
    raise not_built("eval.table2_protocol, eval.table2_averaging, eval.inference_steps, "
                    "eval.fig4_aggregation, train.seeds", "the evaluation protocols are not stated")
