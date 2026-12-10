"""Delayed STN-GPe firing-rate plant (Nevado-Holgado, Terry & Bogacz 2010), as Join et al. 2026 prints it. See README.md."""
from .model import STNGPeRate, fixed_point, sigmoid
from .params import Params

__all__ = ["Params", "STNGPeRate", "fixed_point", "sigmoid"]
