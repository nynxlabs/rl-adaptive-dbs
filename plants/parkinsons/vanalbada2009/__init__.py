"""van Albada & Robinson 2009 mean-field basal ganglia-thalamocortical model (BGTCS).

Our implementation, written from the papers (van Albada & Robinson 2009, J Theor Biol 257:642;
van Albada, Gray, Drysdale & Robinson 2009, J Theor Biol 257:664; read from the authors' arXiv
postings 1801.01822 and 1801.01821). Values cite the pawtrace spec items they come from.
"""
from .params import POPS, Params, full_parkinsonian, healthy
from .fixed_point import fixed_point, loop_gains
from .model import BGTCS

__all__ = ["POPS", "Params", "healthy", "full_parkinsonian", "fixed_point", "loop_gains", "BGTCS"]
