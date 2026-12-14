# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Per-piece precision: float32 with some pieces of the step in float64 (or the reverse).

A spec is a base precision and the pieces that differ from it, joined by ``+``::

    f64                         every piece float64 (the reference twin)
    f32                         every piece float32
    f32+lfp64+syn64             float32, with the LFP sum and the synapses in float64
    mixed:f32+cells64           the same syntax with a ``mixed:`` prefix (``stats.py twin --dtype``)

The pieces (each holds its state and does its arithmetic in its own precision; a value that crosses
from one piece to another is cast once, where it's read):

- ``cable``  the cortical cells: the 137-node cable, soma included (``cable.step`` or the GPU kernel,
  which runs in whichever precision this sets);
- ``int`` ``stn`` ``gpe`` ``gpi`` ``thal``  the point cells, one population each (membrane and gates);
  ``cells`` names all five, ``gp`` the two pallidal ones;
- ``syn``    the synapses' state machine and release (R, R0, gmax; the NetCon weights);
- ``lfp``    the LFP: each STN cell's synaptic current, its electrode weight and the fixed-order sum,
  and the samples the controller reads;
- ``input``  what drives the cells from outside: the membrane and SynNoise draws, the cortical bias,
  the DBS waveform (collateral and GPe currents).

Event times (spike times, NEURON's accumulated ``t``, pulse ends) are float64 in every spec, as before.
Two more pieces of the closed loop run on the host and are float64 in every spec, so they have no
knob: the beta readout (``batch.beta_arv``: SciPy's ``filtfilt`` with float64 coefficients computes in
float64 whatever the samples' type) and the PI controller (the authors' ``Controllers.py``, Python
floats). A spec naming them is refused with that explanation.

A uniform spec builds exactly the step it built before this module existed (the casts it adds are to
the dtype a value already has, which JAX drops), so ``f64`` and ``f32`` are bit-identical to the plain
float64 and float32 twins.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PIECES = ("cable", "int", "stn", "gpe", "gpi", "thal", "syn", "lfp", "input")
GROUPS = {"cells": ("int", "stn", "gpe", "gpi", "thal"), "gp": ("gpe", "gpi")}
HOST = {
    "beta": "the beta readout runs on the host in float64 in every spec (SciPy filtfilt, float64 coefficients)",
    "pi": "the PI controller runs on the host in float64 in every spec (Controllers.py, Python floats)",
}
BITS = {"32": np.dtype(np.float32), "64": np.dtype(np.float64)}
NAMES = {v: "f" + k for k, v in BITS.items()}


@dataclass(frozen=True)
class Precision:
    """The dtype of each piece (``prec["stn"]``) and the base the spec started from."""
    base: np.dtype
    dtypes: tuple  # one np.dtype per PIECES entry

    def __getitem__(self, piece):
        return self.dtypes[PIECES.index(piece)]

    @property
    def uniform(self):
        """The one dtype of a spec without exceptions, else None."""
        return self.base if all(d == self.base for d in self.dtypes) else None

    @property
    def name(self):
        """Canonical spec: the base, then each differing piece in PIECES order (``cells`` when all five
        point cells differ the same way)."""
        out = [NAMES[self.base]]
        diff = {p: d for p, d in zip(PIECES, self.dtypes) if d != self.base}
        cells = GROUPS["cells"]
        if all(p in diff for p in cells) and len({diff[p] for p in cells}) == 1:
            d = diff[cells[0]]
            for p in cells:
                del diff[p]
            diff = dict([("cells", d)] + list(diff.items()))
        out += ["%s%s" % (p, NAMES[d][1:]) for p, d in diff.items()]
        return "+".join(out)

    def __str__(self):
        return self.name


def uniform(dtype) -> Precision:
    d = np.dtype(dtype)
    if d not in NAMES:
        raise ValueError("precision: %s is neither float32 nor float64" % d)
    return Precision(d, (d,) * len(PIECES))


def parse(spec: str) -> Precision:
    """``f32``, ``f64``, ``f32+lfp64+syn64``, ``mixed:f32+cells64`` -> Precision."""
    s = spec.strip()
    if s.startswith("mixed:"):
        s = s[len("mixed:"):]
    toks = [t for t in s.split("+")]
    if not toks or toks[0] not in ("f32", "f64"):
        raise ValueError("precision spec %r: start with f32 or f64 (e.g. f32+lfp64)" % spec)
    base = BITS[toks[0][1:]]
    d = dict.fromkeys(PIECES, base)
    seen = set()
    for t in toks[1:]:
        piece, bits = t[:-2], t[-2:]
        if piece in HOST:
            raise ValueError("precision spec %r: %s has no knob: %s" % (spec, t, HOST[piece]))
        if bits not in BITS or (piece not in PIECES and piece not in GROUPS):
            raise ValueError("precision spec %r: unknown piece %r (pieces: %s; groups: %s; then 32 or 64)" % (
                spec, t, " ".join(PIECES), " ".join(GROUPS)))
        for p in GROUPS.get(piece, (piece,)):
            if p in seen:
                raise ValueError("precision spec %r: %s set twice" % (spec, p))
            seen.add(p)
            d[p] = BITS[bits]
    return Precision(base, tuple(d[p] for p in PIECES))


def as_precision(x) -> Precision:
    """A Precision, a spec string, or a plain dtype (every piece in it)."""
    if isinstance(x, Precision):
        return x
    if isinstance(x, str) and not x.startswith("float"):
        return parse(x)
    return uniform(x)
