"""DIRECT (DIviding RECTangles) of Jones, Perttunen & Stuckman (1993), ask/tell form.

Minimization on the unit hypercube, mapped onto the bounds. The search starts at the centre
and never stops: each iteration selects the potentially optimal hyperrectangles and divides
every one of them. DIRECT is deterministic, so `rng` is accepted and unused. Periodic
dimensions are ordinary intervals here (DIRECT stays inside the box, so nothing wraps).

Settings (our default for epsilon, the usual value from the DIRECT literature):
    epsilon=1e-4   sufficient-decrease margin in the potentially-optimal test: a rectangle
                   must promise at least f_min - epsilon*|f_min| (Jones et al. 1993)

Algorithm (one iteration):
    1. Size of a rectangle = half its diagonal (centre to vertex). Within each size group only
       the rectangle with the lowest f is a candidate.
    2. Candidates are the points on the lower convex hull of (size, f). A candidate j is
       potentially optimal when some K > 0 makes f_j - K*size_j the minimum over all
       candidates and f_j - K*size_j <= f_min - epsilon*|f_min|.
    3. For every potentially optimal rectangle, sample the centre +/- side/3 along each of its
       longest sides (the ones with the fewest divisions). Each sample is one ask.
    4. Divide each such rectangle: its longest sides are trisected in order of the better of
       the two samples per side (best first, so the best side gets the largest pieces).

Noise: a rectangle keeps the y it was sampled with; nothing is re-evaluated. Non-finite y is
treated as +inf, and infinite rectangles are never potentially optimal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .nelder_mead import AskTellOptimizer


@dataclass
class _Rect:
    c: np.ndarray   # centre, unit-cube coordinates
    k: np.ndarray   # integer divisions per dim; side length in dim i is 3**-k[i]
    f: float        # objective at the centre


def _size(k) -> float:
    """Half-diagonal of a rectangle with side lengths 3**-k."""
    sides = 3.0 ** -np.asarray(k, dtype=float)
    # Floor avoids a zero size (division by zero below) if k ever gets very large.
    return max(0.5 * math.sqrt(float(np.sum(sides * sides))), 1e-300)


def _lower_hull(points):
    """Lower convex hull of (x, y, tag) points, x strictly increasing. Monotone chain."""
    hull = []
    for p in points:
        while len(hull) >= 2:
            (ox, oy, _), (ax, ay, _) = hull[-2], hull[-1]
            # Keep only counter-clockwise turns (lower hull).
            if (ax - ox) * (p[1] - oy) - (ay - oy) * (p[0] - ox) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


class Direct(AskTellOptimizer):
    """DIRECT, ask/tell form. See the module docstring for the algorithm and settings."""

    _settings_defaults = {"epsilon": 1e-4}

    def _run(self):
        d = self.d
        eps = self.settings["epsilon"]

        # Start at the centre of the box (the first ask).
        centre = np.full(d, 0.5)
        f0 = yield from self._evaluate(self._unit_to_box(centre))
        rects = [_Rect(centre, np.zeros(d, dtype=int), f0)]

        while True:
            chosen = self._potentially_optimal(rects, eps)

            # Sample every new centre for every chosen rectangle (one ask each).
            samples = {}
            for idx in chosen:
                r = rects[idx]
                kmin = int(r.k.min())
                delta = 3.0 ** -(kmin + 1)
                for i in np.flatnonzero(r.k == kmin):
                    for sgn in (-1.0, 1.0):
                        p = r.c.copy()
                        p[i] += sgn * delta
                        samples[(idx, int(i), sgn)] = yield from self._evaluate(self._unit_to_box(p))

            # Divide the chosen rectangles. Longest sides are trisected best-first; each
            # trisection makes the centre piece one division narrower, so later sides
            # carry the accumulated k.
            new = []
            chosen_set = set(chosen)
            for idx in chosen:
                r = rects[idx]
                kmin = int(r.k.min())
                delta = 3.0 ** -(kmin + 1)
                dims = [int(i) for i in np.flatnonzero(r.k == kmin)]
                best_pair = {i: min(samples[(idx, i, -1.0)], samples[(idx, i, 1.0)]) for i in dims}
                dims.sort(key=lambda i: best_pair[i])
                k_now = r.k.copy()
                for i in dims:
                    k_now[i] += 1
                    for sgn in (-1.0, 1.0):
                        c = r.c.copy()
                        c[i] += sgn * delta
                        new.append(_Rect(c, k_now.copy(), samples[(idx, i, sgn)]))
                # The centre piece is what is left after all trisections.
                new.append(_Rect(r.c.copy(), k_now.copy(), r.f))

            rects = [r for j, r in enumerate(rects) if j not in chosen_set] + new

    def _unit_to_box(self, u):
        return self.lo + np.asarray(u, dtype=float) * self.span

    def _potentially_optimal(self, rects, eps) -> list[int]:
        """Indices of the potentially optimal rectangles (never empty)."""
        f_all = np.array([r.f for r in rects])
        finite = np.isfinite(f_all)
        f_min = float(f_all[finite].min()) if np.any(finite) else math.inf

        # Lowest-f rectangle per size group, finite values only.
        best_by_size = {}
        for idx, r in enumerate(rects):
            if not finite[idx]:
                continue
            s = round(_size(r.k), 12)
            if s not in best_by_size or r.f < rects[best_by_size[s]].f:
                best_by_size[s] = idx
        if not best_by_size:
            # Every value is +inf: keep the largest rectangle moving so we never stall.
            return [int(np.argmax([_size(r.k) for r in rects]))]

        # Points (size, f, index) sorted by size; hull over them.
        pts = sorted(
            ((size, rects[idx].f, idx) for size, idx in best_by_size.items()),
            key=lambda p: p[0],
        )
        hull = _lower_hull(pts)

        def slope(a, b):
            return (b[1] - a[1]) / (b[0] - a[0])

        chosen = []
        m = len(hull)
        for j, (size, f, idx) in enumerate(hull):
            # K range over which this hull point minimizes f - K*size.
            k_lo = -math.inf if j == 0 else slope(hull[j - 1], hull[j])
            k_hi = math.inf if j == m - 1 else slope(hull[j], hull[j + 1])
            # Sufficient-decrease condition: f - K*size <= f_min - eps*|f_min|.
            k_eps = (f - f_min + eps * abs(f_min)) / size
            k_lo = max(k_lo, k_eps, 0.0)
            # Need some K > 0 in [k_lo, k_hi].
            if k_hi > 0.0 and k_lo <= k_hi + 1e-12:
                chosen.append(idx)

        if not chosen:
            # Cannot happen for finite data (the largest hull point is always feasible);
            # guard anyway so the loop always proposes points.
            chosen.append(hull[-1][2])
        return chosen
