"""Nelder-Mead simplex search in ask/tell form, plus the shared ask/tell base.

Minimization. Callers loop `x = opt.ask(); y = objective(x); opt.tell(x, y)` for a fixed
number of evaluations; the optimizer never stops proposing points.

Settings (our defaults; Grado et al. 2018 give none):
    reflection=1.0   alpha, reflection coefficient
    expansion=2.0    gamma, expansion coefficient
    contraction=0.5  rho, outside/inside contraction coefficient
    shrink=0.5       sigma, shrink coefficient
    init_step=0.1    initial simplex step, as a fraction of each dimension's range
    stall_tol=1e-6   simplex diameter (range-normalized) below which the search has
                     converged; from then on we keep asking the best vertex

The coefficients are the Nelder & Mead (1965) values in the Lagarias et al. (1998) form:
reflect, then expand, outside contraction, inside contraction, shrink.

Noise: vertices keep the y they got when they were evaluated; nothing is re-evaluated.
A non-finite y (NaN, inf) is treated as +inf, i.e. the worst possible value.

Periodic dimensions: the simplex is kept in unwrapped coordinates, re-centred on the best
vertex by the minimal image at the start of each iteration, so a simplex that straddles the
seam does not get a fake centroid. Only the points we ask are wrapped into [lo, hi).
"""
from __future__ import annotations

import math
from collections.abc import Generator

import numpy as np


def fit_to_bounds(x, bounds, periodic=None) -> np.ndarray:
    """Map x into the box: periodic dims wrap to lo + (x - lo) mod (hi - lo), others clip.

    Wrapped values lie in [lo, hi): a value that rounds to exactly hi is sent back to lo.
    Example: hi + 0.1 in a periodic dim becomes lo + 0.1.
    """
    b = np.asarray(bounds, dtype=float)
    lo, hi = b[:, 0], b[:, 1]
    per = np.zeros(lo.shape, dtype=bool) if periodic is None else np.asarray(periodic, dtype=bool)
    x = np.asarray(x, dtype=float)
    wrapped = lo + np.mod(x - lo, hi - lo)
    wrapped = np.where(wrapped >= hi, lo, wrapped)
    clipped = np.clip(x, lo, hi)
    return np.where(per, wrapped, clipped)


def _minimal_image(v, span):
    """Shift v by whole periods so it lies in [-span/2, span/2]."""
    return v - span * np.round(v / span)


class AskTellOptimizer:
    """Shared ask/tell plumbing for the optimizers in this package.

    Subclasses implement `_run()`, a generator that yields each point to evaluate (already
    inside the bounds, from `self._fit`) and receives that point's y from `send()`. The base
    class enforces strict ask/tell alternation and tracks the best observed point.
    """

    # Subclasses override with their own defaults; unknown settings raise TypeError.
    _settings_defaults: dict = {}

    def __init__(self, bounds, periodic=None, rng=None, **settings):
        b = np.asarray(bounds, dtype=float)
        if b.ndim != 2 or b.shape[1] != 2 or b.shape[0] < 1:
            raise ValueError("bounds must be a (d, 2) array of [lo, hi] rows")
        if not np.all(np.isfinite(b)) or np.any(b[:, 1] <= b[:, 0]):
            raise ValueError("bounds need finite lo < hi in every dimension")
        self.bounds = b.copy()
        self.lo = b[:, 0].copy()
        self.hi = b[:, 1].copy()
        self.span = self.hi - self.lo
        self.d = b.shape[0]

        if periodic is None:
            periodic = [False] * self.d
        self.periodic = np.asarray(periodic, dtype=bool)
        if self.periodic.shape != (self.d,):
            raise ValueError("periodic must have one bool per dimension")

        self.rng = rng if rng is not None else np.random.default_rng()

        unknown = set(settings) - set(self._settings_defaults)
        if unknown:
            raise TypeError(f"unknown settings for {type(self).__name__}: {sorted(unknown)}")
        self.settings = {**self._settings_defaults, **settings}

        # Best observed point so far (None / inf before the first tell).
        self.best_x = None
        self.best_y = math.inf

        self._gen = None         # generator, created on the first ask
        self._next = None        # point the generator wants evaluated next
        self._pending = None     # point handed out by ask(), waiting for tell()

    # -- public ask/tell -------------------------------------------------------------

    def ask(self) -> np.ndarray:
        """Return the next point to evaluate, shape (d,), always inside the bounds."""
        if self._pending is not None:
            raise RuntimeError("ask() called twice; tell() the pending point first")
        if self._gen is None:
            self._gen = self._run()
            self._next = next(self._gen)
        self._pending = np.array(self._next, dtype=float)
        return self._pending.copy()

    def tell(self, x, y) -> None:
        """Report the objective value y for the point returned by the last ask()."""
        if self._pending is None:
            raise RuntimeError("tell() without a pending ask()")
        x = np.asarray(x, dtype=float)
        if x.shape != self._pending.shape or not np.allclose(x, self._pending, rtol=0.0, atol=1e-9):
            raise ValueError("tell() must get the point returned by the last ask()")
        y = float(y)
        if math.isnan(y):
            y = math.inf
        point = self._pending
        self._pending = None
        if y < self.best_y:
            self.best_y = y
            self.best_x = point.copy()
        self._next = self._gen.send(y)

    # -- helpers for subclasses ------------------------------------------------------

    def _fit(self, x) -> np.ndarray:
        return fit_to_bounds(x, self.bounds, self.periodic)

    def _geom(self, x) -> np.ndarray:
        """Geometry of a candidate: clipped in non-periodic dims, unwrapped in periodic ones."""
        x = np.array(x, dtype=float)
        free = ~self.periodic
        x[free] = np.clip(x[free], self.lo[free], self.hi[free])
        return x

    def _evaluate(self, geom):
        """Ask for one point (wrapped or clipped into bounds) and return its y."""
        y = yield self._fit(geom)
        return y

    def _run(self) -> Generator[np.ndarray, float, None]:  # pragma: no cover - abstract
        raise NotImplementedError


class NelderMead(AskTellOptimizer):
    """Nelder-Mead simplex, ask/tell form. See the module docstring for settings and defaults."""

    _settings_defaults = {
        "reflection": 1.0,
        "expansion": 2.0,
        "contraction": 0.5,
        "shrink": 0.5,
        "init_step": 0.1,
        "stall_tol": 1e-6,
    }

    def _run(self):
        s = self.settings
        d = self.d
        alpha, gamma = s["reflection"], s["expansion"]
        rho, sigma = s["contraction"], s["shrink"]

        # Initial simplex: a uniform random x0, then x0 moved by +init_step * range in each
        # coordinate. If that leaves the box in a non-periodic dim, move by -step instead.
        # Periodic dims keep the raw value; _fit wraps it when we ask.
        x0 = self.lo + self.rng.random(d) * self.span
        verts = [x0]
        for i in range(d):
            step = s["init_step"] * self.span[i]
            p = x0.copy()
            p[i] = x0[i] + step
            if not self.periodic[i] and p[i] > self.hi[i]:
                p[i] = x0[i] - step
            verts.append(p)

        # The first d+1 asks evaluate the simplex vertices.
        X = np.array([self._geom(v) for v in verts])
        F = np.empty(d + 1)
        for i in range(d + 1):
            F[i] = yield from self._evaluate(X[i])

        while True:
            # Sort best-first, then re-centre periodic coordinates on the best vertex.
            order = np.argsort(F, kind="stable")
            X = self._recentre(X[order])
            F = F[order]

            # Converged: exploit the best vertex forever (noise is not re-evaluated).
            if self._diameter(X) < s["stall_tol"]:
                while True:
                    yield self._fit(X[0])

            c = X[:-1].mean(axis=0)          # centroid of all but the worst vertex
            fb, f_second, fw = F[0], F[-2], F[-1]

            # Reflect the worst vertex through the centroid.
            xr = self._geom(c + alpha * (c - X[-1]))
            fr = yield from self._evaluate(xr)
            if fb <= fr < f_second:
                X[-1], F[-1] = xr, fr
                continue

            # Better than the best: try expanding further.
            if fr < fb:
                xe = self._geom(c + gamma * (xr - c))
                fe = yield from self._evaluate(xe)
                if fe < fr:
                    X[-1], F[-1] = xe, fe
                else:
                    X[-1], F[-1] = xr, fr
                continue

            # Reflection is no better than the second-worst: contract.
            if fr < fw:
                # Outside contraction: between the centroid and the reflected point.
                xc = self._geom(c + rho * (xr - c))
                fc = yield from self._evaluate(xc)
                if fc <= fr:
                    X[-1], F[-1] = xc, fc
                    continue
            else:
                # Inside contraction: between the centroid and the worst vertex.
                xc = self._geom(c + rho * (X[-1] - c))
                fc = yield from self._evaluate(xc)
                if fc < fw:
                    X[-1], F[-1] = xc, fc
                    continue

            # Neither contraction helped: shrink every vertex toward the best one.
            for i in range(1, d + 1):
                X[i] = self._geom(X[0] + sigma * (X[i] - X[0]))
                F[i] = yield from self._evaluate(X[i])

    def _recentre(self, X):
        """Shift periodic coordinates by whole periods so each vertex is nearest the best one."""
        Y = X.copy()
        per = self.periodic
        if np.any(per):
            diff = X[:, per] - X[0, per]
            Y[:, per] = X[0, per] + _minimal_image(diff, self.span[per])
        return Y

    def _diameter(self, X) -> float:
        """Max pairwise distance between vertices, in range-normalized units (minimal image)."""
        diff = X[:, None, :] - X[None, :, :]
        diff = np.where(self.periodic, _minimal_image(diff, self.span), diff)
        z = diff / self.span
        return float(np.sqrt((z * z).sum(axis=-1)).max())
