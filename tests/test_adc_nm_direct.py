"""Nelder-Mead and DIRECT in ask/tell form: bounds, alternation, convergence, noise."""
from __future__ import annotations

import math

import numpy as np
import pytest

from controllers.parkinsons.adc.optimizers import Direct, NelderMead
from controllers.parkinsons.adc.optimizers.nelder_mead import fit_to_bounds

OPTIMIZERS = [NelderMead, Direct]


def _run(opt, objective, n):
    """Ask/tell n times; check every ask is in bounds and returns the point told."""
    asked = []
    for _ in range(n):
        x = opt.ask()
        assert x.shape == (opt.d,)
        assert np.all(x >= opt.lo) and np.all(x <= opt.hi), x
        opt.tell(x, objective(x))
        asked.append(x)
    return asked


def _random_quadratic(rng, bounds):
    lo, hi = bounds[:, 0], bounds[:, 1]
    centre = lo + rng.random(len(lo)) * (hi - lo)
    weights = 0.5 + rng.random(len(lo))
    return lambda x: float(np.sum(weights * (x - centre) ** 2))


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_points_stay_in_bounds_and_best_tracks_min(cls):
    rng = np.random.default_rng(1)
    bounds = np.array([[-np.pi, np.pi], [-1.0, 1.0], [0.0, 2.0]])
    periodic = [True, False, True]
    objective = _random_quadratic(rng, bounds)
    opt = cls(bounds, periodic=periodic, rng=np.random.default_rng(2))
    assert opt.best_x is None and opt.best_y == math.inf

    ys = []
    for _ in range(200):
        x = opt.ask()
        assert np.all(x >= opt.lo) and np.all(x <= opt.hi), x
        y = objective(x)
        ys.append(y)
        opt.tell(x, y)
    assert opt.best_y == pytest.approx(min(ys))
    assert objective(opt.best_x) == pytest.approx(opt.best_y)


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_ask_tell_must_alternate(cls):
    opt = cls([[0.0, 1.0], [0.0, 1.0]], rng=np.random.default_rng(0))
    with pytest.raises(RuntimeError):
        opt.tell(np.zeros(2), 0.0)  # tell before any ask
    x = opt.ask()
    with pytest.raises(RuntimeError):
        opt.ask()  # second ask without tell
    with pytest.raises(ValueError):
        opt.tell(x + 0.1, 0.0)  # tell must name the point that was asked
    opt.tell(x, 0.0)
    assert opt.best_y == 0.0


def test_fit_to_bounds_wraps_periodic_and_clips_the_rest():
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    out = fit_to_bounds(np.array([1.1, 1.1]), bounds, periodic=[True, False])
    assert out[0] == pytest.approx(-0.9)  # hi + 0.1 wraps to lo + 0.1
    assert out[1] == pytest.approx(1.0)   # non-periodic is clipped
    assert fit_to_bounds(np.array([-2.5]), [[-1.0, 1.0]], periodic=[True])[0] == pytest.approx(-0.5)
    assert fit_to_bounds(np.array([1.0]), [[-1.0, 1.0]], periodic=[True])[0] == pytest.approx(-1.0)


def test_nelder_mead_finds_quadratic_minimum():
    def f(x):
        return (x[0] - 0.3) ** 2 + (x[1] + 0.2) ** 2

    opt = NelderMead([[-1.0, 1.0], [-1.0, 1.0]], rng=np.random.default_rng(3))
    _run(opt, f, 200)
    assert np.all(np.abs(opt.best_x - np.array([0.3, -0.2])) < 1e-3), opt.best_x


def test_nelder_mead_on_periodic_dimension():
    # cos has its minimum -1 at +/-pi, the same point on the periodic interval [-pi, pi).
    opt = NelderMead([[-np.pi, np.pi]], periodic=[True], rng=np.random.default_rng(6))
    _run(opt, lambda x: float(np.cos(x[0])), 150)
    assert opt.best_y < -0.9999


def test_direct_first_ask_is_centre():
    opt = Direct([[-2.0, 4.0], [0.0, 1.0]], rng=np.random.default_rng(0))
    x = opt.ask()
    np.testing.assert_allclose(x, [1.0, 0.5])


def test_direct_finds_3d_quadratic_minimum():
    target = np.array([0.2, -0.5, 0.7])

    def f(x):
        return float(np.sum((x - target) ** 2))

    opt = Direct([[-1.0, 1.0]] * 3)
    _run(opt, f, 150)
    assert np.all(np.abs(opt.best_x - target) < 0.05), opt.best_x


def test_direct_finds_1d_global_minimum():
    def f(x):
        return float(np.sin(3 * x[0]) + 0.1 * x[0] ** 2)

    grid = np.linspace(-3.0, 3.0, 600001)
    global_min = float(np.min(np.sin(3 * grid) + 0.1 * grid ** 2))

    opt = Direct([[-3.0, 3.0]])
    _run(opt, f, 60)
    assert opt.best_y - global_min < 0.01


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_noisy_objective_keeps_proposing(cls):
    noise = np.random.default_rng(4)
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])

    def f(x):
        return float((x[0] - 0.3) ** 2 + (x[1] + 0.2) ** 2 + noise.normal(0.0, 0.01))

    opt = cls(bounds, rng=np.random.default_rng(5))
    asked = _run(opt, f, 300)
    assert len(asked) == 300
    assert opt.best_x is not None and math.isfinite(opt.best_y)
