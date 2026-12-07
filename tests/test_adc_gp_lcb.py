"""Tests for the GP-LCB optimizer (controllers/parkinsons/adc/optimizers/gp_lcb.py).

Fixed seeds throughout; the whole file runs in well under a minute.
"""
import math
import time

import numpy as np

from controllers.parkinsons.adc.optimizers.gp_lcb import GPLCB, _standardize, matern52_ard


def _phase_to_unit(p):
    """Phase in [-pi, pi] to the unit cube the optimizer uses."""
    return (np.asarray(p, dtype=float) + math.pi) / (2.0 * math.pi)


def test_kernel_symmetric_psd_on_random_points():
    rng = np.random.default_rng(0)
    U = rng.random((30, 2))
    for periodic in ([False, False], [True, False]):
        K = matern52_ard(U, U, lengthscales=[0.3, 0.5], signal_var=1.3, periodic=periodic)
        assert np.allclose(K, K.T, atol=1e-12)
        assert np.allclose(np.diag(K), 1.3)
        # PSD up to round-off; the kernel is strictly PD with the small jitter the fit adds
        assert np.linalg.eigvalsh(K).min() > -1e-9


def test_periodic_dimension_is_periodic_in_phase():
    # phase -pi + 0.01 and pi - 0.01 are 0.02 apart on the circle, so k must equal k at a
    # phase distance of 0.02 (0 and 0.02), exactly, not just approximately.
    ls, s2 = [0.3], 1.0
    ua, ub = _phase_to_unit([-math.pi + 0.01, math.pi - 0.01])
    uc, ue = _phase_to_unit([0.0, 0.02])
    k_wrap = matern52_ard([[ua]], [[ub]], ls, s2, periodic=[True])[0, 0]
    k_near = matern52_ard([[uc]], [[ue]], ls, s2, periodic=[True])[0, 0]
    assert abs(k_wrap - k_near) < 1e-10
    # without periodicity the same two points are far apart, so the kernel is much smaller
    k_flat = matern52_ard([[ua]], [[ub]], ls, s2, periodic=[False])[0, 0]
    assert k_flat < 0.05 < k_wrap


def test_predict_interpolates_near_noiseless_data_and_is_uncertain_away_from_it():
    opt = GPLCB([[-3.0, 3.0]], rng=0)
    f = lambda x: np.sin(2.0 * x) + 0.3 * x  # noqa: E731
    X = np.linspace(-2.0, 2.0, 15)
    for x in X:
        opt.tell([x], float(f(x)))
    mu, sd_train = opt.predict(X[:, None])
    assert np.max(np.abs(mu - f(X))) < 0.05
    _, sd_far = opt.predict(np.array([[2.9], [-2.9]]))
    assert sd_train.max() < sd_far.min()


def test_quadratic_with_noise_finds_minimum():
    rng = np.random.default_rng(1)
    opt = GPLCB([[-1.0, 1.0], [-1.0, 1.0]], rng=1)
    f = lambda x: (x[0] - 0.3) ** 2 + (x[1] + 0.2) ** 2  # noqa: E731
    for _ in range(40):
        x = opt.ask()
        # N(0, 0.01) read as sd 0.01. With sd 0.1, best_x (the argmin of noisy observations)
        # lands within 0.1 of the minimum on only 3 of 8 seeds, so the test would measure noise.
        opt.tell(x, f(x) + rng.normal(0.0, 0.01))
    assert np.linalg.norm(opt.best_x - np.array([0.3, -0.2])) < 0.1


def test_periodic_1d_minimum_found():
    # cos(p - 2) is minimal at p = 2 - pi (mod 2 pi), which lies inside [-pi, pi)
    opt = GPLCB([[-math.pi, math.pi]], periodic=[True], rng=2)
    p_min = 2.0 - math.pi
    for _ in range(25):
        p = opt.ask()
        opt.tell(p, math.cos(p[0] - 2.0))
    err = (opt.best_x[0] - p_min + math.pi) % (2.0 * math.pi) - math.pi
    assert abs(err) < 0.2


def test_asks_stay_in_bounds_and_first_three_are_random():
    opt = GPLCB([[-1.0, 1.0], [-math.pi, math.pi]], periodic=[False, True], rng=3)
    asks = []
    for i in range(30):
        x = opt.ask()
        asks.append(x)
        assert x.shape == (2,)
        assert -1.0 <= x[0] <= 1.0
        assert -math.pi <= x[1] <= math.pi
        opt.tell(x, float(np.sum(x**2)) + 0.01 * np.sin(7 * i))
    first = np.array(asks[:3])
    assert len({tuple(np.round(p, 9)) for p in first}) == 3  # three distinct random points


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(4)
    opt = GPLCB([[0.0, 1.0], [0.0, 1.0], [-math.pi, math.pi]], periodic=[False, False, True],
                rng=4)
    for _ in range(15):
        x = np.array([rng.random(), rng.random(), rng.uniform(-math.pi, math.pi)])
        opt.tell(x, float(np.sin(3 * x[0]) + x[1] ** 2 + np.cos(x[2] - 1.0)))
    z, _, _ = _standardize(opt._y)
    D2 = opt._pair_sq()
    theta = opt._prior_mean + 0.3 * rng.standard_normal(opt.d + 2)
    _, g = opt._neg_log_post(theta, D2, z)
    eps = 1e-5
    for k in range(opt.d + 2):
        e = np.zeros(opt.d + 2)
        e[k] = eps
        num = (opt._neg_log_post(theta + e, D2, z)[0] - opt._neg_log_post(theta - e, D2, z)[0]) / (2 * eps)
        assert abs(g[k] - num) < 1e-4 * max(1.0, abs(num))

    post = opt._ensure_posterior(refit=True)
    kappa = opt._kappa(opt._y.size)
    u = rng.random(opt.d)
    _, gl = opt._lcb_point(u, post, kappa)
    eps = 1e-4
    for k in range(opt.d):
        e = np.zeros(opt.d)
        e[k] = eps
        num = (opt._lcb_point(u + e, post, kappa)[0] - opt._lcb_point(u - e, post, kappa)[0]) / (2 * eps)
        assert abs(gl[k] - num) < 1e-3 * max(1.0, abs(num))


def test_one_ask_at_100_observations_in_3d_is_fast():
    rng = np.random.default_rng(5)
    opt = GPLCB([[0.0, 1.0]] * 3, rng=5)
    f = lambda x: float(np.sum((x - 0.4) ** 2))  # noqa: E731
    # three random asks (told) so that the next ask is a GP ask, then 97 more observations
    for _ in range(3):
        x = opt.ask()
        opt.tell(x, f(x))
    for _ in range(97):
        x = rng.random(3)
        opt.tell(x, f(x) + 0.01 * rng.standard_normal())
    t0 = time.perf_counter()
    x = opt.ask()
    elapsed = time.perf_counter() - t0
    assert x.shape == (3,) and np.all((x >= 0.0) & (x <= 1.0))
    assert elapsed < 0.5, f"one ask took {elapsed:.3f} s"
