"""Gaussian-process lower-confidence-bound (GP-LCB) optimizer in ask/tell form.

Outer loop of the Bayesian adaptive dual controller (Grado, Johnson & Netoff 2018). Each
statement is labelled [paper] (stated in the paper) or [ours] (our choice).

Problem: minimize f over a box. ``ask()`` proposes the next point; ``tell(x, y)`` reports
its value. Asks and tells alternate, and ``ask()`` never stops proposing.

Model
- [paper] Gaussian-process surrogate of f. The prior mean is the mean of the training y.
- [ours] Inputs go to the unit cube per dimension, u = (x - lo) / (hi - lo). y is centred and
  divided by its std when std > 0, so the GP prior mean is 0 in those units. Outputs of
  ``predict`` are back in the original y units.
- [paper] Matern kernel (the paper does not state the order). [ours] Matern 5/2 with ARD
  length scales l_k (one per dimension), signal variance s2, and white noise sn2 on the
  training diagonal:  k(r) = s2 (1 + sqrt5 r + 5 r^2 / 3) exp(-sqrt5 r),
  r = sqrt(sum_k (d_k / l_k)^2).
- [paper] Periodic dimensions: the distance is modified to be periodic in phase. [ours] For a
  periodic dimension with unit-cube coordinate, d_k = sin(pi (u_k - u'_k)) / pi (the chord over
  one period, so the kernel is exactly periodic in the phase). Non-periodic dimensions use
  d_k = u_k - u'_k. A periodic dimension's bounds must span one full period (phase: [-pi, pi]).
- [paper] Hyperparameters (log l_k, log s2, log sn2) by MAP: maximize the log marginal
  likelihood plus the log prior. [ours] Priors: log l_k ~ N(log 0.3, 1.0^2),
  log s2 ~ N(0, 1.0^2), log sn2 ~ N(log 0.05, 1.5^2). Boxes on the log parameters:
  l in [0.01, 10], s2 in [0.01, 100], sn2 in [1e-6, 1]. [ours] Fitted with scipy L-BFGS-B
  using the analytic gradient, from ``n_restarts`` starts: the previous MAP (the prior mean on
  the first fit) and random draws from the prior, clipped to the box. The best finite optimum
  wins. [ours] Cholesky adds jitter 1e-8, retried up to 1e-4 (x10 per retry).
- [paper] Posterior mean mu = m + k^T K^-1 (f - m) and variance k(x, x) - k^T K^-1 k
  (Eq. 7-9). [ours] The variance is the latent-f variance (no sn2), used by the acquisition and
  by ``predict``.

Acquisition
- [paper] Minimize LCB(x) = mu(x) - kappa_n sd(x) (Eq. 10), with kappa_n = sqrt(nu tau_n),
  tau_n = 2 log(n^(d/2 + 2) pi^2 / (3 delta)), nu = 0.25, and n the number of observations.
- [ours] delta = 0.1, n = max(n, 1), d = dimension.
- [ours] The first ``n_init`` = 3 asks are uniform random points in the box (the paper's 1D
  example also starts from 3 points). Any ask made with no observations is random too.
- [ours] Minimization: LCB on ``n_candidates`` uniform random points plus the current best_x.
  The 5 lowest are refined with L-BFGS-B in the unit cube using the analytic gradient, and
  the lowest refined point is returned. Periodic coordinates are wrapped into [lo, hi).

Speed
- [ours] Hyperparameters are refit on every GP ask while n < 20 and on every 5th GP ask after
  that (see ``_refit_due``). Between refits the kept hyperparameters are used with the
  posterior rebuilt on the current data. Refitting on every ask costs about 0.1 s at n = 100.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, lapack
from scipy.optimize import minimize

_SQRT5 = math.sqrt(5.0)
_JITTERS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)  # [ours] Cholesky jitter schedule
_NLL_FAIL = 1e10  # objective value returned when the kernel matrix is not factorizable


def _as_periodic(periodic, d):
    if periodic is None:
        return np.zeros(d, dtype=bool)
    p = np.asarray(periodic, dtype=bool)
    if p.shape != (d,):
        raise ValueError(f"periodic must have one flag per dimension ({d}), got shape {p.shape}")
    return p


def _scaled_diffs(A, B, periodic):
    """Per-dimension distance terms d_k for unit-cube points A (m, d) and B (n, d): (m, n, d)."""
    diff = A[:, None, :] - B[None, :, :]
    pidx = np.flatnonzero(periodic)
    if pidx.size:
        diff[..., pidx] = np.sin(np.pi * diff[..., pidx]) / np.pi
    return diff


def _matern_parts(r, s2):
    """Matern 5/2 value k = s2 (1 + t + t^2/3) e^-t with t = sqrt5 r, and e^-t."""
    t = _SQRT5 * r
    e = np.exp(-t)
    return s2 * (1.0 + t + t * t / 3.0) * e, e, t


def matern52_ard(U1, U2, lengthscales, signal_var, periodic=None):
    """Matern 5/2 ARD kernel (signal part, no noise) between unit-cube inputs.

    U1 is (m, d), U2 is (n, d), lengthscales is (d,) in unit-cube units. Returns (m, n).
    """
    U1 = np.atleast_2d(np.asarray(U1, dtype=float))
    U2 = np.atleast_2d(np.asarray(U2, dtype=float))
    d = U1.shape[1]
    periodic = _as_periodic(periodic, d)
    lengthscales = np.asarray(lengthscales, dtype=float).reshape(d)
    dk = _scaled_diffs(U1, U2, periodic)
    r = np.sqrt((dk * dk) @ (1.0 / lengthscales**2))
    return _matern_parts(r, float(signal_var))[0]


def _cholesky_jitter(K):
    """Lower Cholesky factor of K + jitter I, jitter 1e-8 up to 1e-4 (x10 per retry)."""
    eye = np.eye(K.shape[0])
    for jit in _JITTERS:
        try:
            return cholesky(K + jit * eye, lower=True, check_finite=False)
        except LinAlgError:
            continue
    raise LinAlgError("kernel matrix is not positive definite up to jitter 1e-4")


def _inverse_from_chol(L):
    """K^-1 from its lower Cholesky factor: Linv by dtrtri, then Linv^T Linv.

    [ours] Not cho_solve(L, I): on this machine's OpenBLAS, multi-RHS triangular solves ran
    about 100x slower than dtrtri plus one matmul at n = 100 (32 threads, shared load).
    """
    Linv = np.tril(lapack.dtrtri(L, lower=1)[0])
    return Linv.T @ Linv


def _standardize(y):
    mean = float(np.mean(y))
    std = float(np.std(y))
    scale = std if std > 0.0 else 1.0
    return (y - mean) / scale, mean, scale


class GPLCB:
    """GP-LCB minimizer in ask/tell form. See the module docstring for the method.

    Parameters
    ----------
    bounds : (d, 2) array of [lo, hi] per dimension (original units).
    periodic : list of bool, one per dimension. A periodic dimension is a phase whose bounds
        span one period (e.g. [-pi, pi]).
    rng : int, numpy Generator, or None.
    n_init, nu, delta, n_candidates, n_restarts : see the module docstring.

    Attributes
    ----------
    best_x, best_y : best observed point and value so far (None before the first tell).
    """

    def __init__(self, bounds, periodic=None, rng=None, n_init=3, nu=0.25, delta=0.1,
                 n_candidates=2000, n_restarts=5):
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] < 1:
            raise ValueError("bounds must have shape (d, 2)")
        if not np.all(bounds[:, 1] > bounds[:, 0]):
            raise ValueError("each upper bound must be greater than its lower bound")
        self.d = int(bounds.shape[0])
        self.lo = bounds[:, 0].copy()
        self.hi = bounds[:, 1].copy()
        self.span = self.hi - self.lo
        self.periodic = _as_periodic(periodic, self.d)
        self._rng = np.random.default_rng(rng)
        self.n_init = int(n_init)
        self.nu = float(nu)
        self.delta = float(delta)
        self.n_candidates = int(n_candidates)
        self.n_restarts = max(1, int(n_restarts))

        self.best_x = None
        self.best_y = None
        self._U = np.empty((0, self.d))  # observed points, unit cube
        self._y = np.empty(0)            # observed values, original units
        self._n_asks = 0
        self._gp_asks = 0                # asks answered by the GP (not the random start)
        self._theta = None               # MAP log-hyperparameters [log l (d), log s2, log sn2]
        self._post = None                # posterior for current data and theta
        self._D2 = None                  # squared per-dimension distances of training points

        # [ours] hyperparameter priors (mean, sd) and boxes, in the order of theta
        self._prior_mean = np.r_[np.full(self.d, math.log(0.3)), 0.0, math.log(0.05)]
        self._prior_sd = np.r_[np.ones(self.d), 1.0, 1.5]
        self._theta_lb = np.r_[np.full(self.d, math.log(0.01)), math.log(0.01), math.log(1e-6)]
        self._theta_ub = np.r_[np.full(self.d, math.log(10.0)), math.log(100.0), math.log(1.0)]

    # ----------------------------------------------------------------- public API

    def ask(self):
        """Next point to evaluate, shape (d,), in original units and within bounds."""
        self._n_asks += 1
        if self._n_asks <= self.n_init or self._y.size == 0:
            return self._from_unit(self._rng.random(self.d))

        self._gp_asks += 1
        post = self._ensure_posterior(refit=self._refit_due())
        kappa = self._kappa(self._y.size)

        cand = self._rng.random((self.n_candidates, self.d))
        if self.best_x is not None:
            cand = np.vstack([cand, self._to_unit(self.best_x)[None, :]])
        lcb = self._lcb_batch(post, cand, kappa)
        starts = cand[np.argsort(lcb)[:5]]

        best_u, best_val = starts[0], math.inf
        for u0 in starts:
            res = minimize(self._lcb_point, u0, args=(post, kappa), jac=True,
                           method="L-BFGS-B", bounds=[(0.0, 1.0)] * self.d,
                           options={"maxiter": 100})
            if res.fun < best_val:
                best_val, best_u = float(res.fun), np.clip(res.x, 0.0, 1.0)
        return self._from_unit(best_u)

    def tell(self, x, y):
        """Report the value y observed at x."""
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape != (self.d,):
            raise ValueError(f"x must have shape ({self.d},), got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x must be finite")
        y = float(y)
        if not math.isfinite(y):
            raise ValueError("y must be finite")
        x = self._normalize_point(x)
        self._U = np.vstack([self._U, self._to_unit(x)[None, :]])
        self._y = np.append(self._y, y)
        if self.best_y is None or y < self.best_y:
            self.best_x = x.copy()
            self.best_y = y
        self._D2 = None
        self._post = None

    def predict(self, X):
        """Posterior mean and latent-f standard deviation at X (m, d), in original y units.

        The sd excludes observation noise (sn2), the same variance the acquisition uses.
        Needs at least one observation.
        """
        if self._y.size == 0:
            raise ValueError("predict needs at least one observation")
        X = np.asarray(X, dtype=float).reshape(-1, self.d)
        post = self._ensure_posterior(refit=self._theta is None)
        mz, var = self._predict_z(post, self._query_unit(X))
        return post.ymean + post.yscale * mz, post.yscale * np.sqrt(var)

    # ------------------------------------------------------------ coordinates

    def _to_unit(self, x):
        return (np.asarray(x, dtype=float) - self.lo) / self.span

    def _from_unit(self, u):
        u = np.asarray(u, dtype=float)
        p = self.periodic
        x = self.lo + u * self.span
        x[p] = self.lo[p] + np.mod(u[p] * self.span[p], self.span[p])
        x[~p] = np.clip(x[~p], self.lo[~p], self.hi[~p])
        return x

    def _normalize_point(self, x):
        x = np.array(x, dtype=float)
        p = self.periodic
        x[p] = self.lo[p] + np.mod(x[p] - self.lo[p], self.span[p])
        x[p] = np.where(x[p] >= self.hi[p], self.lo[p], x[p])
        q = ~p
        if np.any(x[q] < self.lo[q] - 1e-9) or np.any(x[q] > self.hi[q] + 1e-9):
            raise ValueError("x is outside the bounds")
        x[q] = np.clip(x[q], self.lo[q], self.hi[q])
        return x

    def _query_unit(self, X):
        """Unit-cube coordinates of query points; periodic dims wrapped, others left as is."""
        X = np.array(X, dtype=float)
        p = self.periodic
        X[:, p] = self.lo[p] + np.mod(X[:, p] - self.lo[p], self.span[p])
        return (X - self.lo) / self.span

    # ------------------------------------------------------------ model

    def _refit_due(self):
        """[ours] Refit the hyperparameters on every GP ask while n < 20, then on every 5th.

        Measured on our workstation at n = 100, d = 3: a full MAP fit takes about 0.1 s, which does not
        fit the 50 ms per-ask budget; the posterior (with the kept hyperparameters) is rebuilt on
        every ask regardless.
        """
        return self._y.size < 20 or self._gp_asks % 5 == 1

    def _kappa(self, n):
        n = max(int(n), 1)
        tau = 2.0 * math.log(n ** (self.d / 2.0 + 2.0) * math.pi**2 / (3.0 * self.delta))
        return math.sqrt(max(self.nu * tau, 0.0))

    def _pair_sq(self):
        if self._D2 is None:
            dk = _scaled_diffs(self._U, self._U, self.periodic)
            self._D2 = dk * dk
        return self._D2

    def _neg_log_post(self, theta, D2, z):
        """Negative log marginal likelihood plus negative log prior, and its gradient."""
        d = self.d
        log_l = theta[:d]
        s2 = math.exp(theta[d])
        sn2 = math.exp(theta[d + 1])
        w = np.exp(-2.0 * log_l)                       # 1 / l_k^2
        ks, e, t = _matern_parts(np.sqrt(D2 @ w), s2)
        eye = np.eye(z.size)
        try:
            L = _cholesky_jitter(ks + sn2 * eye)
        except LinAlgError:
            return _NLL_FAIL, np.zeros(d + 2)
        alpha = cho_solve((L, True), z, check_finite=False)
        nll = 0.5 * z @ alpha + np.log(np.diag(L)).sum()
        dev = (theta - self._prior_mean) / self._prior_sd
        f = nll + 0.5 * dev @ dev

        kinv = _inverse_from_chol(L)
        W = kinv - np.outer(alpha, alpha)              # d(nll)/dK = 0.5 W
        G = (5.0 / 3.0) * s2 * (1.0 + t) * e           # dk/dlog l_k = G * D2_k * w_k
        g = np.empty(d + 2)
        g[:d] = 0.5 * w * np.einsum("ij,ijk->k", W * G, D2)
        g[d] = 0.5 * np.sum(W * ks)                    # dK/dlog s2 = ks
        g[d + 1] = 0.5 * sn2 * np.trace(W)             # dK/dlog sn2 = sn2 I
        g += dev / self._prior_sd
        return f, g

    def _fit_hyper(self):
        z, _, _ = _standardize(self._y)
        D2 = self._pair_sq()
        lb, ub = self._theta_lb, self._theta_ub
        bounds = list(zip(lb, ub))
        prev = self._theta if self._theta is not None else self._prior_mean
        starts = [np.clip(prev, lb, ub)]
        for _ in range(self.n_restarts - 1):
            starts.append(np.clip(self._prior_mean + self._prior_sd * self._rng.standard_normal(
                self._prior_mean.size), lb, ub))

        best_f, best_theta = math.inf, None
        for x0 in starts:
            res = minimize(self._neg_log_post, x0, args=(D2, z), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": 100})
            if res.fun < _NLL_FAIL and res.fun < best_f:
                best_f, best_theta = float(res.fun), res.x
        return np.array(best_theta if best_theta is not None else prev, dtype=float)

    def _build_posterior(self, theta):
        d = self.d
        z, ymean, yscale = _standardize(self._y)
        s2 = math.exp(theta[d])
        sn2 = math.exp(theta[d + 1])
        w = np.exp(-2.0 * theta[:d])
        ks, _, _ = _matern_parts(np.sqrt(self._pair_sq() @ w), s2)
        L = _cholesky_jitter(ks + sn2 * np.eye(z.size))
        return SimpleNamespace(
            w=w, s2=s2, L=L, alpha=cho_solve((L, True), z, check_finite=False),
            kinv=_inverse_from_chol(L),
            ymean=ymean, yscale=yscale,
        )

    def _ensure_posterior(self, refit):
        if refit or self._theta is None:
            self._theta = self._fit_hyper()
            self._post = None
        if self._post is None:
            self._post = self._build_posterior(self._theta)
        return self._post

    def _cross_kernel(self, post, Uq):
        dk = _scaled_diffs(Uq, self._U, self.periodic)
        ks, _, _ = _matern_parts(np.sqrt((dk * dk) @ post.w), post.s2)
        return ks

    def _predict_z(self, post, Uq):
        """Posterior mean and latent variance in standardized units, shape (m,)."""
        kq = self._cross_kernel(post, Uq)
        mz = kq @ post.alpha
        var = post.s2 - np.einsum("ij,ij->i", kq @ post.kinv, kq)
        return mz, np.maximum(var, 0.0)

    def _lcb_batch(self, post, Uq, kappa):
        mz, var = self._predict_z(post, Uq)
        return mz - kappa * np.sqrt(var)

    def _lcb_point(self, u, post, kappa):
        """LCB (standardized units) at one unit-cube point and its gradient in u."""
        diff = u[None, :] - self._U
        dk = np.where(self.periodic, np.sin(np.pi * diff) / np.pi, diff)
        c = np.where(self.periodic, np.cos(np.pi * diff), 1.0)  # d(dk)/du
        dkw = dk * post.w                                       # w_k * dk
        r = np.sqrt((dkw * dk).sum(axis=1))
        ks, e, t = _matern_parts(r, post.s2)
        h = -(5.0 / 3.0) * post.s2 * (1.0 + t) * e             # s2 phi'(r) / r
        kv = ks
        v = post.kinv @ kv
        mz = kv @ post.alpha
        var = post.s2 - kv @ v
        sdz = math.sqrt(max(var, 0.0))
        grad = (post.alpha * h) @ (dkw * c)            # d mz / du
        if var > 1e-12:
            grad_var = -2.0 * ((v * h) @ (dkw * c))    # d var / du
            grad = grad - kappa * grad_var / (2.0 * sdz)
        return mz - kappa * sdz, grad
