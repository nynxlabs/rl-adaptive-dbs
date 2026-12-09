"""Unit checks of the Detorakis 2015 plant and its proportional controller (printed facts only)."""
from __future__ import annotations

import numpy as np
import pytest

from controllers.parkinsons.baselines.field_proportional import FieldProportional
from plants.parkinsons.detorakis2015 import (
    Params,
    STNGPeField,
    alpha_profile,
    delay_steps,
    sigmoid,
    silence,
    unit_kernels,
    w22_l2_norm,
)


def test_sigmoid_printed_facts():
    p = Params()
    # S(0) = b, range (0, m), max slope 1 (eq.sigmoid, claim.slopes)
    assert sigmoid(0.0, p.m1, p.b1) == pytest.approx(p.b1)
    assert sigmoid(0.0, p.m2, p.b2) == pytest.approx(p.b2)
    x = np.linspace(-3000, 3000, 600001)
    for m, b in ((p.m1, p.b1), (p.m2, p.b2)):
        s = sigmoid(x, m, b)
        assert 0 <= s.min() and s.max() <= m
        assert np.gradient(s, x).max() == pytest.approx(1.0, rel=1e-3)


def test_geometry_and_kernels():
    p = Params()
    k = unit_kernels(p)
    n = p.m // 6
    assert n == 10
    assert all(v.shape == (n, n) for v in k.values())
    assert (k["w12"] <= 0).all() and (k["w21"] >= 0).all() and (k["w22"] <= 0).all()
    assert np.allclose(np.diag(k["w22"]), 0.0)          # w22 is zero at r = r'
    assert np.allclose(k["w22"], k["w22"].T)
    a = alpha_profile(p)
    assert a.max() <= 1.0 and np.allclose(a, a[::-1])  # centred at 1.25 mm on the STN nodes
    assert w22_l2_norm(p) < 1.0                          # Eq. 4 with l2 = 1


def test_delays_follow_presynaptic_velocity():
    p = Params()
    d = delay_steps(p)
    # STN -> GPe travels at c1, GPe -> STN at c2 < c1, so the return path is slower
    assert d["d21"].mean() < d["d12"].mean()
    assert d["d21"].min() >= 4 and d["d12"].max() <= 11


def test_code_options_match_the_authors_code_facts():
    """Ledger code.*: facts read from the authors' code (commit 178b784), restated, not copied."""
    # the code stage was opened from the first paper-only pass, so its readings are pinned here
    p = Params().with_(sigma_units="normalized", mu2_mm=13.25, w22_norm="integral",
                       grid="linspace", delay_rounding="floor", delay_offset=-1, kernel_shift="index")
    n, h = p.m // 6, 1.0 / (p.m - 1)
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")    # STN a, GPe b
    k = unit_kernels(p)
    # index-aligned bands: STN a <-> GPe b at kernel distance |a - b| / 59
    assert np.allclose(k["w12"], -np.exp(-((np.abs(a - b) * h) ** 2) / (2 * p.sigma12)) / p.m)
    # delays: floor(true distance / c) - 1, the true distance from linspace(0, 1, 60)
    d = delay_steps(p)
    dist = np.abs((p.m - n + b) - a) * h
    assert np.array_equal(d["d12"], np.floor(dist / p.c2).astype(int) - 1)
    assert np.array_equal(d["d21"], (np.floor(dist / p.c1).astype(int) - 1).T)
    # sigma as a standard deviation: g(sigma) = exp(-1/2)
    q = p.with_(sigma_form="std")
    w = unit_kernels(q)["w21"] * q.m
    assert w[1, 0] == pytest.approx(np.exp(-0.5 * (h / q.sigma21) ** 2))


def test_seeded_and_noise_pairing():
    a = STNGPeField(Params(), lanes=3, seed=5)
    b = STNGPeField(Params(), lanes=3, seed=5)
    for _ in range(50):
        za, _ = a.step()
        zb, _ = b.step(np.zeros((3, 10)))   # zero stimulation draws the same noise
    assert np.array_equal(za, zb)


def test_silence_counts():
    rng = np.random.default_rng(0)
    base = alpha_profile(Params())
    for frac, k in ((0.0, 0), (0.25, 3), (0.5, 5), (0.75, 8), (1.0, 10)):
        assert int((silence(base, frac, rng) == 0).sum()) == k


def test_controller_modes_and_delay():
    z = np.arange(10.0)[None, :]
    assert np.allclose(FieldProportional(2.0)(z), -2.0 * z)
    s = FieldProportional(6.0, mode="single", dr=1 / 60)(z)
    assert s.shape == (1, 1) and s[0, 0] == pytest.approx(-6.0 * z.sum() / 60)
    c = FieldProportional(1.0, delay_steps=2)
    outs = [c(np.full((1, 10), float(t)))[0, 0] for t in range(5)]
    assert outs == [0.0, 0.0, 0.0, -1.0, -2.0]


def test_large_gain_converges_without_noise():
    """claim.theorem, at our scale: constant inputs, k_c = 12 -> constant pattern."""
    p = Params(noise=False)
    m = STNGPeField(p, lanes=1)
    c = FieldProportional(12.0)
    z = []
    for _ in range(1500):
        z.append(m.step(c(m.z1))[0].copy())
    tail = np.array(z[-300:])
    assert np.ptp(tail, axis=0).max() < 1e-3


def test_w22_norm_readings():
    """claim.w22_norm: the printed 0.95 is the Frobenius norm of the K22-scaled 10 x 10 kernel
    with sigma on one population's [0, 1] (ledger gap.w22_norm); the first pass's reading gave 0.02."""
    assert w22_l2_norm(Params()) == pytest.approx(0.95, rel=0.01)
    first = Params(sigma_units="normalized", mu2_mm=13.25, w22_norm="integral")
    assert w22_l2_norm(first) == pytest.approx(0.0208, rel=0.01)


def test_bands_on_block_diagonal():
    """ledger gap.mu2 / Fig. 2 (left): with mu2 = 13.75 mm each STN node pairs with the GPe node
    in the same place of its population."""
    k = unit_kernels(Params())
    n = k["w21"].shape[0]
    assert (np.argmax(k["w21"], axis=1) == np.arange(n)).all()
    assert (np.argmin(k["w12"], axis=1) == np.arange(n)).all()


def test_delay_index_to_next_is_one_step_shorter():
    a, b = delay_steps(Params()), delay_steps(Params(delay_index="to_next"))
    for key in ("d12", "d21"):
        assert (a[key] - b[key] == 1).all()
    assert b["d22"].min() == 0
