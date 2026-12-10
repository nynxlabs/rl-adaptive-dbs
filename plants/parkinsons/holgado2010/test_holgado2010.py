"""Plant checks against what Join et al. 2026 prints (spec ids in .pawtrace/papers/join2026/)."""
import numpy as np
import pytest

from plants.parkinsons.holgado2010 import Params, STNGPeRate, fixed_point, sigmoid


def test_sigmoid_baseline_ceiling_slope():
    # eq.sigmoid: S(0) = b_i, S(+inf) = m_i; slope at most 1 (Fleming et al. 2020 'slope 1')
    for M, B in ((300.0, 17.0), (400.0, 75.0)):
        assert sigmoid(0.0, M, B) == pytest.approx(B)
        assert sigmoid(1e5, M, B) == pytest.approx(M)
        x = np.linspace(-500, 500, 200001)
        assert np.gradient(sigmoid(x, M, B), x).max() == pytest.approx(1.0, abs=1e-3)


def test_delays_must_be_whole_steps():
    with pytest.raises(ValueError):
        STNGPeRate(Params(d12=6.05))


def test_fixed_point_solves_eq8():
    p = Params(u2_sign=-1.0)
    I1, I2 = p.g1 * 27.0, -p.g2 * 60.0 / 139.4
    x1, x2 = fixed_point(p, I1, I2)
    assert x1 == pytest.approx(float(sigmoid(-p.c12 * x2 + I1, p.M1, p.B1)), rel=1e-9)
    assert x2 == pytest.approx(float(sigmoid(p.c21 * x1 - p.c22 * x2 + I2, p.M2, p.B2)), rel=1e-9)


def _run(p: Params, p_in: float, ms: float) -> np.ndarray:
    m = STNGPeRate(p, lanes=1, p0=p_in, u2_0=60 / 139.4)
    out = np.empty(int(ms / p.dt))
    for k in range(len(out)):
        out[k] = m.step(0.0, p_in, 60 / 139.4)[0][0]
    return out


def test_fixed_point_history_stays_put():
    p = Params(u2_sign=-1.0, history="fixed_point")
    x = _run(p, 27.0, 50.0)
    assert np.ptp(x) < 1e-9


def test_claim_s1_regimes():
    # claim.s1_regimes with the adopted sign (ledger gap.u2_sign): p = 27 settles, p = 42 oscillates in beta
    p = Params(u2_sign=-1.0)
    lo = _run(p, 27.0, 1000.0)[-3000:]
    hi = _run(p, 42.0, 1000.0)[-6000:]
    assert np.ptp(lo) < 0.1
    assert np.ptp(hi) > 5.0
    f = np.fft.rfftfreq(1 << 16, 1e-4)[np.argmax(np.abs(np.fft.rfft(hi - hi.mean(), 1 << 16)))]
    assert 13.0 <= f <= 30.0
