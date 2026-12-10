import numpy as np
import pytest

from adapters.beta_p2p import BetaP2P, bandpass_fir, gain


def _feed(sig, **kw):
    b = BetaP2P(0.1, lanes=1, **kw)
    out = np.array([b.push(v)[1][0] for v in sig])
    return b, out


def test_band_edges_and_stopband():
    h = bandpass_fir(13, 30, 10000.0, 2001)
    g = gain(h, [0.0, 21.5, 50.0], 10000.0)
    assert g[0] < 0.01 and g[2] < 0.01
    assert g[1] == pytest.approx(1.0, abs=0.02)


def test_peak_to_peak_of_a_beta_sine_and_a_gamma_sine():
    t = np.arange(8000) * 1e-4
    _, beta = _feed(40.0 + 3.0 * np.sin(2 * np.pi * 20 * t))
    _, gamma = _feed(40.0 + 3.0 * np.sin(2 * np.pi * 50 * t))
    assert beta[-1] == pytest.approx(6.0, rel=0.02)   # 2 x amplitude, DC removed
    assert gamma[-1] < 0.1


def test_window_is_one_thirteenth_second():
    b = BetaP2P(0.1)
    assert b.window_samples == 769
