"""DLEP measures (adapters.dlep) on synthetic signals with known answers."""
import numpy as np
import pytest

from adapters import dlep

FS = 10_000.0


def ringing(t_ms, f_hz=330.0, tau_ms=6.0, amp=20.0, onset_ms=2.0):
    """A damped oscillation starting at onset_ms (a DLEP-like test signal)."""
    s = np.where(t_ms >= onset_ms, amp * np.exp(-(t_ms - onset_ms) / tau_ms)
                 * np.sin(2 * np.pi * f_hz * (t_ms - onset_ms) / 1000.0), 0.0)
    return s


def test_savgol_keeps_polynomials_up_to_its_order():
    t = np.linspace(-1, 1, 501)
    for order in (2, 3):
        x = 3 + 2 * t - 5 * t**2
        assert np.allclose(dlep.detrend(x, 250.0, window_ms=60.0, order=order)[40:-40], 0, atol=1e-9)


def test_detrend_removes_slow_drift_but_keeps_the_ringing():
    t = np.arange(0, 40, 1000 / FS)
    ring = ringing(t)
    drift = 50 * np.exp(-t / 15.0)
    y = dlep.detrend(ring + drift, FS)
    m = (t >= 4) & (t <= 20)
    assert np.sqrt(np.mean((y[m] - ring[m]) ** 2)) < 0.25 * np.sqrt(np.mean(ring[m] ** 2))


@pytest.mark.parametrize("f_hz", [280.0, 330.0, 450.0])
def test_frequency_from_the_first_two_peaks(f_hz):
    t = np.arange(0, 40, 1000 / FS)
    est = dlep.frequency(t, ringing(t, f_hz=f_hz), (4.0, 20.0))
    assert est == pytest.approx(f_hz, rel=0.02)


def test_frequency_is_nan_without_two_peaks():
    t = np.arange(0, 40, 1000 / FS)
    assert np.isnan(dlep.frequency(t, np.exp(-t / 5.0), (4.0, 20.0)))


def test_evoked_averages_over_events_and_refuses_short_recordings():
    rng = np.random.default_rng(0)
    n = int(2.0 * FS)
    t_all = np.arange(n) * 1000 / FS
    events = np.arange(100.0, 1900.0, 100.0)
    x = rng.normal(0, 5.0, n)
    for e in events:
        x += ringing(t_all - e, onset_ms=0.5)
    t, avg = dlep.evoked(x, FS, events, (-5.0, 95.0))
    assert t[0] == pytest.approx(-5.0) and t.size == int(100 * FS / 1000)
    clean = ringing(t, onset_ms=0.5)
    m = (t >= 4) & (t <= 20)
    assert np.corrcoef(avg[m], clean[m])[0, 1] > 0.9
    with pytest.raises(ValueError):
        dlep.evoked(x, FS, [1990.0], (-5.0, 95.0))
    with pytest.raises(ValueError):
        dlep.evoked(x, FS, [2.0], (-5.0, 95.0))


def test_measure_separates_a_response_from_noise():
    rng = np.random.default_rng(1)
    n = int(3.0 * FS)
    t_all = np.arange(n) * 1000 / FS
    x = rng.normal(0, 5.0, n)
    pulses = np.arange(1500.0, 2900.0, 100.0)
    for e in pulses:
        x += ringing(t_all - e, onset_ms=1.0)
    sham = np.arange(100.0, 1400.0, 100.0)
    on, off = dlep.measure(x, FS, pulses), dlep.measure(x, FS, sham)
    assert on["rms"] > 3 * off["rms"]
    assert on["frequency_hz"] == pytest.approx(330.0, rel=0.03)
