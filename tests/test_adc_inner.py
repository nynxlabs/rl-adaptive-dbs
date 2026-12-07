"""Tests for the ADC inner loop: alpha-SWIFT, phase/power stimulator, cDBS train."""
import numpy as np
import pytest

from controllers.parkinsons.adc.inner import AlphaSwift, ContinuousStimulator, PhasePowerStimulator, power_db, wrap


def test_swift_reads_amplitude_and_phase_of_a_cosine():
    fs, f, A = 1000.0, 18.0, 0.3
    sw = AlphaSwift(1, f, fs)
    n = np.arange(5000)
    x = 5.0 + A * np.cos(2 * np.pi * f * n / fs)       # DC offset is removed
    for k in n:
        p, ph = sw.update(np.array([x[k]]))
    assert np.sqrt(p[0]) == pytest.approx(A, rel=0.05)
    assert wrap(ph[0] - 2 * np.pi * f * n[-1] / fs) == pytest.approx(0.0, abs=0.05)   # 0 at peak


def test_swift_rejects_off_frequency():
    fs = 1000.0
    sw = AlphaSwift(1, 18.0, fs)
    for k in range(5000):
        p, _ = sw.update(np.array([np.cos(2 * np.pi * 40.0 * k / fs)]))
    assert power_db(p[0]) < -20


def test_stimulator_fires_once_per_cycle_at_trigger_above_threshold():
    fs, f = 1000.0, 18.0
    st = PhasePowerStimulator(3, f, fs, mv_per_ma=0.5)
    trig = np.array([1.0, 1.0, 1.0])
    thr = np.array([-np.inf, -10.0, 100.0])          # always / power above -10 dB / never
    amp = np.array([2.0, 2.0, 2.0])
    fired_at = []
    for k in range(4000):
        dv, _ = st.step(np.full(3, np.cos(2 * np.pi * f * k / fs)), trig, thr, amp)
        if k >= 2000 and dv[0] > 0:
            fired_at.append(k)
            assert dv[0] == pytest.approx(1.0)
    assert len(fired_at) == pytest.approx(2 * f, abs=1)
    assert st.pulses[1] > 0 and st.pulses[2] == 0
    ph = [wrap(2 * np.pi * f * k / fs) for k in fired_at]
    assert np.allclose(ph, 1.0, atol=2 * np.pi * f / fs + 0.1)


def test_cdbs_rate():
    cd = ContinuousStimulator(1, 130.0, 1000.0, mv_per_ma=1.0)
    n = sum(cd.step(1.0)[0] > 0 for _ in range(10000))
    assert n == 1300
