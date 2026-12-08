"""The beta ARV readout (adapters/beta_arv.py): PSD peak, the Chebyshev ARV on synthetic sines, the
call grid, refusals, and (when the cached PESD recording is present) the controller trace."""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from adapters.beta_arv import BetaArv, call_ends, peak_frequency  # noqa: E402

FS = 2000.0


def sine(f, amp, seconds, fs=FS):
    t = np.arange(int(round(seconds * fs))) / fs
    return amp * np.sin(2 * np.pi * f * t)


# ---------------------------------------------------------------- peak_frequency


def test_peak_frequency_finds_the_beta_line_inside_the_band():
    x = sine(25.0, 1.0, 4.0) + sine(60.0, 2.0, 4.0)
    assert peak_frequency(x, FS, band=(13.0, 30.0)) == 25.0


def test_peak_frequency_respects_the_band():
    x = sine(25.0, 1.0, 4.0) + sine(60.0, 2.0, 4.0)
    assert peak_frequency(x, FS, band=(13.0, 70.0)) == 60.0


def test_peak_frequency_refuses_a_recording_shorter_than_one_segment():
    with pytest.raises(ValueError):
        peak_frequency(sine(25.0, 1.0, 0.5), FS, segment_s=1.0)


def test_peak_frequency_refuses_an_empty_band():
    with pytest.raises(ValueError):
        peak_frequency(sine(25.0, 1.0, 4.0), FS, band=(1100.0, 1200.0))  # above Nyquist (1 kHz)


# ---------------------------------------------------------------- BetaArv


def _gain_at(b, f):
    """|H(f)| of the filter as designed (one pass; the default form "ba")."""
    from scipy.signal import freqz

    _, h = freqz(*b._filt, worN=[f], fs=b.fs)
    return float(np.abs(h[0]))


@pytest.mark.parametrize("amp", [1.0, 0.7])
def test_causal_arv_of_a_25_hz_sine_is_filter_gain_times_2A_over_pi(amp):
    # The mean of |sine| is 2A/pi. The Chebyshev passband (0.5 dB ripple) scales it by |H(25 Hz)|,
    # about 0.951 for one pass; the causal readout has no edge transient inside its epoch.
    b = BetaArv(FS, 25.0, zero_phase=False)
    expected = _gain_at(b, 25.0) * 2 * amp / np.pi
    assert expected == pytest.approx(0.951 * 2 * amp / np.pi, rel=1e-3)
    assert b.at(sine(25.0, amp, 10.0)) == pytest.approx(expected, rel=1e-3)


def test_zero_phase_arv_of_a_25_hz_sine_is_within_the_filter_envelope():
    # filtfilt's end transient reaches the 0.1 s epoch that sits 0.1-0.2 s before the window
    # end (the discard only removes the last 0.1 s), so the zero-phase reading of a pure sine
    # is not exactly |H|^2 * 2A/pi. It must still be a sizeable fraction of 2A/pi.
    b = BetaArv(FS, 25.0)
    got = b.at(sine(25.0, 1.0, 10.0))
    assert 0.5 * (2 / np.pi) < got < 1.1 * (2 / np.pi)


def test_arv_rejects_a_60_hz_sine():
    b = BetaArv(FS, 25.0)
    assert b.at(sine(60.0, 1.0, 10.0)) < 0.05 * (2 / np.pi)


def test_series_equals_repeated_at_calls():
    rng = np.random.default_rng(1000)
    x = rng.standard_normal(10000) * 0.01 + sine(25.0, 0.5, 5.0)
    b = BetaArv(FS, 25.0)
    ends = [4000, 5000, 9000, 10000]
    np.testing.assert_array_equal(b.series(x, ends), np.array([b.at(x, e) for e in ends]))


def test_at_defaults_to_the_whole_signal():
    x = sine(25.0, 1.0, 4.0)
    b = BetaArv(FS, 25.0)
    assert b.at(x) == b.at(x, x.size)


def test_arv_needs_a_full_window_before_the_call():
    b = BetaArv(FS, 25.0)
    assert b.n_window == 4000
    with pytest.raises(ValueError):
        b.at(np.zeros(3000))
    with pytest.raises(ValueError):
        b.at(np.zeros(10000), end=3999)
    with pytest.raises(ValueError):
        b.at(np.zeros(10000), end=10001)


def test_window_must_hold_the_epoch_and_discard():
    with pytest.raises(ValueError):
        BetaArv(FS, 25.0, window_s=0.1, epoch_s=0.1, discard_s=0.1)


def test_band_above_nyquist_is_refused():
    with pytest.raises(ValueError):
        BetaArv(fs=100.0, center_hz=60.0)  # band 56-64 Hz, Nyquist 50 Hz


def test_unknown_form_is_refused():
    with pytest.raises(ValueError):
        BetaArv(FS, 25.0, form="zpk")


# ---------------------------------------------------------------- call_ends


def test_call_ends_are_evenly_spaced_at_the_control_period():
    n = 77400
    ends = call_ends(n, FS, 0.02, first_s=10.0)
    assert ends[0] == 20000
    assert np.all(np.diff(ends) == 40)  # 0.02 s x 2000 Hz
    assert ends[-1] <= n
    assert ends.min() >= 1


def test_call_ends_drop_calls_past_the_recording():
    ends = call_ends(1000, FS, 0.02, first_s=0.0)
    assert ends.size > 0
    assert ends.max() <= 1000 and ends.min() >= 1


# ---------------------------------------------------------------- PESD controller trace

# A local clone of the dataset (adapters/datasets/pesd.py: $PESD_ROOT or the default cache path).
PESD = Path(os.environ.get("PESD_ROOT", Path.home() / ".cache/rl-adaptive-dbs/pesd/repo")) / "Parkinson_Data" / "seed_1004"


@pytest.mark.skipif(not (PESD / "STN_LFP.mat").exists() or not (PESD / "controller_beta_values.csv").exists(),
                    reason="the cached PESD recording (seed_1004) isn't present")
def test_matches_the_pesd_controller_trace():
    sio = pytest.importorskip("scipy.io")
    m = sio.loadmat(PESD / "STN_LFP.mat")
    seg = m["block"]["segments"][0, 0][0, 0]["analogsignals"][0, 0][0, 0]
    assert float(np.ravel(seg["sampling_rate"][0, 0])[0]) == 2.0  # per ms, i.e. 2 kHz
    x = seg["signal"][0, 0].ravel()
    csv = np.loadtxt(PESD / "controller_beta_values.csv")
    assert csv.size == 1400

    # The controller's centre is the whole recording's PSD peak (25 Hz); the stream holds 41
    # samples per 20 ms call, so call k ends at n - 41 (1399 - k).
    assert peak_frequency(x, FS) == 25.0
    ks = np.arange(0, 1400, 10)
    ends = x.size - 41 * (1399 - ks)
    ours = BetaArv(FS, 25.0).series(x, ends)
    rel = np.abs(ours - csv[ks]) / csv[ks]
    assert np.median(rel) < 1e-3
