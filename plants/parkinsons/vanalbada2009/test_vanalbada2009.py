"""Tests for the van Albada & Robinson BGTCS plant: fixed points against Paper I Table 3, loop
gains against Paper II § 4.1, and the integrator."""
import numpy as np
import pytest

from plants.parkinsons.vanalbada2009 import BGTCS, fixed_point, full_parkinsonian, healthy, loop_gains

ORDER = ("e", "d1", "d2", "p1", "p2", "z", "s", "r")


def two_sf(x):
    return float(f"{x:.2g}")


@pytest.mark.parametrize("params, table3", [
    (healthy, [12, 7.4, 3.5, 69, 48, 28, 14, 28]),            # vanalbada2009a data.table3, column a
    (full_parkinsonian, [12, 2.2, 12, 110, 47, 36, 10, 27]),  # column h
])
def test_fixed_point_matches_table3(params, table3):
    r = fixed_point(params())
    assert [two_sf(r[a]) for a in ORDER] == table3


def test_three_fixed_points_low_is_first():
    rates = fixed_point(healthy(), which="all")
    assert len(rates) == 3                                    # vanalbada2009a claim.three_fixed_points
    assert rates[0]["s"] < rates[1]["s"] < rates[2]["s"]


@pytest.mark.parametrize("params, paper", [
    (healthy, dict(gee_plus_gei=-0.91, direct=0.29, hyperdirect=-0.35, stn_gpe=-0.89, indirect=-0.27)),
    (full_parkinsonian, dict(gee_plus_gei=-0.59, direct=0.042, hyperdirect=-0.40, stn_gpe=-1.1, indirect=-3.0)),
])
def test_loop_gains_match_paper2(params, paper):   # vanalbada2009b claim.gains_healthy_pd
    g = loop_gains(params())
    for k, v in paper.items():
        assert two_sf(g[k]) == pytest.approx(v), k


def test_noise_free_stays_at_fixed_point():
    m = BGTCS(full_parkinsonian(), n=2, noise_sd=0.0)
    v0 = m.V.copy()
    m.run(2000, record=())
    assert np.allclose(m.V, v0, atol=1e-6)


@pytest.mark.parametrize("params", [healthy, full_parkinsonian])
def test_exact_integrator_matches_fine_euler(params):
    """Step response of V_GPi to +1 s^-1 brainstem input: exact (ZOH) at 1 ms within 3% of
    forward Euler at 10 us."""
    traces = {}
    for dt, meth in ((1e-3, "exact"), (1e-5, "euler")):
        P = params()
        m = BGTCS(P, n=1, dt=dt, noise_sd=0.0, method=meth)
        m.phi_n = P.phi_n + 1.0
        dec = int(round(1e-3 / dt))
        x = m.run(int(round(0.3 / dt)), record=("p1",))["p1"][dec - 1::dec, 0]
        traces[meth] = x - x[0]
    ref = traces["euler"]
    assert np.abs(traces["exact"] - ref).max() < 0.03 * np.abs(ref).max()


def test_delay_must_fit_step():
    with pytest.raises(ValueError):
        BGTCS(healthy(), dt=0.3e-3)


def test_lanes_are_independent_and_seeded():
    a = BGTCS(full_parkinsonian(), n=3, rng=np.random.default_rng(1)).run(500)["p1"]
    b = BGTCS(full_parkinsonian(), n=3, rng=np.random.default_rng(1)).run(500)["p1"]
    assert np.array_equal(a, b)
    assert not np.allclose(a[:, 0], a[:, 1])


def test_stimulus_adds_to_stn_voltage():
    m = BGTCS(full_parkinsonian(), n=2, noise_sd=0.0)
    m.step(np.array([0.0, 0.5]))
    assert m.V[6, 1] - m.V[6, 0] == pytest.approx(0.5)   # index 6 = STN ("z")
