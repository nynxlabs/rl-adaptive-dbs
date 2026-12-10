import numpy as np
import pytest

from controllers.parkinsons.baselines.model_free_ip import IPConfig, ModelFreeIP, pi_gains


def test_lowpass_estimator_exact_for_constant_F():
    # y' = F + alpha u with u = 0 before t_on: the estimate converges to F
    dt, F = 1e-4, 3.0
    c = ModelFreeIP(IPConfig(t_on_s=1e9), dt_s=dt)
    y = 0.0
    for k in range(int(8.0 / dt)):
        c.step(y, k * dt)
        y += dt * F
    assert c.F_est[0] == pytest.approx(F, rel=1e-3)


def test_difference_estimator_is_sampled_pi():
    alpha, K, h = 50.0, 5.0, 1e-3
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.standard_normal(500))
    c = ModelFreeIP(IPConfig(alpha=alpha, K=K, y_ref=0.0, estimator="difference", t_on_s=-1.0), dt_s=h)
    u = np.array([c.step(v, k * h)[0] for k, v in enumerate(y)])
    kp, ki = pi_gains(alpha, K, h)
    assert kp == pytest.approx(-1 / (alpha * h)) and ki == pytest.approx(K / (alpha * h))
    e = y  # e = y - y*, y* = 0
    for k in range(1, len(y)):
        assert u[k] == pytest.approx(u[k - 1] + kp * (e[k] - e[k - 1]) - h * ki * e[k], abs=1e-9)


def test_no_control_before_t_on():
    c = ModelFreeIP(IPConfig(t_on_s=0.2), dt_s=1e-4)
    assert c.step(10.0, 0.1)[0] == 0.0
    assert c.step(10.0, 0.25)[0] != 0.0


@pytest.mark.parametrize("est", ["lowpass", "algebraic"])
def test_tracks_constant_disturbance(est):
    dt = 1e-4
    c = ModelFreeIP(IPConfig(y_ref=1.0, estimator=est, t_on_s=0.0), dt_s=dt)
    y = 0.0
    for k in range(int(10.0 / dt)):
        u = c.step(y, k * dt)[0]
        y += dt * (2.0 + 30.0 * u)
    assert y == pytest.approx(1.0, abs=0.01)
