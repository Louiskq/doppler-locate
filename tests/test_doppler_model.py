import numpy as np
import pytest

from doppler_locate.detect.doppler_model import emission_time, heard_cpa_time, received_frequency
from doppler_locate.physics import speed_of_sound

C = 343.0


def test_speed_of_sound_reference_values():
    assert speed_of_sound(0.0) == pytest.approx(331.3, abs=0.1)
    assert speed_of_sound(20.0) == pytest.approx(343.2, abs=0.1)


def test_retarded_time_equation_holds():
    t0, v, d = 30.0, 120.0, 250.0
    t_rx = np.linspace(0, 60, 200)
    te = emission_time(t_rx, t0, v, d, C)
    lhs = C * (t_rx - te)
    rhs = np.sqrt(d**2 + v**2 * (te - t0) ** 2)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10)
    assert np.all(te < t_rx)  # causality


def test_frequency_is_f0_at_heard_closest_approach():
    t0, v, d, f0 = 30.0, 120.0, 250.0, 200.0
    f = received_frequency(heard_cpa_time(t0, d, C), t0, v, d, f0, C)
    assert f == pytest.approx(f0, rel=1e-12)


def test_asymptotes_match_classical_doppler():
    t0, v, d, f0 = 0.0, 100.0, 300.0, 200.0
    f_hi = received_frequency(-1e6, t0, v, d, f0, C)
    f_lo = received_frequency(1e6, t0, v, d, f0, C)
    assert f_hi == pytest.approx(f0 * C / (C - v), rel=1e-4)
    assert f_lo == pytest.approx(f0 * C / (C + v), rel=1e-4)
    assert f_hi / f_lo == pytest.approx((C + v) / (C - v), rel=1e-3)


def test_stationary_source_is_constant():
    t = np.linspace(-20, 20, 50)
    np.testing.assert_allclose(received_frequency(t, 0.0, 1e-6, 100.0, 150.0, C), 150.0, rtol=1e-6)


def test_monotonic_decreasing():
    t = np.linspace(0, 90, 2000)
    f = received_frequency(t, 45.0, 80.0, 400.0, 180.0, C)
    assert np.all(np.diff(f) < 0)


def test_closer_pass_is_steeper_at_midpoint():
    t0, v, f0 = 0.0, 100.0, 200.0
    slopes = []
    for d in (100.0, 400.0, 1600.0):
        tm = heard_cpa_time(t0, d, C)
        h = 1e-3
        slopes.append(abs(received_frequency(tm + h, t0, v, d, f0, C) - received_frequency(tm - h, t0, v, d, f0, C)) / (2 * h))
    assert slopes[0] > slopes[1] > slopes[2]
    # analytic mid-slope ~ f0 v^2 / (c d)
    assert slopes[1] == pytest.approx(200 * 100**2 / (C * 400), rel=0.05)


def test_matches_numerical_instantaneous_frequency_of_signal_phase():
    """Independent check: d(phase)/dt_rx of exp(i 2 pi f0 t_e(t_rx)) equals the model frequency."""
    t0, v, d, f0 = 20.0, 90.0, 350.0, 180.0
    t = np.linspace(0, 40, 400001)
    phase = 2 * np.pi * f0 * emission_time(t, t0, v, d, C)
    f_num = np.gradient(phase, t) / (2 * np.pi)
    np.testing.assert_allclose(f_num[1000:-1000], received_frequency(t, t0, v, d, f0, C)[1000:-1000], rtol=1e-5)
