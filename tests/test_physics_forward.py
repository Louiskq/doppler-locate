import numpy as np
import pytest
from scipy.optimize import brentq

from doppler_locate.detect.doppler_model import emission_time, received_frequency
from doppler_locate.physics import (
    AircraftTrack,
    ecef_to_geodetic,
    fit_f0_and_offset,
    geodetic_to_ecef,
    observer_ecef,
    predict_ratio,
    wind_ecef,
)
from doppler_locate.physics import doppler as dop

C = 343.0


def straight_line_case(v, d, t0=1000.0, span=1500.0, step=10.0, origin=(7.0e6, 1.0e6, 2.0e6)):
    """Observer at `origin`; aircraft on a straight ECEF line passing at distance d at time t0."""
    obs = np.array(origin, float)
    u_dir = np.array([0.0, 1.0, 0.0])
    u_perp = np.array([0.0, 0.0, 1.0])
    t = np.arange(t0 - span, t0 + span + 1e-9, step)
    pos = obs + d * u_perp + np.outer(v * (t - t0), u_dir)
    vel = np.tile(v * u_dir, (len(t), 1))
    return obs, AircraftTrack.from_ecef(t, pos, vel, max_gap_s=1e9), t0


@pytest.mark.parametrize("v,d", [(80.0, 400.0), (250.0, 3000.0), (30.0, 60.0), (200.0, 11000.0)])
def test_matches_analytic_straight_line_model(v, d):
    obs, tr, t0 = straight_line_case(v, d)
    t_rx = np.linspace(t0 - 100, t0 + 100, 2001)
    got = predict_ratio(tr, obs, t_rx, C).ratio[0]
    want = received_frequency(t_rx, t0, v, d, 1.0, C)
    np.testing.assert_allclose(got, want, rtol=1e-10)
    # emission times agree too
    np.testing.assert_allclose(predict_ratio(tr, obs, t_rx, C).t_emit[0], emission_time(t_rx, t0, v, d, C), atol=1e-8)


def great_circle(t, lat0=51.0, lon0=-1.0, alt=11000.0, speed=240.0, heading_deg=60.0):
    """Exact constant-speed great-circle motion at constant geocentric radius: (pos, vel) in ECEF."""
    p0 = geodetic_to_ecef(lat0, lon0, alt)
    r = np.linalg.norm(p0)
    up = p0 / r
    east = np.cross([0, 0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    hd = np.radians(heading_deg)
    tangent = np.sin(hd) * east + np.cos(hd) * north
    w = speed / r
    t = np.asarray(t, float)[:, None]
    pos = r * (np.cos(w * t) * up + np.sin(w * t) * tangent)
    vel = speed * (-np.sin(w * t) * up + np.cos(w * t) * tangent)
    return pos, vel


def mid_track_and_observer():
    """15-s-sampled great-circle track (0-800 s) and a listener ~4.5 km off its middle."""
    ts = np.arange(0.0, 800.0, 15.0)
    pos, vel = great_circle(ts)
    tr = AircraftTrack.from_ecef(ts, pos, vel, max_gap_s=60.0)
    lat, lon, _ = ecef_to_geodetic(great_circle([400.0])[0][0])
    return tr, geodetic_to_ecef(lat + 0.04, lon, 80.0)


def brute_force_ratio(obs, t_rx, wind, c=C):
    """Independent solution: bracket+brentq on the exact emission-time equation, analytic motion."""
    out = np.empty(len(t_rx))
    for i, tr in enumerate(t_rx):
        def g(te, tr=tr):
            p, _ = great_circle([te])
            return np.linalg.norm(obs - p[0] - wind * (tr - te)) - c * (tr - te)
        te = brentq(g, tr - 400.0, tr, xtol=1e-13, rtol=1e-15)
        p, v = great_circle([te])
        d = obs - p[0] - wind * (tr - te)
        n = d / np.linalg.norm(d)
        out[i] = (c + n @ wind) / (c - n @ (v[0] - wind))
    return out


@pytest.mark.parametrize("wind", [np.zeros(3), np.array([8.0, -5.0, 2.0]), np.array([-15.0, 12.0, 0.0])])
def test_matches_brute_force_on_a_curved_earth_track(wind):
    tr, obs = mid_track_and_observer()
    assert 5000 < np.linalg.norm(obs - great_circle([400.0])[0][0]) < 20000  # ~12 km slant (11 km up)
    # An approaching aircraft outruns its sound (0.7 Mach stretches the heard range ~3.4x), so
    # sound heard before ~t=320 s was emitted before this track starts: start the window later.
    t_rx = np.linspace(320.0, 600.0, 120)
    got = predict_ratio(tr, obs, t_rx, C, wind).ratio[0]
    want = brute_force_ratio(obs, t_rx, wind)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_wind_changes_the_frequency_in_the_right_direction():
    """Collinear case with a closed form: f/f0 = (c + w) / (c + w - vs) for wind w along +x."""
    vs, w, x_obs = 200.0, 20.0, 50000.0
    t = np.arange(-400.0, 300.0, 10.0)
    pos = np.stack([7.0e6 + vs * t, 0 * t, 0 * t], -1)
    tr = AircraftTrack.from_ecef(t, pos, np.tile([vs, 0, 0], (len(t), 1)), max_gap_s=1e9)
    obs = np.array([7.0e6 + x_obs, 0.0, 0.0])
    t_rx = np.array([20.0, 60.0, 120.0])
    got = predict_ratio(tr, obs, t_rx, C, wind=(w, 0, 0)).ratio[0]
    np.testing.assert_allclose(got, (C + w) / (C + w - vs), rtol=1e-12)
    calm = predict_ratio(tr, obs, t_rx, C).ratio[0]
    np.testing.assert_allclose(calm, C / (C - vs), rtol=1e-12)
    assert got[0] < calm[0]  # tailwind lowers the approaching-source ratio ... (c+w)/(c+w-v) < c/(c-v)


def test_unobservable_times_are_nan():
    obs, tr, t0 = straight_line_case(100.0, 500.0, span=50.0)
    t_rx = np.array([t0 - 500.0, t0, t0 + 500.0])  # before / during / after the track
    r = predict_ratio(tr, obs, t_rx, C)
    assert np.isnan(r.ratio[0, 0]) and np.isfinite(r.ratio[0, 1]) and np.isnan(r.ratio[0, 2])


def test_gap_in_track_gives_nan_not_a_guess():
    t = np.array([0.0, 10.0, 20.0, 400.0, 410.0])
    pos = np.stack([7.0e6 + 100 * t, 0 * t, 0 * t + 500.0], -1)
    tr = AircraftTrack.from_ecef(t, pos, np.tile([100, 0, 0], (5, 1)), max_gap_s=60.0)
    obs = np.array([7.0e6 + 1000.0, 0.0, 0.0])
    r = predict_ratio(tr, obs, np.array([8.0, 100.0]), C).ratio[0]
    assert np.isfinite(r[0]) and np.isnan(r[1])  # t=100 s was emitted inside the 20-400 s gap
    obs_late = np.array([7.0e6 + 100.0 * 405.0 + 800.0, 0.0, 0.0])
    assert np.isfinite(predict_ratio(tr, obs_late, 405.0, C).ratio[0, 0])


def test_batched_observers_match_single_observer_calls():
    obs, tr, t0 = straight_line_case(120.0, 800.0)
    rng = np.random.default_rng(3)
    many = obs + rng.normal(size=(25, 3)) * 500.0
    t_rx = np.linspace(t0 - 60, t0 + 60, 50)
    batch = predict_ratio(tr, many, t_rx, C).ratio
    for k in range(len(many)):
        np.testing.assert_allclose(batch[k], predict_ratio(tr, many[k], t_rx, C).ratio[0], rtol=0, atol=0)


def test_compiled_kernel_equals_pure_python_kernel():
    obs, tr, t0 = straight_line_case(120.0, 800.0)
    many = np.ascontiguousarray(obs + np.array([[0, 0, 0], [300, -200, 100], [-500, 50, 0]], float))
    t_rx = np.linspace(t0 - 30, t0 + 30, 17)
    w = (3.0, -2.0, 1.0)
    fast = predict_ratio(tr, many, t_rx, C, w)
    ratio = np.empty_like(fast.ratio)
    te = np.empty_like(fast.ratio)
    dop._kernel.py_func(many, t_rx, np.zeros(len(many)), tr.t, tr.pos, tr.vel, tr.seg_ok, C, *w, ratio, te)
    np.testing.assert_allclose(fast.ratio, ratio, rtol=1e-12)
    np.testing.assert_allclose(fast.t_emit, te, rtol=0, atol=1e-9)


def test_observer_and_wind_helpers():
    ground = 120.0
    o = observer_ecef(51.0, 0.0, ground, ear_height_m=1.5)
    np.testing.assert_allclose(o, geodetic_to_ecef(51.0, 0.0, 121.5))
    w = wind_ecef(0.0, 0.0, east_mps=5.0, north_mps=0.0)  # eastward wind at (0,0) points along +y
    np.testing.assert_allclose(w, [0, 5.0, 0], atol=1e-12)


def test_nuisance_fit_recovers_source_frequency_and_clock_offset():
    tr, obs = mid_track_and_observer()
    f0_true, offset_true = 187.3, 1.37
    t_audio = np.arange(320.0, 600.0, 0.1)
    k = np.tile([1.0, 2.0, 3.0], len(t_audio))
    t_obs = np.repeat(t_audio, 3)
    # the audio clock reads t_audio; true (ADS-B) time is t_audio + offset
    f_obs = k * f0_true * predict_ratio(tr, obs, t_obs + offset_true, C).ratio[0]
    f_obs += np.random.default_rng(4).normal(0, 0.15, f_obs.shape)
    fit = fit_f0_and_offset(tr, obs, t_obs, f_obs, k, C, offset_range_s=4.0)
    assert fit is not None
    assert fit.offset_s == pytest.approx(offset_true, abs=0.02)
    assert fit.f0_hz == pytest.approx(f0_true, abs=0.05)
    assert fit.rms_hz == pytest.approx(0.15, abs=0.03)
    lat, lon, _ = ecef_to_geodetic(obs)
    wrong = geodetic_to_ecef(lat + 0.25, lon - 0.3, 80.0)  # a different place hears a different curve
    worse = fit_f0_and_offset(tr, wrong, t_obs, f_obs, k, C, offset_range_s=4.0)
    assert worse is None or worse.rms_hz > 5 * fit.rms_hz


def test_nuisance_fit_returns_none_when_track_does_not_cover_the_data():
    ts = np.arange(0.0, 100.0, 10.0)
    pos, vel = great_circle(ts)
    tr = AircraftTrack.from_ecef(ts, pos, vel)
    obs = geodetic_to_ecef(51.05, -0.8, 80.0)
    assert fit_f0_and_offset(tr, obs, np.arange(500.0, 520.0, 0.5), np.full(40, 200.0), np.ones(40)) is None


def test_unix_epoch_timestamps_converge():
    """Regression: with t ~ 1.8e9 s (real ADS-B) doubles resolve only ~2e-7 s; the Newton solve
    once demanded 1e-9 s and returned NaN for every sample."""
    epoch = 1_794_657_000.0
    v, d, t0 = 85.0, 450.0, 1000.0
    obs, tr0, _ = straight_line_case(v, d, t0=t0)
    tr = AircraftTrack.from_ecef(tr0.t + epoch, tr0.pos, tr0.vel, max_gap_s=1e9)
    t_rx = np.linspace(t0 - 60, t0 + 60, 241)
    got = predict_ratio(tr, obs, t_rx + epoch, C).ratio[0]
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, received_frequency(t_rx, t0, v, d, 1.0, C), rtol=1e-7)


def test_per_observer_time_offsets_equal_shifting_the_times():
    obs, tr, t0 = straight_line_case(120.0, 800.0)
    many = obs + np.array([[0, 0, 0], [300, -200, 100], [-500, 50, 0]], float)
    t_rx = np.linspace(t0 - 30, t0 + 30, 40)
    offs = np.array([0.0, 2.5, -4.0])
    got = predict_ratio(tr, many, t_rx, C, t_offsets=offs).ratio
    for k in range(3):
        np.testing.assert_allclose(got[k], predict_ratio(tr, many[k], t_rx + offs[k], C).ratio[0], rtol=0, atol=0)
