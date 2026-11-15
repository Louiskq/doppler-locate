import numpy as np
import pytest

from doppler_locate.physics import AircraftTrack, geodetic_to_ecef
from doppler_locate.search import Grid, HeightField, TrackGeometry, observer_positions


def test_grid_spacing_and_extent():
    g = Grid.from_bbox((55.0, -4.0, 56.0, -3.0), 1000.0)
    assert g.spacing_m == pytest.approx(1000.0, rel=0.01)
    assert g.lat[0] == 55.0 and g.lat[-1] <= 56.0 and g.lon[-1] <= -3.0
    la, lo = g.mesh()
    assert la.shape == lo.shape == (g.shape[0] * g.shape[1],)


def test_height_field_bilinear_is_exact_for_a_plane_and_clamps(tmp_path):
    lat, lon = np.linspace(55, 56, 11), np.linspace(-4, -3, 21)
    plane = lambda a, b: 100.0 + 400.0 * (a - 55) - 250.0 * (b + 4)
    hf = HeightField(lat, lon, plane(*np.meshgrid(lat, lon, indexing="ij")))
    rng = np.random.default_rng(0)
    qa, qb = rng.uniform(55, 56, 200), rng.uniform(-4, -3, 200)
    np.testing.assert_allclose(hf.at(qa, qb), plane(qa, qb), atol=1e-9)
    assert hf.at(54.0, -3.5) == pytest.approx(plane(55.0, -3.5))  # clamped at the edge
    hf.save(tmp_path / "h.npz")
    np.testing.assert_allclose(HeightField.load(tmp_path / "h.npz").at(qa, qb), plane(qa, qb), atol=1e-3)
    assert hf.covers((55.1, -3.9, 55.9, -3.1)) and not hf.covers((54, -4, 56, -3))


def test_closest_approach_matches_analytic_straight_line():
    obs = np.array([7.0e6, 1.0e6, 2.0e6])
    v, d, t0 = 90.0, 600.0, 1000.0
    t = np.arange(0, 2000, 10.0)
    pos = obs + np.array([0, 0, d]) + np.outer(v * (t - t0), [0, 1.0, 0])
    tr = AircraftTrack.from_ecef(t, pos, np.tile([0, v, 0.0], (len(t), 1)), max_gap_s=1e9)
    geo = TrackGeometry(tr)
    offsets = np.array([[0, 0, 0], [0, 0, 300.0], [250.0, 0, 0], [0, 5000.0, 0]])
    dist, tc, spd = geo.closest_approach(obs + offsets)
    np.testing.assert_allclose(dist, [600.0, 300.0, np.hypot(600, 250), 600.0], rtol=1e-6)
    np.testing.assert_allclose(tc, [t0, t0, t0, t0 + 5000.0 / v], atol=1e-6)
    np.testing.assert_allclose(spd, v, rtol=1e-9)


def test_closest_approach_bbox_prefilter_and_gaps():
    obs = np.array([7.0e6, 0.0, 0.0])
    t = np.array([0.0, 10, 20, 400, 410])
    pos = obs + np.stack([0 * t, 100.0 * t, 500.0 + 0 * t], -1)
    tr = AircraftTrack.from_ecef(t, pos, np.tile([0, 100.0, 0], (5, 1)), max_gap_s=60)
    geo = TrackGeometry(tr)
    far = obs + [0, 0, 1e6]
    assert np.isnan(geo.closest_approach(far, dmax=1000.0)[0][0])  # outside bbox + dmax: skipped
    near_gap = obs + [0, 20000.0, 0]  # closest approach would be inside the unusable gap
    d, _tc, _ = geo.closest_approach(near_gap)
    assert d[0] > 400  # not the interpolated-through-the-gap value (~500 m)


def test_observer_positions_use_height_field_plus_ear_height():
    hf = HeightField.constant(120.0, (55, -4, 56, -3))
    p = observer_positions(55.5, -3.5, hf, ear_height_m=1.5)
    np.testing.assert_allclose(p, geodetic_to_ecef(55.5, -3.5, 121.5))
