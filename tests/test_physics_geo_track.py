import numpy as np
import pytest
from pyproj import Transformer

from doppler_locate.physics import (
    AircraftTrack,
    ecef_to_enu,
    ecef_to_geodetic,
    enu_basis,
    enu_to_ecef_vector,
    geodetic_to_ecef,
)
from doppler_locate.physics.geo import A, B


def test_known_ecef_points():
    np.testing.assert_allclose(geodetic_to_ecef(0, 0, 0), [A, 0, 0], atol=1e-6)
    np.testing.assert_allclose(geodetic_to_ecef(0, 90, 0), [0, A, 0], atol=1e-6)
    np.testing.assert_allclose(geodetic_to_ecef(90, 0, 0), [0, 0, B], atol=1e-6)
    np.testing.assert_allclose(geodetic_to_ecef(0, 0, 1000.0), [A + 1000, 0, 0], atol=1e-6)


def test_roundtrip_random_points_including_poles():
    rng = np.random.default_rng(0)
    lat = np.concatenate([rng.uniform(-90, 90, 2000), [90.0, -90.0, 0.0]])
    lon = np.concatenate([rng.uniform(-180, 180, 2000), [0.0, 0.0, 180.0]])
    h = np.concatenate([rng.uniform(-200, 20000, 2000), [0.0, 5000.0, 12000.0]])
    lat2, lon2, h2 = ecef_to_geodetic(geodetic_to_ecef(lat, lon, h))
    np.testing.assert_allclose(h2, h, atol=1e-6)
    np.testing.assert_allclose(lat2, lat, atol=1e-9)
    inner = np.abs(lat) < 89.999999
    np.testing.assert_allclose(((lon2 - lon)[inner] + 180) % 360 - 180, 0, atol=1e-9)


def test_matches_pyproj():
    rng = np.random.default_rng(1)
    lat, lon, h = rng.uniform(-80, 80, 500), rng.uniform(-180, 180, 500), rng.uniform(0, 12000, 500)
    x, y, z = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(lon, lat, h)
    np.testing.assert_allclose(geodetic_to_ecef(lat, lon, h), np.stack([x, y, z], -1), atol=1e-6)


def test_enu_basis_is_orthonormal_and_right_handed():
    for lat, lon in [(0, 0), (51.5, -0.1), (-33.9, 151.2), (80, 120)]:
        e, n, u = enu_basis(lat, lon)
        np.testing.assert_allclose(enu_basis(lat, lon) @ enu_basis(lat, lon).T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.cross(e, n), u, atol=1e-12)
        # "up" is the ellipsoid normal: moving along it increases height by exactly that amount
        p1 = geodetic_to_ecef(lat, lon, 0.0) + 10.0 * u
        assert ecef_to_geodetic(p1)[2] == pytest.approx(10.0, abs=1e-6)


def test_enu_vector_rotation_at_equator_prime_meridian():
    np.testing.assert_allclose(enu_to_ecef_vector(0, 0, [1, 0, 0]), [0, 1, 0], atol=1e-12)  # east
    np.testing.assert_allclose(enu_to_ecef_vector(0, 0, [0, 1, 0]), [0, 0, 1], atol=1e-12)  # north
    np.testing.assert_allclose(enu_to_ecef_vector(0, 0, [0, 0, 1]), [1, 0, 0], atol=1e-12)  # up


def test_local_enu_displacements():
    p = geodetic_to_ecef(0.001, 0.0, 0.0)  # 0.001 deg north of the origin
    enu = ecef_to_enu(p, 0.0, 0.0, 0.0)
    assert enu[1] == pytest.approx(110.574, abs=0.01)  # meridian arc at the equator
    assert abs(enu[0]) < 1e-6 and abs(enu[2]) < 1e-3
    q = geodetic_to_ecef(0.0, 0.001, 0.0)
    assert ecef_to_enu(q, 0.0, 0.0, 0.0)[0] == pytest.approx(111.319, abs=0.01)


def test_hermite_is_exact_for_cubic_paths_and_continuous():
    rng = np.random.default_rng(2)
    coef = rng.normal(size=(4, 3)) * np.array([[1e3], [80.0], [0.4], [1e-3]])
    path = lambda t: sum(coef[i] * t[:, None] ** i for i in range(4))
    dpath = lambda t: sum(i * coef[i] * t[:, None] ** (i - 1) for i in range(1, 4))
    ts = np.sort(rng.uniform(0, 120, 9))
    tr = AircraftTrack.from_ecef(ts, path(ts), dpath(ts), max_gap_s=1e9)
    tq = rng.uniform(ts[0], ts[-1], 400)
    p, v, valid = tr.evaluate(tq)
    assert valid.all()
    np.testing.assert_allclose(p, path(tq), rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(v, dpath(tq), rtol=1e-12, atol=1e-8)
    # C1 continuity across every interior node
    eps = 1e-7
    for t_node in ts[1:-1]:
        (pl, vl, _), (pr, vr, _) = tr.evaluate(t_node - eps), tr.evaluate(t_node + eps)
        np.testing.assert_allclose(pl, pr, atol=1e-3)
        np.testing.assert_allclose(vl, vr, atol=1e-3)


def test_gaps_and_range_are_invalid_not_guessed():
    t = np.array([0.0, 5.0, 10.0, 200.0, 205.0])  # 190 s gap
    pos = np.stack([t * 200.0, np.zeros(5), np.zeros(5)], -1) + [7e6, 0, 0]
    tr = AircraftTrack.from_ecef(t, pos, max_gap_s=60.0)
    _, _, ok = tr.evaluate([2.0, 7.0, 100.0, 202.0, -1.0, 300.0])
    assert ok.tolist() == [True, True, False, True, False, False]


def test_duplicate_timestamps_and_unsorted_input_are_handled():
    t = np.array([10.0, 0.0, 5.0, 5.0])
    pos = np.stack([t * 100.0, 0 * t, 0 * t], -1) + [7e6, 0, 0]
    tr = AircraftTrack.from_ecef(t, pos)
    assert tr.t.tolist() == [0.0, 5.0, 10.0]


def test_from_adsb_velocity_directions():
    t = np.array([0.0, 10.0])
    east = AircraftTrack.from_adsb(t, [0, 0], [0, 0], [0, 0], gs_mps=[250, 250], track_deg=[90, 90])
    north = AircraftTrack.from_adsb(t, [0, 0], [0, 0], [0, 0], gs_mps=[250, 250], track_deg=[0, 0])
    climb = AircraftTrack.from_adsb(t, [0, 0], [0, 0], [0, 0], gs_mps=[0, 0], track_deg=[0, 0], vrate_mps=[10, 10])
    np.testing.assert_allclose(east.vel[0], [0, 250, 0], atol=1e-9)
    np.testing.assert_allclose(north.vel[0], [0, 0, 250], atol=1e-9)
    np.testing.assert_allclose(climb.vel[0], [10, 0, 0], atol=1e-9)


def test_missing_adsb_velocity_is_estimated_by_finite_differences():
    t = np.arange(0, 60, 5.0)
    lat = np.full_like(t, 51.0)
    lon = 0.0 + t * 1e-3
    tr = AircraftTrack.from_adsb(t, lat, lon, np.full_like(t, 10000.0))  # no gs/track given
    speed = np.linalg.norm(tr.vel, axis=1)
    assert np.all(np.abs(speed - speed[0]) / speed[0] < 1e-3) and speed[0] > 50
    assert tr.velocity_consistency() < 1e-3
