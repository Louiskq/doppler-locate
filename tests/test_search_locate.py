import math

import numpy as np
import pytest

from doppler_locate.search import HeightField, Locator, SearchConfig

from .search_world import (
    BBOX,
    DELTA_TRUE,
    GROUND,
    KX,
    KY,
    LAT0,
    LON0,
    T0,
    W,
    make_flight,
    make_locator,
    metres,
)  # fmt: skip


def test_three_flyovers_localise_the_listener_and_the_clock_offset(world):
    truth, distractors, curves = world
    res = make_locator(truth + distractors).search(curves, T0, W)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 150.0, (best.lat, best.lon, metres(best.lat, best.lon))
    assert best.delta_s == pytest.approx(DELTA_TRUE, abs=0.5)
    assert sorted(f["icao"] for f in best.flights) == ["aaa111", "bbb222", "ccc333"]
    assert best.rms_hz < 0.3 and best.refined
    assert res.verdict == "confident", (res.verdict, res.reasons, [(c.rms_hz, c.mass) for c in res.candidates])
    assert best.mass > 0.6 and best.r95_m < 1500
    # the coarse pass must discard most of the area, not scan everything
    assert res.stats["fine_nodes"] < 0.5 * (BBOX[2] - BBOX[0]) * (BBOX[3] - BBOX[1]) / (200 / 111200) ** 2 / 0.66 * 1.0


def test_single_curve_is_honestly_ambiguous_between_the_two_sides_of_the_track(world):
    truth, _distractors, curves = world
    # a tight clock constraint (+/-3 s around the truth) pins the position along the track
    res = make_locator([truth[0]]).search([curves[0]], T0 + DELTA_TRUE, 3.0)
    assert len(res.candidates) >= 2
    mirror = (LAT0 + 2 * 2500 / KY, LON0)  # the aircraft is 2.5 km north: the mirror image is 5 km north
    near_true = [c for c in res.candidates if metres(c.lat, c.lon) < 450]
    near_mirror = [c for c in res.candidates if math.hypot((c.lon - mirror[1]) * KX, (c.lat - mirror[0]) * KY) < 450]
    assert near_true and near_mirror
    assert res.verdict == "ambiguous", (res.verdict, res.reasons)
    assert 0.25 < near_true[0].mass < 0.75


def test_no_confident_match_when_the_true_flights_are_not_in_the_data(world):
    _, distractors, curves = world
    res = make_locator(distractors).search(curves, T0, W)
    assert res.verdict == "no_confident_match", (res.verdict, res.reasons)
    assert not res.candidates or res.candidates[0].rms_hz > 3.0 or res.candidates[0].mass < 0.6


def test_gating_removes_flights_with_the_wrong_closest_approach_time(world):
    _truth, _, curves = world
    late = make_flight("late01", 90, 2500, 700, 80, T0 + DELTA_TRUE + 40 + 900)  # same geometry, 15 min later
    res = make_locator([late]).search([curves[0]], T0, W)
    assert res.verdict == "no_confident_match" and res.stats["coarse_survivors"] == 0


def test_requires_at_least_one_curve(world):
    truth, _, _ = world
    with pytest.raises(ValueError):
        make_locator(truth).search([], T0, W)


def test_height_field_must_cover_the_bbox(world):
    truth, _, _ = world
    with pytest.raises(ValueError):
        small = HeightField(np.array([55.9, 55.95]), np.array([-3.5, -3.4]), np.full((2, 2), GROUND))
        Locator(truth, BBOX, small, SearchConfig())


def test_decoy_test_gives_a_small_p_value_for_a_real_match(world):
    truth, distractors, curves = world
    loc = make_locator(truth + distractors)
    res = loc.locate(curves, T0, W, decoys=5)
    assert res.stats["decoy_shifts_s"], "expected shifted windows with comparable traffic"
    real = res.stats["best_grid_rms_hz"]
    assert all(b > 3 * real for b in res.stats["decoy_best_rms_hz"])  # chance matches are far worse
    assert res.decoy_p == pytest.approx(1 / (len(res.stats["decoy_shifts_s"]) + 1))  # best possible p
    assert res.verdict == "confident" and any("weak" in r for r in res.reasons)  # honest about few decoys


def test_decoy_shifts_skip_windows_without_traffic(world):
    truth, _, _ = world
    loc = make_locator(truth)
    far = loc.decoy_shifts(T0, W, 3)
    assert all(abs(x) <= 2 * 3600 for x in far)  # only shifts where tracks exist
    empty = Locator([make_flight("zzz", 90, 2000, 500, 80, T0 + 10 * 3600)], BBOX, HeightField.constant(GROUND, BBOX), SearchConfig())
    assert empty.decoy_shifts(T0, W, 3) == []  # no traffic near T0: no fair decoys
