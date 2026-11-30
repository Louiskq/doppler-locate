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
    assert res.verdict == "likely", (res.verdict, res.reasons, [(c.rms_hz, c.mass) for c in res.candidates])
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


def test_posterior_mass_is_not_inflated_when_only_some_modes_are_reported(world):
    truth, _distractors, curves = world
    # two near-equal modes (the two sides of the track), but only one may be reported: its mass must
    # stay its share of the whole posterior, not be renormalised to 100 % over the reported modes
    res = make_locator([truth[0]], n_candidates=1).search([curves[0]], T0 + DELTA_TRUE, 3.0)
    assert len(res.candidates) == 1
    assert 0.25 < res.candidates[0].mass < 0.75, res.candidates[0].mass


def test_no_confident_match_when_the_true_flights_are_not_in_the_data(world):
    _, distractors, curves = world
    res = make_locator(distractors).locate(curves, T0, W, decoys=5)
    # a chance match may fit well, but shifted-clock decoys then fit just as well: it is not claimed
    assert res.verdict == "no_confident_match", (res.verdict, res.reasons)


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
    assert res.verdict == "likely" and any("weak" in r for r in res.reasons)  # honest about few decoys


def test_a_real_score_only_a_few_percent_better_than_every_decoy_is_a_tie():
    """Regression (Livermore N748SP): real 0.83 Hz against 9 decoys at 0.86-0.89 Hz passed at p = 0.10 and
    was reported `confident` with the wrong flights; scores that close are a tie, not a win."""
    from doppler_locate.search.locate import LocateResult, apply_chance_test

    e = np.empty(0)
    tie = LocateResult([], "likely", [], (e, e, e), {})
    apply_chance_test(tie, 0.8281, [144.0 * i for i in range(1, 10)], [0.8594, 0.8697, 0.865, 0.8633, 0.8581, 0.8618, 0.8683, 0.88, 0.8909])
    assert tie.decoy_p == 1.0 and tie.verdict == "no_confident_match", (tie.decoy_p, tie.verdict)
    win = LocateResult([], "likely", [], (e, e, e), {})
    apply_chance_test(win, 0.30, [144.0 * i for i in range(1, 10)], [0.9 + 0.1 * i for i in range(9)])
    assert win.decoy_p == pytest.approx(0.1) and win.verdict == "confident"


def test_decoy_shifts_skip_windows_without_traffic(world):
    truth, _, _ = world
    loc = make_locator(truth)
    far = loc.decoy_shifts(T0, W, 3)
    assert all(abs(x) <= 2 * 3600 for x in far)  # only shifts where tracks exist
    empty = Locator([make_flight("zzz", 90, 2000, 500, 80, T0 + 10 * 3600)], BBOX, HeightField.constant(GROUND, BBOX), SearchConfig())
    assert empty.decoy_shifts(T0, W, 3) == []  # no traffic near T0: no fair decoys


def test_unreliable_timing_ridges_are_found_by_the_wide_clock_search(world):
    """Recede-tail ridges give closest-approach hints that can be a minute or more off; the search must
    not trust them: it locates on the coarse grid over a wide clock range, then refines."""
    from doppler_locate.search import ObservedCurve

    truth, distractors, curves = world
    weak = [
        ObservedCurve(cv.t, cv.f, cv.k, t_emit_cpa=cv.t_emit_cpa + bias, speed=1.0, distance=1.0,
                      flags=("poor_fit", "poorly_constrained_speed", "poorly_constrained_distance"),
                      label=cv.label, time_sigma_s=150.0)
        for cv, bias in zip(curves, (66.0, -40.0, 90.0))
    ]  # fmt: skip
    small = (55.84, -3.50, 55.96, -3.30)  # a smaller area and fewer distractors keep this test affordable
    loc = Locator(truth + distractors[:3], small, HeightField.constant(GROUND, small), SearchConfig())
    res = loc.search(weak, T0, W)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 200.0, (metres(best.lat, best.lon), res.verdict, res.reasons)
    assert best.delta_s == pytest.approx(DELTA_TRUE, abs=1.0)
    assert best.n_flights == 3 and res.stats["wide_seeds"] > 0


def test_two_simultaneous_harmonics_are_one_source_not_two(world):
    truth, _, curves = world
    c = curves[0]
    harmonic_2 = type(c)(c.t, c.f * 2.0, c.k, c.t_emit_cpa, c.speed, c.distance, c.flags, "A2")
    res = make_locator([truth[0]]).search([c, harmonic_2], T0 + DELTA_TRUE, 3.0)
    best = res.candidates[0]
    assert res.stats["sources"] == 1 and best.n_sources == 1
    # they share a flight by construction, so that is no evidence against chance: like one curve
    assert best.n_flights == 1 and not best.harmonic_pair
    assert res.verdict == "ambiguous"  # one aircraft alone cannot pin a position


def test_a_single_flight_matched_by_harmonics_heard_at_different_times_is_not_dismissed_as_chance(world):
    truth, _, curves = world
    c = curves[0]
    mid = 0.5 * (c.t.min() + c.t.max())
    a, b = c.t < mid - 1.0, c.t > mid + 1.0  # no overlap: two independent families
    first = type(c)(c.t[a], c.f[a], c.k[a], c.t_emit_cpa, c.speed, c.distance, c.flags, "A1")
    second = type(c)(c.t[b], 2.0 * c.f[b], c.k[b], c.t_emit_cpa, c.speed, c.distance, c.flags, "A2")
    res = make_locator([truth[0]]).search([first, second], T0 + DELTA_TRUE, 3.0)
    best = res.candidates[0]
    assert res.stats["sources"] == 2
    assert best.n_flights == 1 and best.harmonic_pair  # agreed on a flight independently, h ratio 2
    assert res.verdict == "ambiguous"


def test_harmonic_families_link_harmonics_but_not_other_aircraft_or_flat_tones(world):
    from doppler_locate.search import ObservedCurve
    from doppler_locate.search.locate import harmonic_families

    _, _, curves = world
    c = curves[0]
    h = [type(c)(c.t, c.f * m, c.k, c.t_emit_cpa, c.speed, c.distance, c.flags, f"h{m}") for m in (2.0, 3.0)]
    other = curves[1]  # another aircraft, overlapping in time
    t = np.arange(c.t.min(), c.t.max(), 0.1)
    flat = [ObservedCurve(t, np.full(len(t), f), np.ones(len(t)), 0.0, 1.0, 1.0) for f in (200.0, 300.0)]
    fam = harmonic_families([c, *h, other, *flat])
    assert fam[0] == fam[1] == fam[2]
    assert len({fam[0], fam[3], fam[4], fam[5]}) == 4  # other aircraft and the flat 2:3 tones stay apart


def test_curves_of_one_source_are_never_split_across_flights(world):
    # the Livermore N748SP failure: four harmonics of one aircraft were each matched to a different flight.
    # Declaring two different aircraft's curves one source must force them onto one flight (or leave one
    # unexplained); undeclared, they match their two flights.
    truth, distractors, curves = world
    two = curves[:2]
    free = make_locator(truth + distractors).search(two, T0, W)
    assert free.candidates[0].n_flights == 2
    tied = make_locator(truth + distractors).search(two, T0, W, families=[0, 0])
    assert tied.stats["sources"] == 1
    for cand in tied.candidates:
        used = {f["icao"] for f in cand.flights if f["explained"]}
        assert len(used) <= 1, used

def test_a_poorly_fitting_curve_is_not_counted_as_a_matched_flight(world):
    """Regression (seen on real data): a 2.7 Hz match of a short ridge to a far jet counted as a second
    flight and lifted the verdict; only curves that fit well may count."""
    truth, _, curves = world
    loc = make_locator(truth)
    a_good, a_ok, a_bad = 0, 1, 2
    chis = np.array([len(curves[0].t) * 0.3**2, len(curves[1].t) * 0.3**2, len(curves[2].t) * 2.7**2])
    cand = loc._candidate(curves, [a_good, a_ok, a_bad], LAT0, LON0, DELTA_TRUE, chis, np.array([143.0, 227.0, 311.0]), np.array([len(c.t) for c in curves]))
    assert cand.n_explained == 3 and cand.n_good == 2 and cand.n_flights == 2
    assert [f["good"] for f in cand.flights] == [True, True, False]
    one_good = loc._candidate(curves, [a_good, a_ok, a_bad], LAT0, LON0, DELTA_TRUE, np.array([len(curves[0].t) * 0.3**2, len(curves[1].t) * 3.0**2, len(curves[2].t) * 2.7**2]), np.array([143.0, 227.0, 311.0]), np.array([len(c.t) for c in curves]))
    assert one_good.n_flights == 1 and one_good.n_good == 1  # only one aircraft fits well


def test_fitted_clock_offset_stays_inside_the_stated_time_window(world):
    # the real offset is +12 s; with the clock trusted to only +/-5 s (+6 s slack) no candidate may need more
    truth, distractors, curves = world
    loc = make_locator(truth + distractors)
    res = loc.search(curves, T0, 5.0)
    lim = 5.0 + loc.cfg.clock_slack_s
    assert all(abs(c.delta_s) <= lim + 1e-6 for c in res.candidates), [c.delta_s for c in res.candidates]
    # ... and the same data with an honest window finds the true offset (existing test), so the limit is what bites
    assert not res.candidates or res.candidates[0].delta_s != pytest.approx(DELTA_TRUE, abs=0.5)
