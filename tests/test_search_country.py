import json

import numpy as np
import pytest

from doppler_locate.search import CountryLocator, HeightField, SearchConfig, TileConfig, make_tiles

from .search_world import DELTA_TRUE, GROUND, LAT0, LON0, T0, W, make_flight, metres

REGION = (55.0, -5.0, 56.8, -1.8)  # about 200 x 190 km around the listener


def locator(tracks, tmp_path=None, **kw):
    cp = tmp_path / "cp.jsonl" if tmp_path else None
    return CountryLocator(tracks, REGION, HeightField.constant(GROUND, REGION), SearchConfig(),
                          TileConfig(tile_km=80.0, overlap_km=12.0, **kw), checkpoint=cp)  # fmt: skip


def test_tiles_cover_the_region_without_gaps_and_stay_inside_it():
    s, w, n, e = REGION
    tiles = make_tiles(REGION, 80.0, 12.0)
    assert len(tiles) >= 6
    for t in tiles:
        assert s <= t.search[0] <= t.core[0] and t.core[2] <= t.search[2] <= n
        assert w <= t.search[1] <= t.core[1] and t.core[3] <= t.search[3] <= e
    # every point of a fine lattice lies in some tile core
    for lat in np.linspace(s, n, 25):
        for lon in np.linspace(w, e, 25):
            assert any(t.core[0] <= lat <= t.core[2] and t.core[1] <= lon <= t.core[3] for t in tiles)


def test_height_subset_covers_and_agrees_with_the_parent():
    rng = np.random.default_rng(0)
    lat, lon = np.linspace(50, 56, 61), np.linspace(-8, 0, 81)
    hf = HeightField(lat, lon, rng.uniform(0, 300, (61, 81)))
    box = (52.13, -5.07, 53.4, -3.3)
    sub = hf.subset(box)
    assert sub.covers(box) and sub.h.size < hf.h.size
    la, lo = np.array([52.5, 53.0, 53.3]), np.array([-4.8, -4.0, -3.4])
    assert np.allclose(sub.at(la, lo), hf.at(la, lo))
    with pytest.raises(ValueError):
        hf.subset((40, -5, 41, -4))


def test_pruning_keeps_nearby_aircraft_and_drops_distant_ones(world):
    truth, distractors, curves = world
    far = make_flight("far001", 90, 150_000, 900, 90, T0 + DELTA_TRUE + 70)  # ~150 km north of the listener
    loc = locator(truth + [far])
    home = next(t for t in loc.tiles if t.core[0] <= LAT0 <= t.core[2] and t.core[1] <= LON0 <= t.core[3])
    ids = [loc.tracks[i].icao for i in loc.relevant_tracks(home, curves, T0, W)]
    assert {"aaa111", "bbb222", "ccc333"} <= set(ids) and "far001" not in ids
    # aircraft that flew at the wrong time are dropped too
    late = make_flight("late01", 90, 2500, 700, 80, T0 + DELTA_TRUE + 40 + 3 * 3600)
    loc2 = locator([late])
    assert loc2.relevant_tracks(home, curves, T0, W) == []


def test_tiled_search_finds_the_listener_and_resumes_from_its_checkpoint(world, tmp_path, monkeypatch):
    truth, distractors, curves = world
    loc = locator(truth + distractors, tmp_path)
    res = loc.locate(curves, T0, W)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 200.0, (best.lat, best.lon)
    assert best.delta_s == pytest.approx(DELTA_TRUE, abs=0.5)
    assert res.verdict == "likely", (res.verdict, res.reasons)
    assert res.stats["region_tiles"] == len(loc.tiles) and res.stats["tiles_with_a_plausible_match"] >= 1
    lines = [json.loads(x) for x in (tmp_path / "cp.jsonl").read_text().splitlines()]
    assert len(lines) == len(loc.tiles)

    # a second run must not repeat the scan: forbid unrefined tile searches
    again = locator(truth + distractors, tmp_path)
    orig = again._tile_search

    def guard(tile, curves, T0, W, refine):
        assert refine, "a scanned tile was searched again instead of being read from the checkpoint"
        return orig(tile, curves, T0, W, refine)

    monkeypatch.setattr(again, "_tile_search", guard)
    res2 = again.locate(curves, T0, W)
    assert res2.candidates[0].lat == pytest.approx(best.lat, abs=1e-3)


def test_a_changed_problem_does_not_reuse_a_stale_checkpoint(world, tmp_path):
    truth, distractors, curves = world
    a = locator(truth + distractors, tmp_path)
    b = locator(truth + distractors, tmp_path)
    assert a.signature(curves, T0, W) == b.signature(curves, T0, W)
    assert a.signature(curves, T0 + 5.0, W) != a.signature(curves, T0, W)
    assert a.signature(curves[:2], T0, W) != a.signature(curves, T0, W)


def test_region_wide_chance_test_declines_when_the_true_flights_are_missing(world):
    _, distractors, curves = world
    rng = np.random.default_rng(11)  # traffic at other times, so the shifted-clock decoys have something to match
    filler = [make_flight(f"fil{i:03d}", float(rng.uniform(0, 360)), float(rng.choice([-1, 1]) * rng.uniform(1500, 7000)),
                          float(rng.uniform(400, 1500)), float(rng.uniform(60, 120)), T0 + float(rng.uniform(-1800, 2000)))
              for i in range(40)]  # fmt: skip
    res = locator(distractors + filler).locate(curves, T0, W, decoys=9)
    assert res.verdict == "no_confident_match", (res.verdict, res.reasons)
    assert res.decoy_p is not None and res.decoy_p > 0.1


def test_a_second_equally_good_region_makes_the_answer_ambiguous(world):
    """The same three flights, copied 60 km east: the data fit two places equally well."""
    truth, _, curves = world
    shift_deg = 60_000.0 / 62_700.0  # ~60 km of longitude at 55.9 N
    twins = []
    for tr in truth:
        from doppler_locate.physics import AircraftTrack
        from doppler_locate.physics.geo import ecef_to_geodetic

        la, lo, h = ecef_to_geodetic(tr.pos)
        twins.append(AircraftTrack.from_adsb(tr.t, la, lo + shift_deg, h, gs_mps=np.linalg.norm(tr.vel, axis=1),
                                             track_deg=_bearing(tr), icao="x" + tr.icao[1:], callsign="X" + tr.icao.upper()[1:]))  # fmt: skip
    res = locator(truth + twins, top_tiles=6).locate(curves, T0, W)
    assert res.verdict != "likely", (res.verdict, res.reasons)
    assert res.stats["rival_regions"], res.stats
    assert any("other region" in r for r in res.reasons)


def _bearing(tr):
    from doppler_locate.physics.geo import ecef_to_enu

    la, lo, h = __import__("doppler_locate.physics.geo", fromlist=["ecef_to_geodetic"]).ecef_to_geodetic(tr.pos[0])
    v = tr.vel[0]
    enu = ecef_to_enu(tr.pos[0] + v, float(la), float(lo), float(h))
    brg = float(np.degrees(np.arctan2(enu[0], enu[1])) % 360)
    return np.full(tr.n, brg)
