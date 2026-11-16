import numpy as np

from doppler_locate.output import (
    LIMITATIONS,
    predicted_curves,
    save_match_plot,
    verdict_summary,
    write_map,
)
from doppler_locate.search import Candidate, HeightField, LocateResult

from .search_world import BBOX, DELTA_TRUE, GROUND, LAT0, LON0, T0


def truth_candidate(truth, curves):
    flights = [
        {"curve": cv.label, "icao": tr.icao, "callsign": tr.callsign, "f0_hz": f0, "coverage": 1.0, "explained": True}
        for cv, tr, f0 in zip(curves, truth, (143.0, 227.0, 311.0))
    ]
    c = Candidate(LAT0, LON0, GROUND, 0.1, DELTA_TRUE, flights, 3, 3)
    c.n_flights, c.mass, c.r68_m, c.r95_m, c.score_hz = 3, 0.9, 120.0, 300.0, 0.1
    return c


def test_predicted_curves_reproduce_the_observed_ridges_at_the_true_candidate(world, tmp_path):
    truth, _, curves = world
    cand = truth_candidate(truth, curves)
    matches = predicted_curves(cand, curves, truth, HeightField.constant(GROUND, BBOX), T0)
    assert [m["icao"] for m in matches] == ["aaa111", "bbb222", "ccc333"]
    assert all(m["rms_hz"] < 0.3 and m["coverage"] > 0.99 for m in matches)  # noise was 0.1 Hz
    png = save_match_plot(tmp_path / "m.png", matches, "test")
    assert png.exists() and png.stat().st_size > 10_000
    assert save_match_plot(tmp_path / "none.png", []) is None


def test_map_contains_the_candidate_matched_flights_and_the_honest_banner(world, tmp_path):
    truth, distractors, curves = world
    cand = truth_candidate(truth, curves)
    lat = np.array([LAT0, LAT0 + 0.001])
    res = LocateResult([cand], "likely", ["3 of 3 curves explained"], (lat, np.array([LON0, LON0]), np.array([1.0, 0.5])))
    out = write_map(tmp_path / "map.html", res, truth + distractors, BBOX)
    html = out.read_text()
    assert "leaflet" in html.lower() and "Candidate #1" in html
    assert "AAA111" in html and "BBB222" in html and "CCC333" in html  # matched flights are labelled
    assert "not tested against chance" in html  # the verdict wording is shown
    assert "ADS-B" in html and "Limitations" in html
    assert f"{LAT0:.5f}" in html


def test_no_candidates_still_produces_a_map_that_says_so(world, tmp_path):
    truth, _, _ = world
    e = np.empty(0)
    res = LocateResult([], "no_confident_match", ["no usable Doppler curves"], (e, e, e))
    html = write_map(tmp_path / "none.html", res, truth, BBOX).read_text()
    assert "No confident match" in html and "no usable Doppler curves" in html


def test_verdict_wording_and_limitations():
    assert "chance" in verdict_summary("likely", ["r"]) and "No location is claimed" in verdict_summary("no_confident_match", [])
    joined = " ".join(LIMITATIONS)
    for must in ("ADS-B", "wind", "multipath", "noise", "rough recording time"):
        assert must in joined, must


def test_cli_analyze_prints_verdict_candidates_outputs_and_caveats(world, monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from doppler_locate import analyze as analyze_mod
    from doppler_locate.cli import app

    truth, _, curves = world
    cand = truth_candidate(truth, curves)
    e = np.empty(0)
    res = LocateResult([cand], "likely", ["3 of 3 curves explained"], (e, e, e))
    summary = {"outputs": {"map": str(tmp_path / "map.html"), "match_plot": str(tmp_path / "m.png")}}
    seen = {}

    def fake_analyze(req, out_dir, remote, say):
        seen.update(req=req, remote=remote)
        say("1/4 stub")
        return res, summary

    monkeypatch.setattr(analyze_mod, "analyze", fake_analyze)
    r = CliRunner().invoke(app, ["analyze", "rec.wav", "--time", "2026-11-14T12:00Z", "--bbox", "55.8,-3.6,56.0,-3.2",
                                 "--remote", "vm", "--decoys", "9", "-o", str(tmp_path)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "Likely match" in r.output and f"{LAT0:.5f}" in r.output and "95% within 300 m" in r.output
    assert "map" in r.output and "caveats" in r.output and "ADS-B" in r.output
    assert seen["req"].decoys == 9 and seen["req"].matching == "ridges" and seen["remote"].host == "vm"
