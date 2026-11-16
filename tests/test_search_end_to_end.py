"""Audio -> Stage 2 curves -> Stage 5 location, on synthetic flyovers with distractor flights."""

import numpy as np

from doppler_locate.audio import SpectrogramConfig, compute_spectrogram
from doppler_locate.detect import extract_curves
from doppler_locate.physics import predict_ratio
from doppler_locate.search import curves_from_extraction

from .search_world import BBOX, DELTA_TRUE, T0, C, W, make_locator, metres, true_observer  # noqa: F401

SR = 8000


def synthesise(truth, f0s, duration=160.0, seed=0):
    rng = np.random.default_rng(seed)
    t_audio = np.arange(int(duration * SR)) / SR
    t_start = T0 + DELTA_TRUE
    obs = true_observer()
    y = 0.04 * rng.standard_normal(len(t_audio))
    for tr, f0 in zip(truth, f0s):
        res = predict_ratio(tr, obs, t_audio + t_start, C)
        te = res.t_emit[0] - t_start
        rng_m = C * (t_audio - te)
        ok = np.isfinite(te)
        for k, a in ((1, 1.0), (2, 0.6), (3, 0.35)):
            y[ok] += a * 0.25 * (1000.0 / rng_m[ok]) * np.sin(2 * np.pi * k * f0 * te[ok])
    return y.astype(np.float32)


def test_audio_to_location_with_three_flyovers(world):
    truth, distractors, _ = world
    audio = synthesise(truth, (143.0, 237.0, 331.0))
    spec = compute_spectrogram(audio, SR, SpectrogramConfig())
    extraction = extract_curves(spec, c=C)
    curves = curves_from_extraction(extraction)
    assert len(curves) >= 3, [(f.flags, f.ok) for f in extraction.fits]

    loc = make_locator(truth + distractors)
    res = loc.search(curves, T0, W)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 400.0, (metres(best.lat, best.lon), res.reasons)
    assert abs(best.delta_s - DELTA_TRUE) < 2.0
    assert {"aaa111", "bbb222", "ccc333"} <= {f["icao"] for f in best.flights}
    assert res.verdict in ("confident", "likely", "ambiguous")
    assert best.rms_hz < 2.0


def crowd_audio(world):
    """3 flyovers of interest plus the 8 other flights, all audible at once (a crowded scene)."""
    truth, distractors, _ = world
    rng = np.random.default_rng(21)
    f0s = [143.0, 237.0, 331.0] + [float(x) for x in rng.uniform(95, 360, len(distractors))]
    return synthesise(truth + distractors, f0s, seed=5)


def test_ridge_matching_localises_in_a_crowded_scene(world):
    from doppler_locate.detect import FitConfig
    from doppler_locate.search import curves_from_ridges

    truth, distractors, _ = world
    spec = compute_spectrogram(crowd_audio(world), SR, SpectrogramConfig())
    extraction = extract_curves(spec, c=C, fit_groups=False)
    hop = float(spec.times[1] - spec.times[0])
    curves = curves_from_ridges(
        extraction.tracks, FitConfig(c=C, corr_factor=spec.config.win_s / hop, df_hz=float(spec.freqs[1] - spec.freqs[0]))
    )
    assert len(extraction.tracks) > 12  # genuinely crowded: many overlapping ridges
    res = make_locator(truth + distractors).search(curves, T0, W)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 400.0, (metres(best.lat, best.lon), res.verdict, res.reasons)
    assert best.n_flights >= 2 and abs(best.delta_s - DELTA_TRUE) < 3.0
    assert res.verdict in ("confident", "likely", "ambiguous")
