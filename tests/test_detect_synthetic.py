import numpy as np

from doppler_locate.audio import SpectrogramConfig, compute_spectrogram
from doppler_locate.detect import (
    HarmonicConfig,
    RidgeConfig,
    Track,
    extract_box,
    extract_curves,
    extract_path,
    group_harmonics,
)
from doppler_locate.detect.doppler_model import received_frequency

from .synth import synth_flyover

SR = 8000
TRUTH = {"t0": 45.0, "v": 80.0, "d": 400.0, "f0": 180.0}


def run(seed=0, ridge_cfg=None, **kw):
    _, y = synth_flyover(seed=seed, **{**TRUTH, **kw})
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    z = spec.normalised()
    return spec, z, extract_curves(spec, z, ridge_cfg=ridge_cfg, c=343.0)


def test_recovers_known_flyover_parameters():
    _, _, res = run()
    good = [f for f in res.fits if f.ok]
    assert len(good) == 1, [f.flags for f in res.fits]
    fit = good[0]
    assert {1, 2} <= set(fit.harmonics)  # 3rd harmonic is below the default threshold here
    v = fit.values
    assert abs(v["speed_mps"] - 80.0) < 4.0
    assert abs(v["cpa_distance_m"] - 400.0) < 40.0
    assert abs(v["t_emit_cpa_s"] - 45.0) < 0.5
    assert abs(v["fundamental_hz"] - 180.0) < 1.0
    assert fit.rms_hz < 1.0
    # reported uncertainties are sane: finite, and the truth is within a few sigma
    for name, truth in (("speed_mps", 80.0), ("cpa_distance_m", 400.0), ("fundamental_hz", 180.0)):
        s = fit.sigmas[name]
        assert 0 < s < 0.2 * truth
        assert abs(v[name] - truth) < 4 * s + 1e-9, name


def test_static_hum_is_not_reported_as_a_doppler_curve():
    _, _, res = run()
    assert all(tr.shift_fraction > 0.015 for tr in res.tracks)  # 50/100 Hz hum rejected


def test_closer_pass_gives_smaller_distance():
    _, _, near = run(d=150.0)
    _, _, far = run(d=900.0)
    dn = [f.values["cpa_distance_m"] for f in near.fits if f.ok]
    df = [f.values["cpa_distance_m"] for f in far.fits if f.ok]
    assert dn and df and dn[0] < df[0]


def test_pure_noise_yields_no_curves():
    rng = np.random.default_rng(1)
    y = (0.05 * rng.standard_normal(SR * 60)).astype(np.float32)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    res = extract_curves(spec, c=343.0)
    assert not [f for f in res.fits if f.ok]


def test_unrelated_tones_are_not_grouped():
    t = np.linspace(0, 30, 600)
    a = Track(0, t, 200 * (1 + 0.3 * np.exp(-t / 10)), np.ones_like(t))
    b = Track(1, t, 311 * (1 + 0.1 * np.exp(-t / 3)), np.ones_like(t))  # ratio drifts
    groups = group_harmonics([a, b], HarmonicConfig())
    assert len(groups) == 2


def test_harmonics_with_constant_ratio_are_grouped_and_numbered():
    t = np.linspace(0, 30, 600)
    base = 150 * (1 + 0.3 * np.exp(-t / 10))
    tr = [Track(i, t, base * k, np.ones_like(t)) for i, k in enumerate((2, 3, 4))]
    (g,) = group_harmonics(tr)
    assert sorted(g.harmonics) == [2, 3, 4] or sorted(g.harmonics) == [1, 2, 3] or len(g.tracks) == 3
    ratios = sorted(g.harmonics)
    assert ratios[1] / ratios[0] == 1.5 and ratios[2] / ratios[0] == 2.0


def test_manual_box_and_path_extract_a_faint_curve():
    # curve too faint for per-frame detection (line integration off), found with a manual path
    _, y = synth_flyover(amp=0.006, harmonics=(1,), amps=(1.0,), hum=False, seed=3)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    z = spec.normalised()
    auto = extract_curves(spec, z, ridge_cfg=RidgeConfig(line_s=0.0), c=343.0)
    assert not [f for f in auto.fits if f.ok]
    path = [(5, 235), (35, 228), (45, 200), (55, 150), (85, 146)]
    tr = extract_path(spec, z, path, tol_hz=12.0, track_id=0)
    res = extract_curves(spec, z, c=343.0, manual_tracks=[tr], auto=False)
    (fit,) = res.fits
    assert abs(fit.values["speed_mps"] - 80.0) < 15.0
    # a box around the strong central part follows the true curve closely
    box_tr = extract_box(spec, z, (30, 60, 140, 240), track_id=1)
    truth = received_frequency(box_tr.times, 45.0, 80.0, 400.0, 180.0, 343.0)
    assert box_tr.source == "manual" and len(box_tr.times) > 300
    assert np.median(np.abs(box_tr.freqs - truth)) < 1.0


def test_line_integration_recovers_a_curve_too_faint_for_per_frame_detection():
    # same faint flyover as above: per-frame peaks are too sparse to form ridges, but integrating the
    # image along short sloped lines lifts the tone above the threshold, and the fit is accurate
    _, y = synth_flyover(amp=0.006, harmonics=(1,), amps=(1.0,), hum=False, seed=3)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    res = extract_curves(spec, spec.normalised(), ridge_cfg=RidgeConfig(line_s=1.0), c=343.0)
    good = [f for f in res.fits if f.ok]
    assert len(good) == 1, [f.flags for f in res.fits]
    v = good[0].values
    assert abs(v["speed_mps"] - 80.0) < 4.0 and abs(v["cpa_distance_m"] - 400.0) < 40.0
    assert abs(v["t_emit_cpa_s"] - 45.0) < 0.5 and abs(v["fundamental_hz"] - 180.0) < 1.0
    assert good[0].rms_hz < 1.0


def test_line_integration_is_off_by_default():
    assert RidgeConfig().line_s == 0.0


def test_line_integration_does_not_invent_ridges_in_noise():
    rng = np.random.default_rng(7)
    y = (0.05 * rng.standard_normal(90 * SR)).astype(np.float32)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    assert extract_curves(spec, spec.normalised(), c=343.0, fit_groups=False).tracks == []


def test_ridge_config_threshold_is_respected():
    _, _, loose = run()
    spec, z, _ = run()
    strict = extract_curves(spec, z, ridge_cfg=RidgeConfig(snr_threshold=50.0))
    assert not strict.tracks and len(loose.tracks) > 0


def test_lower_threshold_picks_up_the_faint_third_harmonic():
    _, _, res = run(ridge_cfg=RidgeConfig(snr_threshold=2.5))
    (fit,) = [f for f in res.fits if f.ok]
    assert sorted(set(fit.harmonics)) == [1, 2, 3]
    assert abs(fit.values["speed_mps"] - 80.0) < 4.0


def test_fast_aircraft_fragments_are_merged_into_one_curve():
    """Fast pass: the ridges break at closest approach; they must still yield one curve."""
    _, _, res = run(seed=0, t0=48.9, v=182.4, d=583.0, f0=272.0)
    good = [f for f in res.fits if f.ok]
    assert len(good) == 1, [(f.harmonics, f.flags) for f in res.fits]
    f = good[0]
    for name, truth in (("speed_mps", 182.4), ("cpa_distance_m", 583.0), ("fundamental_hz", 272.0)):
        assert abs(f.values[name] - truth) < 4 * f.sigmas[name] + 1e-9, name
    assert abs(f.values["speed_mps"] - 182.4) / 182.4 < 0.03


def test_one_sided_curve_is_flagged_as_weakly_constrained():
    """Only the part after closest approach is recorded: any fit must say it is weak."""
    _, y = synth_flyover(**{**TRUTH, "noise": 0.08}, seed=10)
    y = y[int(46.0 * SR) :]  # start at ~closest approach (heard at ~46.2 s)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    res = extract_curves(spec, spec.normalised(), c=343.0)
    fits = [f for f in res.fits if np.isfinite(f.values["speed_mps"])]
    for f in fits:  # reporting nothing is also acceptable; reporting a confident fit is not
        assert "one_sided_coverage" in f.flags or "poorly_constrained_speed" in f.flags, f.flags
    assert fits, "expected the detector to attempt a fit when closest approach is in the clip"


def test_peak_location_is_sub_bin_accurate_on_a_chirp():
    """Regression: peaks were once located on the normalised image and snapped ~1 bin off."""
    from doppler_locate.detect.ridges import find_candidates

    rng = np.random.default_rng(0)
    t = np.arange(SR * 60) / SR
    f_start, rate = 300.0, 0.4  # Hz/s
    y = 0.05 * np.sin(2 * np.pi * (f_start * t + 0.5 * rate * t**2)) + 0.04 * rng.standard_normal(len(t))
    spec = compute_spectrogram(y.astype(np.float32), SR, SpectrogramConfig())
    jj, ff, _ = find_candidates(spec, spec.normalised(), RidgeConfig())
    err = ff - (f_start + rate * spec.times[jj])
    near = np.abs(err) < 3.0
    assert near.mean() > 0.95  # almost every frame has a detection on the chirp
    assert np.sqrt(np.mean(err[near] ** 2)) < 0.08  # bin spacing is 0.5 Hz


def test_json_declares_uncertainties_are_statistical_only():
    _, _, res = run()
    d = res.to_dict()
    assert d["curves"] and all(c["uncertainty_kind"] == "statistical_only" for c in d["curves"])


def test_bounded_or_implausible_fits_are_not_usable():
    from doppler_locate.detect.types import CurveFit

    base = {"track_ids": [0], "harmonics": [1], "n_points": 100, "n_inliers": 100, "values": {}, "sigmas": {}, "cov": [],
                "t_heard_cpa_s": 0.0, "t_heard_cpa_sigma_s": 0.0, "rms_hz": 0.2, "speed_of_sound_mps": 343.0}
    assert CurveFit(**base, flags=["poorly_constrained_speed"]).ok  # weak but a real measurement
    for bad in ("speed_at_bound", "distance_at_bound", "implausible_speed", "poor_fit"):
        assert not CurveFit(**base, flags=[bad]).ok, bad
