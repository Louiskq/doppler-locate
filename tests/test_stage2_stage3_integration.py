"""Audio synthesised from the Stage 3 forward model must be decoded correctly by Stage 2,
and the Stage 2 curve points must score best at the true observer under Stage 3."""

import numpy as np

from doppler_locate.audio import SpectrogramConfig, compute_spectrogram
from doppler_locate.detect import extract_curves
from doppler_locate.physics import AircraftTrack, fit_f0_and_offset, predict_ratio

C = 343.0
SR = 8000
V, D, T0, F0 = 85.0, 450.0, 45.0, 175.0


def scenario():
    obs = np.array([7.0e6, 1.0e6, 2.0e6])
    t = np.arange(-1500.0, 1500.0, 10.0)
    pos = obs + np.array([0, 0, D]) + np.outer(V * (t - T0), [0.0, 1.0, 0.0])
    track = AircraftTrack.from_ecef(t, pos, np.tile([0, V, 0.0], (len(t), 1)), max_gap_s=1e9)
    return obs, track


def synthesise(obs, track, seed=0, noise=0.04):
    rng = np.random.default_rng(seed)
    t_rx = np.arange(90 * SR) / SR
    res = predict_ratio(track, obs, t_rx, C)
    rng_m = C * (t_rx - res.t_emit[0])  # range at emission -> 1/r amplitude
    y = sum(a * 0.03 * (D / rng_m) * np.sin(2 * np.pi * k * F0 * res.t_emit[0]) for k, a in ((1, 1.0), (2, 0.6)))
    y = y + noise * rng.standard_normal(len(t_rx)) + 0.05 * np.sin(2 * np.pi * 50 * t_rx)
    return y.astype(np.float32)


def test_stage2_decodes_stage3_audio_and_stage3_scores_the_true_location_best():
    obs, track = scenario()
    spec = compute_spectrogram(synthesise(obs, track), SR, SpectrogramConfig())
    res = extract_curves(spec, c=C)
    (fit,) = [f for f in res.fits if f.ok]
    v = fit.values
    assert abs(v["speed_mps"] - V) / V < 0.03
    assert abs(v["cpa_distance_m"] - D) / D < 0.05
    assert abs(v["t_emit_cpa_s"] - T0) < 0.3

    group = res.groups[res.fits.index(fit)]
    t_obs, f_obs, k = group.stacked()
    good = fit_f0_and_offset(track, obs, t_obs, f_obs, k, C, offset_range_s=3.0)
    assert good is not None
    assert abs(good.offset_s) < 0.05  # the audio clock was exact
    assert abs(good.f0_hz - F0) < 0.5
    assert good.rms_hz < 0.8

    # moving the listener 300 m sideways (still a plausible curve) must worsen the fit clearly
    for shift in ([0, 0, 300.0], [0, 0, -300.0], [300.0, 0, 0]):
        other = fit_f0_and_offset(track, obs + np.array(shift), t_obs, f_obs, k, C, offset_range_s=3.0)
        assert other is None or other.rms_hz > 3 * good.rms_hz, (shift, other)
