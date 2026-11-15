"""Synthesise the sound a straight, constant-speed flyover would produce."""

from __future__ import annotations

import numpy as np

from doppler_locate.detect.doppler_model import emission_time


def synth_flyover(
    duration=90.0, sr=8000, t0=45.0, v=80.0, d=400.0, f0=180.0, c=343.0,
    harmonics=(1, 2, 3), amps=(1.0, 0.6, 0.3), amp=0.03, noise=0.04, hum=True, seed=0,
):  # fmt: skip
    """Received waveform: phase = 2 pi k f0 t_e(t_rx) (exact), amplitude ~ 1/range."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    te = emission_time(t, t0, v, d, c)
    rng_m = c * (t - te)
    y = np.zeros_like(t)
    for k, a in zip(harmonics, amps):
        y += a * amp * (d / rng_m) * np.sin(2 * np.pi * k * f0 * te)
    y += noise * rng.standard_normal(len(t)) * (1 + 0.5 * np.sin(t / 7))
    if hum:
        y += 0.05 * np.sin(2 * np.pi * 50 * t) + 0.03 * np.sin(2 * np.pi * 100 * t)
    return t, y.astype(np.float32)
