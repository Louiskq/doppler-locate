"""Per-candidate nuisance parameters: source frequency f0 and recording clock offset."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .doppler import predict_ratio
from .track import AircraftTrack


class NuisanceFit(NamedTuple):
    f0_hz: float  # fundamental (harmonic number 1) source frequency
    offset_s: float  # add to recording time to get ADS-B time
    rms_hz: float
    n_used: int


def _solve_f0(ratio, k, f_obs, w):
    """Closed-form weighted least squares for f0 in f_obs ~ k * f0 * ratio."""
    a = k * ratio
    return float(np.sum(w * a * f_obs) / np.sum(w * a * a))


def fit_f0_and_offset(
    track: AircraftTrack,
    observer_ecef,
    t_obs,
    f_obs,
    harmonics,
    c: float = 343.0,
    wind=(0.0, 0.0, 0.0),
    offset_range_s: float = 5.0,
    step_s: float = 0.05,
    sigma_hz=None,
    min_points: int = 10,
) -> NuisanceFit | None:
    """Fit f0 (closed form) and the clock offset (1-D grid + parabolic refinement).

    Observed curve points (t_obs, f_obs) with integer harmonic numbers `harmonics` are compared
    to the model at time t_obs + offset. Returns None if too few points fall on the track.
    """
    t_obs, f_obs = np.asarray(t_obs, float), np.asarray(f_obs, float)
    k = np.asarray(harmonics, float)
    wts = np.ones_like(f_obs) if sigma_hz is None else 1.0 / np.asarray(sigma_hz, float) ** 2

    def evaluate(offset: float):
        ratio = predict_ratio(track, observer_ecef, t_obs + offset, c, wind).ratio[0]
        ok = np.isfinite(ratio)
        if ok.sum() < min_points:
            return None
        f0 = _solve_f0(ratio[ok], k[ok], f_obs[ok], wts[ok])
        res = f_obs[ok] - k[ok] * f0 * ratio[ok]
        return float(np.sqrt(np.sum(wts[ok] * res**2) / np.sum(wts[ok]))), f0, int(ok.sum())

    grid = np.arange(-offset_range_s, offset_range_s + 0.5 * step_s, step_s)
    scores = [evaluate(o) for o in grid]
    valid = [i for i, s in enumerate(scores) if s is not None]
    if not valid:
        return None
    best = min(valid, key=lambda i: scores[i][0])
    offset = float(grid[best])
    if 0 < best < len(grid) - 1 and scores[best - 1] is not None and scores[best + 1] is not None:
        y0, y1, y2 = scores[best - 1][0], scores[best][0], scores[best + 1][0]
        denom = y0 - 2 * y1 + y2
        if denom > 0:
            offset += float(np.clip(0.5 * (y0 - y2) / denom, -1, 1) * step_s)
    final = evaluate(offset)
    if final is None:
        return None
    rms, f0, n_used = final
    return NuisanceFit(f0, offset, rms, n_used)
