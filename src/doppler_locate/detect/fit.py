"""Fit the straight-flyover Doppler model to a harmonic group, with uncertainties."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .doppler_model import received_frequency
from .types import CurveFit, HarmonicGroup

PARAMS = ("t_emit_cpa_s", "speed_mps", "cpa_distance_m", "fundamental_hz")


@dataclass(frozen=True)
class FitConfig:
    c: float = 343.0  # speed of sound (m/s)
    corr_factor: float = 1.0  # variance inflation for correlated (overlapping-window) samples
    df_hz: float = 0.5  # spectrogram bin spacing, sets the expected noise floor
    min_points: int = 15
    d_bounds: tuple[float, float] = (2.0, 30000.0)
    v_min: float = 5.0
    v_max_mach: float = 0.98
    min_plausible_speed: float = 15.0  # slower than this is a drifting static tone, not an aircraft


def _model(x: np.ndarray, t: np.ndarray, k: np.ndarray, c: float) -> np.ndarray:
    t0, v, d, f0 = x
    return k * received_frequency(t, t0, v, d, f0, c)


def _initial_guess(t: np.ndarray, h: np.ndarray, c: float) -> tuple[float, float, float, float]:
    """(t_mid, v_est, d_est, F0) from the asymptotes and mid-slope of the curve h = f / k."""
    order = np.argsort(t)
    t, h = t[order], h[order]
    m = max(3, int(0.15 * len(t)))
    f_hi, f_lo = float(np.median(h[:m])), float(np.median(h[-m:]))
    f0 = float(np.sqrt(f_hi * f_lo))
    ratio = max(f_hi / f_lo, 1.0001)
    v_est = float(np.clip(c * (ratio - 1.0) / (ratio + 1.0), 8.0, 0.9 * c))
    below = np.nonzero(h <= f0)[0]
    t_mid = float(t[below[0]] if len(below) else t[len(t) // 2])
    half = max(1.0, 0.1 * (t[-1] - t[0]))
    w = np.abs(t - t_mid) <= half
    if w.sum() < 5:
        w[:] = True
    slope = abs(float(np.polyfit(t[w], h[w], 1)[0]))
    d_est = float(np.clip(f0 * v_est**2 / (c * max(slope, 1e-3)), 5.0, 20000.0))
    return t_mid, v_est, d_est, f0


def fit_group(group: HarmonicGroup, cfg: FitConfig | None = None, start: np.ndarray | None = None) -> CurveFit:
    cfg = cfg or FitConfig()
    c = cfg.c
    t, f, k = group.stacked()
    ids = [tr.id for tr in group.tracks]
    nan = float("nan")

    def failed(flag: str, n: int = 0) -> CurveFit:
        return CurveFit(
            ids, group.harmonics, n, 0,
            {p: nan for p in PARAMS}, {p: nan for p in PARAMS}, [],
            nan, nan, nan, c, [flag],
        )  # fmt: skip

    if len(t) < cfg.min_points:
        return failed("too_few_points", len(t))

    t_mid, v_est, d_est, f0 = _initial_guess(t, f / k, c)
    v_hi = cfg.v_max_mach * c
    lo = np.array([t.min() - 60.0, cfg.v_min, cfg.d_bounds[0], 0.2 * f0])
    hi = np.array([t.max() + 60.0, v_hi, cfg.d_bounds[1], 5.0 * f0])

    def resid(x, tt=t, ff=f, kk=k):
        return _model(x, tt, kk, c) - ff

    best = None
    if start is not None:  # warm start (e.g. from a previous fit): a single local solve
        starts = [np.clip(start, lo * 1.0001, hi * 0.9999)]
    else:
        starts = [
            np.clip([t_mid - d0 / c, v0, d0, f0], lo * 1.0001, hi * 0.9999)
            for v0 in dict.fromkeys([v_est, 70.0, 200.0])
            for d0 in dict.fromkeys([d_est, 150.0, 1500.0])
        ]
    for x0 in starts:
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=300)
        except (ValueError, FloatingPointError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return failed("fit_failed", len(t))

    # reject outliers, then refit by ordinary least squares for a clean covariance estimate
    res = resid(best.x)
    scale = max(1.4826 * np.median(np.abs(res - np.median(res))), 0.5 * cfg.df_hz)
    inl = np.abs(res) < 3.0 * scale
    if inl.sum() < cfg.min_points:
        return failed("too_few_points", len(t))
    tt, ff, kk = t[inl], f[inl], k[inl]
    fin = least_squares(
        lambda x: _model(x, tt, kk, c) - ff, best.x, bounds=(lo, hi), x_scale="jac", max_nfev=300
    )
    x = fin.x
    n, p = int(inl.sum()), 4
    rms = float(np.sqrt(np.mean(fin.fun**2)))
    s2 = float(np.sum(fin.fun**2) / max(n - p, 1)) * cfg.corr_factor
    jtj = fin.jac.T @ fin.jac
    cov = np.linalg.pinv(jtj) * s2
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))

    flags: list[str] = []
    if rms > 5.0 * cfg.df_hz:
        flags.append("poor_fit")
    if inl.mean() < 0.7:
        flags.append("many_outliers")
    if x[1] > 0.99 * v_hi or x[1] < 1.01 * cfg.v_min:
        flags.append("speed_at_bound")
    if x[1] < cfg.min_plausible_speed:
        flags.append("implausible_speed")
    if x[2] > 0.99 * cfg.d_bounds[1] or x[2] < 1.01 * cfg.d_bounds[0]:
        flags.append("distance_at_bound")
    if sig[1] / x[1] > 0.10:
        flags.append("poorly_constrained_speed")
    if sig[2] / x[2] > 0.20:
        flags.append("poorly_constrained_distance")

    t_heard = float(x[0] + x[2] / c)
    before = float(np.mean(tt < t_heard - 1.0))
    after = float(np.mean(tt > t_heard + 1.0))
    if min(before, after) < 0.1:  # one asymptote unseen: speed is weakly determined
        flags.append("one_sided_coverage")
    var_heard = cov[0, 0] + cov[2, 2] / c**2 + 2.0 * cov[0, 2] / c
    return CurveFit(
        ids, group.harmonics, len(t), n,
        dict(zip(PARAMS, map(float, x))), dict(zip(PARAMS, map(float, sig))),
        cov.tolist(), t_heard, float(np.sqrt(max(var_heard, 0.0))), rms, c, flags, inl,
    )  # fmt: skip


def predict(fit: CurveFit, times: np.ndarray, harmonic: int = 1) -> np.ndarray:
    v = fit.values
    return harmonic * received_frequency(
        times, v["t_emit_cpa_s"], v["speed_mps"], v["cpa_distance_m"], v["fundamental_hz"], fit.speed_of_sound_mps
    )
