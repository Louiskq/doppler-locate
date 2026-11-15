"""Absorb orphan ridge fragments into a well-fitted harmonic group.

Near closest approach a curve is steepest, the analysis window smears the tone, and the ridge
often breaks into an approach part and a recede part. A fragment with no time-overlapping
partner cannot be grouped by ratio alone, so it would be fitted (poorly) on its own.

A fitted group acts as a model here: for each orphan fragment we try each harmonic number,
refit the group with the fragment included, and keep it only if the fit stays good *and* the
fragment's points are not rejected as outliers. A wrong harmonic number cannot satisfy both
the original data and the fragment, so it fails; the right one fits as well as before.
"""

from __future__ import annotations

import numpy as np

from .fit import PARAMS, FitConfig, fit_group
from .types import CurveFit, HarmonicGroup, Track

MIN_INLIER_FRACTION = 0.8


def _start(fit: CurveFit) -> np.ndarray:
    return np.array([fit.values[p] for p in PARAMS])


def _try_add(
    group: HarmonicGroup, fit: CurveFit, track: Track, cfg: FitConfig, max_harmonic: int
) -> tuple[HarmonicGroup, CurveFit] | None:
    best: tuple[HarmonicGroup, CurveFit] | None = None
    for n in range(1, max_harmonic + 1):
        merged = HarmonicGroup(group.tracks + [track], group.harmonics + [n])
        refit = fit_group(merged, cfg, start=_start(fit))
        if not refit.ok or refit.n_inliers < MIN_INLIER_FRACTION * refit.n_points:
            continue
        if refit.rms_hz > max(1.5 * fit.rms_hz, 3.0 * cfg.df_hz):
            continue
        if best is None or refit.rms_hz < best[1].rms_hz:
            best = (merged, refit)
    return best


def absorb_fragments(
    groups: list[HarmonicGroup], fits: list[CurveFit], cfg: FitConfig, max_harmonic: int = 8
) -> tuple[list[HarmonicGroup], list[CurveFit]]:
    groups, fits = list(groups), list(fits)
    changed = True
    while changed:
        changed = False
        for p in sorted(range(len(groups)), key=lambda i: -fits[i].n_inliers):
            if not fits[p].ok or not np.isfinite(fits[p].values["speed_mps"]):
                continue
            for q in range(len(groups)):
                if q == p:
                    continue
                cur_g, cur_f = groups[p], fits[p]
                for tr in groups[q].tracks:  # all of q's tracks must fit, or none are taken
                    nxt = _try_add(cur_g, cur_f, tr, cfg, max_harmonic)
                    if nxt is None:
                        break
                    cur_g, cur_f = nxt
                else:
                    groups[p], fits[p] = cur_g, cur_f
                    del groups[q], fits[q]
                    changed = True
                    break
            if changed:
                break
    return groups, fits
