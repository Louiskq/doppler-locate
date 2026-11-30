"""Ridge-level observed curves: every detected ridge is matched to the forward model on its own.

A ridge has an unknown harmonic number k and an unknown source frequency f0, but they only enter as
the product h = k * f0, which the search solves in closed form. So ridges need no grouping, and a
wrong grouping (the failure mode of harmonic-ratio grouping in a crowded scene) cannot corrupt them.

Each ridge gets speed / distance / closest-approach-time *hints* from a straight-line fit of that
ridge alone. When that fit is unreliable (poor fit, parameter at a bound, closest approach
extrapolated far outside the ridge) the speed and distance hints are dropped (the search then only
uses the time hint), and at most `max_weak` such ridges are kept because they prune little.
"""

from __future__ import annotations

import math

import numpy as np

from ..detect.fit import FitConfig, fit_group
from ..detect.types import HarmonicGroup, Track
from .locate import ObservedCurve

_UNRELIABLE = {"poor_fit", "speed_at_bound", "distance_at_bound", "implausible_speed", "fit_failed", "too_few_points"}


def curves_from_ridges(
    tracks: list[Track],
    fit_cfg: FitConfig | None = None,
    max_curves: int = 10,
    max_weak: int = 3,
    min_duration_s: float = 4.0,
    max_points: int = 300,
    time_slack_s: float = 10.0,
    weak_time_sigma_s: float = 150.0,
) -> list[ObservedCurve]:
    fit_cfg = fit_cfg or FitConfig()
    strong: list[tuple[float, ObservedCurve]] = []
    weak: list[tuple[float, ObservedCurve]] = []
    for tr in tracks:
        if tr.duration < min_duration_s or len(tr.times) < 20:
            continue
        fit = fit_group(HarmonicGroup([tr], [1]), fit_cfg)
        v = fit.values
        if not (np.isfinite(v["speed_mps"]) and np.isfinite(v["t_emit_cpa_s"])):
            continue
        if not (tr.times[0] - time_slack_s <= v["t_emit_cpa_s"] <= tr.times[-1] + time_slack_s):
            continue  # the closest approach is extrapolated far outside the ridge: no usable time hint
        flags = set(fit.flags)
        reliable = not (flags & _UNRELIABLE)
        if not reliable:
            flags |= {"poorly_constrained_speed", "poorly_constrained_distance"}
        constrained0 = not ({"poorly_constrained_speed", "poorly_constrained_distance"} & flags)
        # a ridge with an unreliable fit (often a recede tail whose closest approach lies before it) gives
        # a timing hint that can be minutes off; a merely weak fit is good to a few tens of seconds
        time_sigma = 0.0 if (reliable and constrained0) else (20.0 if reliable else weak_time_sigma_s)
        keep = fit.kept(len(tr.times))  # drop points the ridge's own fit rejected (e.g. after a crossing)
        tt, ff = tr.times[keep], tr.freqs[keep]
        order = np.argsort(tt, kind="stable")
        stride = max(1, math.ceil(len(tt) / max_points))
        t, f = tt[order][::stride], ff[order][::stride]
        curve = ObservedCurve(t, f, np.ones_like(t), v["t_emit_cpa_s"], v["speed_mps"], v["cpa_distance_m"],
                              tuple(sorted(flags)), label=f"ridge{tr.id}", time_sigma_s=time_sigma)  # fmt: skip
        constrained = not ({"poorly_constrained_speed", "poorly_constrained_distance"} & flags)
        key = -(tr.duration + (30.0 if constrained else 0.0))  # longer and better-constrained first
        (strong if reliable else weak).append((key, curve))
    strong.sort(key=lambda p: p[0])
    weak.sort(key=lambda p: p[0])
    chosen = [c for _, c in strong[:max_curves]]
    chosen += [c for _, c in weak[: max(0, min(max_weak, max_curves - len(chosen)))]]
    return chosen
