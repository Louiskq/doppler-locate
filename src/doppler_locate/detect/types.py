"""Data containers shared by the detection and fitting stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    """A tonal ridge: frequency (Hz) versus time (s) with per-point strength (robust z)."""

    id: int
    times: np.ndarray
    freqs: np.ndarray
    snr: np.ndarray
    source: str = "auto"  # "auto" | "manual"

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0

    @property
    def shift_fraction(self) -> float:
        """Robust relative frequency excursion; ~0 for static tones (hum), large for Doppler."""
        lo, hi = np.percentile(self.freqs, [5, 95])
        return float((hi - lo) / np.median(self.freqs))

    def summary(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "n_points": len(self.times),
            "t_start_s": float(self.times[0]),
            "t_end_s": float(self.times[-1]),
            "f_min_hz": float(self.freqs.min()),
            "f_max_hz": float(self.freqs.max()),
            "mean_snr": float(self.snr.mean()),
        }


@dataclass
class HarmonicGroup:
    """Tracks believed to come from one source, with integer harmonic numbers.

    Harmonic numbers are relative to the lowest detected track (assumed number q >= 1, the
    smallest integer consistent with the observed ratios), so the fitted "fundamental" is the
    frequency of harmonic 1 only if the true fundamental was detected.
    """

    tracks: list[Track]
    harmonics: list[int]

    def stacked(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.concatenate([tr.times for tr in self.tracks])
        f = np.concatenate([tr.freqs for tr in self.tracks])
        k = np.concatenate([np.full(len(tr.times), h) for tr, h in zip(self.tracks, self.harmonics)])
        return t, f, k.astype(float)


@dataclass
class CurveFit:
    """Result of fitting the straight-flyover Doppler model to one harmonic group."""

    track_ids: list[int]
    harmonics: list[int]
    n_points: int
    n_inliers: int
    values: dict[str, float]  # t_emit_cpa_s, speed_mps, cpa_distance_m, fundamental_hz
    sigmas: dict[str, float]
    cov: list[list[float]]
    t_heard_cpa_s: float
    t_heard_cpa_sigma_s: float
    rms_hz: float
    speed_of_sound_mps: float
    flags: list[str] = field(default_factory=list)
    # which points of the group's stacked() data the fit kept (None: unknown, treat all as kept); points
    # it rejected (a ridge that ran onto another aircraft's line where they cross) are not a measurement
    inliers: np.ndarray | None = field(default=None, repr=False, compare=False)

    def kept(self, n: int) -> np.ndarray:
        """Boolean mask over the group's `n` stacked points: those the fit kept."""
        if self.inliers is None or len(self.inliers) != n:
            return np.ones(n, bool)
        return np.asarray(self.inliers, bool)

    @property
    def ok(self) -> bool:
        bad = ("poor_fit", "too_few_points", "fit_failed", "speed_at_bound", "distance_at_bound", "implausible_speed")
        return not any(f in self.flags for f in bad)

    def to_dict(self) -> dict:
        def pair(name: str) -> dict:
            return {"value": self.values[name], "sigma": self.sigmas[name]}

        return {
            "track_ids": self.track_ids,
            "harmonics": self.harmonics,
            "n_points": self.n_points,
            "n_inliers": self.n_inliers,
            "t_emit_cpa_s": pair("t_emit_cpa_s"),
            "t_heard_cpa_s": {"value": self.t_heard_cpa_s, "sigma": self.t_heard_cpa_sigma_s},
            "fundamental_hz": pair("fundamental_hz"),
            "speed_mps": pair("speed_mps"),
            "cpa_distance_m": pair("cpa_distance_m"),
            "rms_hz": self.rms_hz,
            "speed_of_sound_mps": self.speed_of_sound_mps,
            "uncertainty_kind": "statistical_only",  # excludes path-model error; see README
            "covariance_order": ["t_emit_cpa_s", "speed_mps", "cpa_distance_m", "fundamental_hz"],
            "covariance": self.cov,
            "flags": self.flags,
            "ok": self.ok,
        }
