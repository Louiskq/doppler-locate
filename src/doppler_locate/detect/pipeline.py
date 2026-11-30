"""Stage 2 pipeline: spectrogram -> ridges -> harmonic groups -> Doppler fits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..audio.spectrogram import Spectrogram
from .fit import FitConfig, fit_group
from .harmonics import HarmonicConfig, group_harmonics
from .merge import absorb_fragments
from .ridges import RidgeConfig, enhance_lines, find_candidates, track_ridges
from .types import CurveFit, HarmonicGroup, Track


@dataclass
class ExtractionResult:
    tracks: list[Track]
    groups: list[HarmonicGroup]
    fits: list[CurveFit]
    speed_of_sound_mps: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "speed_of_sound_mps": self.speed_of_sound_mps,
            "tracks": [t.summary() for t in self.tracks],
            "curves": [f.to_dict() for f in self.fits],
            "notes": self.notes,
        }


def extract_curves(
    spec: Spectrogram,
    z: np.ndarray | None = None,
    ridge_cfg: RidgeConfig | None = None,
    harmonic_cfg: HarmonicConfig | None = None,
    c: float = 343.0,
    manual_tracks: list[Track] | None = None,
    auto: bool = True,
    fit_groups: bool = True,
) -> ExtractionResult:
    """Detect Doppler curves in `spec` and fit each harmonic group.

    With `fit_groups=False` only the ridges are detected (no grouping, fitting or absorption), which
    is all that ridge-level matching needs and is much faster in a crowded scene.
    """
    z = spec.normalised() if z is None else z
    ridge_cfg = ridge_cfg or RidgeConfig()
    tracks: list[Track] = []
    notes: list[str] = []
    if auto:
        hop = float(spec.times[1] - spec.times[0]) if len(spec.times) > 1 else spec.config.hop_s
        zl = enhance_lines(z, float(spec.freqs[1] - spec.freqs[0]), hop, ridge_cfg)
        tracks = track_ridges(spec, find_candidates(spec, zl, ridge_cfg), ridge_cfg)
        if not tracks:
            notes.append("no sloped tonal ridges detected automatically")
    for m in manual_tracks or []:
        m.id = len(tracks)
        tracks.append(m)
    if not fit_groups:
        return ExtractionResult(tracks, [], [], c, notes)
    groups = group_harmonics(tracks, harmonic_cfg) if tracks else []
    hop = float(spec.times[1] - spec.times[0]) if len(spec.times) > 1 else spec.config.hop_s
    fit_cfg = FitConfig(
        c=c,
        corr_factor=max(1.0, spec.config.win_s / hop),
        df_hz=float(spec.freqs[1] - spec.freqs[0]),
    )
    fits = [fit_group(g, fit_cfg) for g in groups]
    groups, fits = absorb_fragments(groups, fits, fit_cfg)
    return ExtractionResult(tracks, groups, fits, c, notes)
