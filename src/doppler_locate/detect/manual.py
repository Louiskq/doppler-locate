"""Semi-manual curve selection, for faint curves the automatic detector misses.

Two ways to describe a curve on the spectrogram:
  * a box   "t0-t1,f0-f1"          -> strongest peak per frame inside the box
  * a path  "t,f;t,f;..." + tol   -> strongest peak per frame within +/-tol Hz of the polyline
                                      (equivalent to clicking points along the curve)
"""

from __future__ import annotations

import numpy as np

from ..audio.spectrogram import Spectrogram
from .ridges import refine_peaks
from .types import Track


def parse_box(text: str) -> tuple[float, float, float, float]:
    try:
        (t0, t1), (f0, f1) = (tuple(float(x) for x in part.split("-")) for part in text.split(","))
    except ValueError as e:
        raise ValueError(f"bad box {text!r}; expected 't0-t1,f0-f1' (seconds, Hz)") from e
    if t1 <= t0 or f1 <= f0:
        raise ValueError(f"bad box {text!r}: need t0<t1 and f0<f1")
    return t0, t1, f0, f1


def parse_path(text: str) -> list[tuple[float, float]]:
    try:
        pts = [tuple(float(x) for x in p.split(",")) for p in text.split(";")]
        assert all(len(p) == 2 for p in pts) and len(pts) >= 2
    except (ValueError, AssertionError) as e:
        raise ValueError(f"bad path {text!r}; expected 't,f;t,f;...' with >= 2 points") from e
    pts.sort()
    return pts  # type: ignore[return-value]


def _pick(
    spec: Spectrogram, z: np.ndarray, frames: np.ndarray, f_lo: np.ndarray, f_hi: np.ndarray, min_z: float, track_id: int
) -> Track:
    rows, cols = [], []
    for j, lo, hi in zip(frames, f_lo, f_hi):
        i0 = max(0, int(np.searchsorted(spec.freqs, lo)))
        i1 = min(len(spec.freqs), int(np.searchsorted(spec.freqs, hi)))
        if i1 - i0 < 3:
            continue
        i = i0 + int(np.argmax(z[i0:i1, j]))
        if z[i, j] >= min_z:
            rows.append(i)
            cols.append(int(j))
    if len(rows) < 5:
        raise ValueError("selection contains too few detectable points; widen it or lower min_z")
    ii, jj = np.array(rows), np.array(cols)
    return Track(track_id, spec.times[jj].astype(float), refine_peaks(spec, ii, jj), z[ii, jj].astype(float), "manual")


def extract_box(
    spec: Spectrogram, z: np.ndarray, box: tuple[float, float, float, float], track_id: int, min_z: float = 1.5
) -> Track:
    t0, t1, f0, f1 = box
    frames = np.nonzero((spec.times >= t0) & (spec.times <= t1))[0]
    return _pick(spec, z, frames, np.full(len(frames), f0), np.full(len(frames), f1), min_z, track_id)


def extract_path(
    spec: Spectrogram,
    z: np.ndarray,
    path: list[tuple[float, float]],
    tol_hz: float,
    track_id: int,
    min_z: float = 1.5,
) -> Track:
    pt, pf = np.array([p[0] for p in path]), np.array([p[1] for p in path])
    frames = np.nonzero((spec.times >= pt[0]) & (spec.times <= pt[-1]))[0]
    centre = np.interp(spec.times[frames], pt, pf)
    return _pick(spec, z, frames, centre - tol_hz, centre + tol_hz, min_z, track_id)
