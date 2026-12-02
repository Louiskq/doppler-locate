"""Ridge (tonal track) detection and tracking in a normalised spectrogram."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from ..audio.spectrogram import Spectrogram
from .types import Track


@dataclass(frozen=True)
class RidgeConfig:
    snr_threshold: float = 3.0  # robust z-score a frame-peak must exceed
    nms_hz: float = 6.0  # a peak must be the maximum within +/- this (suppresses sidelobes)
    max_slope_hz_s: float = 150.0  # continuity gate: largest |df/dt| a ridge may have
    gate_floor_hz: float = 2.0  # minimum association gate (peak-position jitter)
    max_gap_s: float = 0.5  # a ridge may skip frames for this long before it is closed
    gap_drift_hz_s: float = 3.0  # beyond 0.5 s of gap the gate widens only this fast (a long gap must not let a ridge jump to another line)
    confirm_hits: int = 4  # detections needed before a new ridge is kept
    min_duration_s: float = 4.0
    min_hit_fraction: float = 0.6  # detections / frames spanned
    min_shift_fraction: float = 0.015  # reject near-static tones (mains hum, machinery)
    line_s: float = 0.0  # integrate the image along short sloped lines this long before peak picking (0: off; 1.0 helps faint lines on quiet recordings but makes junk ridges on noisy ones)
    line_max_slope_hz_s: float = 60.0  # steepest line integrated; steeper parts keep their per-frame score


def enhance_lines(z: np.ndarray, df_hz: float, hop_s: float, cfg: RidgeConfig, chunk: int = 2048) -> np.ndarray:
    """Per-frame score boosted by integrating along short straight lines, as a robust z-score image.

    A faint tone on real recordings is often only a little above the noise in each frame (a robust z of
    about 2), so it yields peaks in a minority of frames and the tracker sees a dashed line that breaks
    into short fragments. Averaging the image along a line of `line_s` seconds, for a bank of slopes up
    to `line_max_slope_hz_s`, and keeping the best slope adds up the tone's energy while the noise
    averages out (Hann windows at 10x overlap give about 4 independent frames per second).

    The result is the larger of that and the original per-frame score, so a part of a curve steeper than
    the slope bank (near a close flyover's closest approach) is not lost. Both are robust z-scores,
    renormalised per frequency row so the same detection threshold applies.
    """
    n = int(round(cfg.line_s / hop_s / 2))
    if cfg.line_s <= 0 or n < 1 or z.shape[1] < 2 * n + 1:
        return z
    # slope step: lines of neighbouring slopes differ by 2 bins at their ends (one true resolution cell
    # is about 4 zero-padded bins at the default settings)
    step = 2.0 * df_hz / (n * hop_s)
    slopes = np.arange(-cfg.line_max_slope_hz_s, cfg.line_max_slope_hz_s + 1e-9, step)
    shifts = np.rint(slopes[:, None] * (np.arange(-n, n + 1) * hop_s / df_hz)[None, :]).astype(int)
    pad_f = int(np.abs(shifts).max())
    nf, nt = z.shape
    out = np.empty((nf, nt), np.float32)
    for c0 in range(0, nt, chunk):
        c1 = min(nt, c0 + chunk)
        lo, hi = max(0, c0 - n), min(nt, c1 + n)
        seg = np.pad(z[:, lo:hi].astype(np.float32), ((pad_f, pad_f), (n - (c0 - lo), n - (hi - c1))), mode="edge")
        width = c1 - c0
        best = np.full((nf, width), -np.inf, np.float32)
        acc = np.empty((nf, width), np.float32)
        for row in shifts:
            acc[:] = 0.0
            for k, sh in enumerate(row):  # frame offset k - n, row shift sh: sample z[i + sh, j + k - n]
                acc += seg[pad_f + sh : pad_f + sh + nf, k : k + width]
            np.maximum(best, acc, out=best)
        out[:, c0:c1] = best / (2 * n + 1)
    med = np.median(out, axis=1, keepdims=True)
    sigma = np.maximum(1.4826 * np.median(np.abs(out - med), axis=1, keepdims=True), 1e-3)
    return np.maximum((out - med) / sigma, z)


def refine_peaks(spec: Spectrogram, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
    """Sub-bin peak frequencies (Hz) for detections at (row ii, frame jj).

    Detection runs on the row-normalised image, whose per-row scaling can displace the maximum
    by several zero-padded bins from the true maximum of the raw spectrum. So the location is
    taken from the raw dB values: first snap to the dB maximum within +/- pad_factor bins (about
    one true resolution cell), then fit a least-squares parabola through 5 points around it.
    """
    db = spec.db
    nf = db.shape[0]
    df = float(spec.freqs[1] - spec.freqs[0])
    w = max(1, spec.config.pad_factor)
    rows = np.clip(ii[:, None] + np.arange(-w, w + 1)[None, :], 0, nf - 1)
    i2 = rows[np.arange(len(ii)), np.argmax(db[rows, jj[:, None]], axis=1)]
    x = np.arange(-2, 3)
    y = db[np.clip(i2[:, None] + x[None, :], 0, nf - 1), jj[:, None]]
    c1 = (y * x).sum(axis=1) / 10.0
    c2 = (5.0 * (y * x**2).sum(axis=1) - 10.0 * y.sum(axis=1)) / 70.0
    ok = c2 < -1e-9
    off = np.where(ok, -c1 / np.where(ok, 2.0 * c2, 1.0), 0.0)
    return spec.freqs[i2] + np.clip(off, -2.0, 2.0) * df


def find_candidates(
    spec: Spectrogram, z: np.ndarray, cfg: RidgeConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame spectral peaks. Returns (frame_index, freq_hz, z) sorted by frame.

    Peaks are detected on the normalised image `z` and located to sub-bin precision with a
    parabola through the raw dB values (unaffected by the per-row normalisation).
    """
    df = float(spec.freqs[1] - spec.freqs[0])
    r = max(1, round(cfg.nms_hz / df))
    local_max = ndimage.maximum_filter1d(z, size=2 * r + 1, axis=0, mode="nearest")
    mask = (z >= local_max) & (z > cfg.snr_threshold)
    ii, jj = np.nonzero(mask)
    order = np.argsort(jj, kind="stable")
    ii, jj = ii[order], jj[order]
    return jj, refine_peaks(spec, ii, jj), z[ii, jj]


class _Trk:
    __slots__ = ("confirmed", "f", "slope", "t", "z")

    def __init__(self, t: float, f: float, z: float):
        self.t, self.f, self.z = [t], [f], [z]
        self.slope = 0.0
        self.confirmed = False


def track_ridges(
    spec: Spectrogram, cand: tuple[np.ndarray, np.ndarray, np.ndarray], cfg: RidgeConfig
) -> list[Track]:
    """Link per-frame peaks into continuous ridges (constrained nearest-neighbour tracking)."""
    jj, ff, zz = cand
    times = spec.times
    bounds = np.searchsorted(jj, np.arange(len(times) + 1))
    active: list[_Trk] = []
    done: list[_Trk] = []

    for j, t in enumerate(times):
        F = ff[bounds[j] : bounds[j + 1]]
        Z = zz[bounds[j] : bounds[j + 1]]
        matched_cand: set[int] = set()
        keep: list[_Trk] = []
        if active and len(F):
            last_t = np.array([a.t[-1] for a in active])
            last_f = np.array([a.f[-1] for a in active])
            slope = np.array([a.slope for a in active])
            dt = t - last_t
            pred = last_f + slope * dt
            gate = cfg.gate_floor_hz + 0.3 * cfg.max_slope_hz_s * np.minimum(dt, 0.5) + cfg.gap_drift_hz_s * np.maximum(dt - 0.5, 0.0)
            dist = np.abs(pred[:, None] - F[None, :])
            cost = np.where(dist <= gate[:, None], dist, 1e6)
            rows, cols = linear_sum_assignment(cost)
            hit_rows = {}
            for r_, c_ in zip(rows, cols):
                if cost[r_, c_] < 1e6:
                    hit_rows[r_] = c_
        else:
            hit_rows = {}
        for idx, a in enumerate(active):
            if idx in hit_rows:
                c_ = hit_rows[idx]
                a.t.append(float(t))
                a.f.append(float(F[c_]))
                a.z.append(float(Z[c_]))
                inst = (a.f[-1] - a.f[-2]) / (a.t[-1] - a.t[-2])
                a.slope = float(np.clip(0.7 * a.slope + 0.3 * inst, -cfg.max_slope_hz_s, cfg.max_slope_hz_s))
                matched_cand.add(c_)
                if len(a.t) >= cfg.confirm_hits:
                    a.confirmed = True
                keep.append(a)
            elif a.confirmed and (t - a.t[-1]) <= cfg.max_gap_s:
                keep.append(a)
            elif a.confirmed:
                done.append(a)
            # unconfirmed tracks that miss a frame are discarded
        for c_ in range(len(F)):
            if c_ not in matched_cand:
                keep.append(_Trk(float(t), float(F[c_]), float(Z[c_])))
        active = keep

    done.extend(a for a in active if a.confirmed)
    frame_dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    tracks: list[Track] = []
    for a in done:
        t_arr, f_arr = np.array(a.t), np.array(a.f)
        span_frames = (t_arr[-1] - t_arr[0]) / frame_dt + 1
        if t_arr[-1] - t_arr[0] < cfg.min_duration_s:
            continue
        if len(t_arr) / span_frames < cfg.min_hit_fraction:
            continue
        tr = Track(len(tracks), t_arr, f_arr, np.array(a.z), "auto")
        if tr.shift_fraction < cfg.min_shift_fraction:
            continue
        tracks.append(tr)
    for i, tr in enumerate(tracks):
        tr.id = i
    return tracks
