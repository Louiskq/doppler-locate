"""Diagnostic plots for extracted curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ..audio.spectrogram import Spectrogram, _max_pool_time
from .fit import predict
from .pipeline import ExtractionResult


def save_overlay(spec: Spectrogram, z: np.ndarray, result: ExtractionResult, path: Path, dpi: int = 120) -> Path:
    """Spectrogram with detected ridge points (cyan) and fitted curves (white dashed)."""
    img = _max_pool_time(z, 4000)
    vmin, vmax = np.percentile(img, [5.0, 99.8])
    fig = Figure(figsize=(14, 6), dpi=dpi)
    ax = fig.subplots()
    ax.imshow(
        img, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest",
        extent=(float(spec.times[0]), float(spec.times[-1]), float(spec.freqs[0]), float(spec.freqs[-1])),
    )  # fmt: skip
    for tr in result.tracks:
        ax.plot(tr.times, tr.freqs, ".", ms=1.5, color="cyan" if tr.source == "auto" else "lime")
    tt = np.linspace(spec.times[0], spec.times[-1], 1500)
    for fit in result.fits:
        if not np.isfinite(fit.values["speed_mps"]):
            continue
        for h in fit.harmonics:
            ax.plot(tt, predict(fit, tt, h), "--", lw=0.8, color="white", alpha=0.9)
    ax.set_xlim(spec.times[0], spec.times[-1])
    ax.set_ylim(spec.freqs[0], spec.freqs[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("Detected ridges (cyan auto, green manual) and fitted Doppler curves (dashed)")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def save_fit_plot(result: ExtractionResult, index: int, path: Path, dpi: int = 120) -> Path:
    """Observed ridge points versus the fitted curve for one group, with residuals."""
    group, fit = result.groups[index], result.fits[index]
    fig = Figure(figsize=(10, 6), dpi=dpi)
    ax, axr = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    t, f, k = group.stacked()
    ax.plot(t, f, ".", ms=2, label="observed")
    if np.isfinite(fit.values["speed_mps"]):
        tt = np.linspace(t.min(), t.max(), 1000)
        for h in sorted(set(group.harmonics)):
            ax.plot(tt, predict(fit, tt, h), "-", lw=1, label=f"model, harmonic {h}")
        axr.plot(t, f - k * predict(fit, t, 1), ".", ms=2)
    axr.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("frequency (Hz)")
    axr.set_ylabel("residual (Hz)")
    axr.set_xlabel("time (s)")
    v, d = fit.values["speed_mps"], fit.values["cpa_distance_m"]
    ax.set_title(f"group {index}: v={v:.1f} m/s, closest approach={d:.0f} m, rms={fit.rms_hz:.2f} Hz")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
