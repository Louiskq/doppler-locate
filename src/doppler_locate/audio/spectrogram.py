"""High-resolution, noise-normalised spectrograms focused on the aircraft-tone band."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.fft
import scipy.signal
from matplotlib.figure import Figure

NORMALISE_MODES = ("none", "median", "whiten")


@dataclass(frozen=True)
class SpectrogramConfig:
    fmin: float = 20.0
    fmax: float = 2000.0
    win_s: float = 0.5  # analysis window length; frequency resolution ~ 1/win_s
    hop_s: float = 0.05
    pad_factor: int = 4  # zero-padding factor (interpolates bins, no extra resolution)
    window: str = "hann"
    normalise: str = "whiten"

    def validate(self, sample_rate: int) -> None:
        if not 0 <= self.fmin < self.fmax:
            raise ValueError("need 0 <= fmin < fmax")
        if self.fmax >= sample_rate / 2:
            raise ValueError(
                f"fmax={self.fmax} Hz must be below Nyquist ({sample_rate / 2} Hz); "
                "raise the sample rate or lower fmax"
            )
        if self.win_s <= 0 or self.hop_s <= 0:
            raise ValueError("win_s and hop_s must be positive")
        if self.pad_factor < 1:
            raise ValueError("pad_factor must be >= 1")
        if self.normalise not in NORMALISE_MODES:
            raise ValueError(f"normalise must be one of {NORMALISE_MODES}")


@dataclass
class Spectrogram:
    times: np.ndarray  # frame centre times, seconds from start of clip
    freqs: np.ndarray  # Hz
    db: np.ndarray  # (n_freq, n_time) float32 power in dB
    sample_rate: int
    config: SpectrogramConfig = field(default_factory=SpectrogramConfig)

    def normalised(self, mode: str | None = None) -> np.ndarray:
        return normalise(self.db, mode or self.config.normalise)


def compute_spectrogram(
    y: np.ndarray, sample_rate: int, config: SpectrogramConfig | None = None
) -> Spectrogram:
    """STFT magnitude in dB, cropped to [fmin, fmax]. Processed in chunks to bound memory."""
    cfg = config or SpectrogramConfig()
    cfg.validate(sample_rate)
    y = np.asarray(y, dtype=np.float32)
    nwin = round(cfg.win_s * sample_rate)
    hop = max(1, round(cfg.hop_s * sample_rate))
    if len(y) < nwin:
        raise ValueError(f"clip ({len(y) / sample_rate:.2f} s) shorter than window ({cfg.win_s} s)")
    nfft = scipy.fft.next_fast_len(nwin * cfg.pad_factor, real=True)

    all_freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    sel = np.flatnonzero((all_freqs >= cfg.fmin) & (all_freqs <= cfg.fmax))
    k0, k1 = int(sel[0]), int(sel[-1]) + 1

    win = scipy.signal.get_window(cfg.window, nwin, fftbins=True).astype(np.float32)
    scale = np.float32(1.0 / win.sum() ** 2)

    frames = np.lib.stride_tricks.sliding_window_view(y, nwin)[::hop]
    n_frames = frames.shape[0]
    out = np.empty((k1 - k0, n_frames), dtype=np.float32)
    chunk = max(1, int(1e7 // nfft))
    for s in range(0, n_frames, chunk):
        seg = frames[s : s + chunk] * win
        spec = scipy.fft.rfft(seg, n=nfft, axis=1)[:, k0:k1]
        power = (spec.real**2 + spec.imag**2) * scale
        out[:, s : s + len(seg)] = (10.0 * np.log10(power + 1e-20)).T

    times = (np.arange(n_frames) * hop + nwin / 2) / sample_rate
    return Spectrogram(times, all_freqs[k0:k1], out, sample_rate, cfg)


def normalise(db: np.ndarray, mode: str = "whiten") -> np.ndarray:
    """Make faint tonal lines stand out against broadband noise.

    median: per-frequency robust z-score over time (removes steady hum / coloured noise).
    whiten: first subtract each frame's median level across frequency (removes broadband
            loudness changes such as wind gusts), then apply the per-frequency z-score.
    """
    if mode not in NORMALISE_MODES:
        raise ValueError(f"normalise must be one of {NORMALISE_MODES}")
    if mode == "none":
        return db
    x = db.astype(np.float32, copy=True)
    if mode == "whiten":
        x -= np.median(x, axis=0, keepdims=True)
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    sigma = np.maximum(1.4826 * mad, 0.1)  # 0.1 dB floor avoids blow-up on digital silence
    return (x - med) / sigma


def _max_pool_time(img: np.ndarray, max_columns: int) -> np.ndarray:
    factor = -(-img.shape[1] // max_columns)
    if factor <= 1:
        return img
    n = (img.shape[1] // factor) * factor
    return img[:, :n].reshape(img.shape[0], -1, factor).max(axis=2)


def save_png(
    spec: Spectrogram,
    path: Path,
    mode: str | None = None,
    title: str = "",
    max_columns: int = 4000,
    dpi: int = 120,
) -> Path:
    """Render the (normalised) spectrogram to a PNG. Long clips are max-pooled in time."""
    mode = mode or spec.config.normalise
    img = _max_pool_time(spec.normalised(mode), max_columns)
    vmin, vmax = np.percentile(img, [5.0, 99.8])
    duration = float(spec.times[-1] - spec.times[0]) if len(spec.times) > 1 else 1.0
    fig = Figure(figsize=(float(np.clip(duration / 8.0, 10, 40)), 6), dpi=dpi)
    ax = fig.subplots()
    im = ax.imshow(
        img,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        extent=(float(spec.times[0]), float(spec.times[-1]), float(spec.freqs[0]), float(spec.freqs[-1])),
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(title or f"Spectrogram ({mode})")
    fig.colorbar(im, ax=ax, label="dB" if mode == "none" else "robust z-score")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
