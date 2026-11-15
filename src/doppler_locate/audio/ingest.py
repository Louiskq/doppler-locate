"""Audio ingestion: local audio/video files and URLs -> mono WAV -> float samples."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


class IngestError(RuntimeError):
    """Raised when the input cannot be fetched or decoded."""


@dataclass(frozen=True)
class AudioClip:
    samples: np.ndarray  # float32, mono, in [-1, 1]
    sample_rate: int
    wav_path: Path
    source: str

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def is_url(source: str) -> bool:
    return bool(_URL_RE.match(source))


def _require(tool: str) -> None:
    if shutil.which(tool) is None:
        raise IngestError(f"`{tool}` not found on PATH; install it first.")


def download_audio(url: str, workdir: Path, user_agent: str | None = None) -> Path:
    """Download the best audio stream of `url` with yt-dlp and return its path."""
    workdir.mkdir(parents=True, exist_ok=True)
    for stale in workdir.glob("download.*"):
        stale.unlink()
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist", "--no-progress",
        "-f", "bestaudio/best",
        "-o", str(workdir / "download.%(ext)s"),
        url,
    ]  # fmt: skip
    if user_agent:
        cmd[3:3] = ["--user-agent", user_agent]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise IngestError(f"yt-dlp failed for {url}:\n{proc.stderr.strip()[-2000:]}")
    files = [p for p in workdir.glob("download.*") if p.suffix not in {".part", ".ytdl"}]
    if not files:
        raise IngestError(f"yt-dlp reported success but produced no file for {url}")
    return files[0]


def convert_to_wav(
    src: Path,
    dst: Path,
    sample_rate: int = 8000,
    start: float | None = None,
    duration: float | None = None,
) -> None:
    """Decode any ffmpeg-readable file to mono 16-bit PCM WAV at `sample_rate`."""
    _require("ffmpeg")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise IngestError(f"ffmpeg failed on {src}:\n{proc.stderr.strip()[-2000:]}")


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(path)
    if data.ndim != 1:
        raise IngestError(f"expected mono WAV, got shape {data.shape}")
    if data.dtype == np.int16:
        y = data.astype(np.float32) / 32768.0
    else:
        y = data.astype(np.float32)
    return y, int(sr)


def ingest(
    source: str,
    out_dir: Path,
    sample_rate: int = 8000,
    start: float | None = None,
    duration: float | None = None,
    user_agent: str | None = None,
) -> AudioClip:
    """Fetch (if URL), decode to mono WAV in `out_dir`, and load the samples."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_url(source):
        src = download_audio(source, out_dir / "_download", user_agent)
    else:
        src = Path(source).expanduser()
        if not src.is_file():
            raise IngestError(f"no such file: {src}")
    wav_path = out_dir / f"{src.stem}.wav"
    if wav_path.resolve() == src.resolve():
        wav_path = out_dir / f"{src.stem}_mono{sample_rate}.wav"
    convert_to_wav(src, wav_path, sample_rate, start, duration)
    y, sr = load_wav(wav_path)
    if len(y) == 0:
        raise IngestError(f"decoded audio from {source} is empty")
    return AudioClip(samples=y, sample_rate=sr, wav_path=wav_path, source=source)
