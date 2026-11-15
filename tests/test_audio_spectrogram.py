import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from typer.testing import CliRunner

from doppler_locate.audio import SpectrogramConfig, compute_spectrogram, ingest, is_url, save_png
from doppler_locate.cli import app

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SR = 8000


def chirp_signal(duration=12.0, seed=0, hum=0.0):
    """Doppler-like S-curve (730 -> 670 Hz around t=6 s) in noise, plus optional steady hum."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * SR)) / SR
    f = 700 - 30 * np.tanh((t - 6.0) / 2.0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    y = 0.05 * np.sin(phase) + 0.1 * rng.standard_normal(len(t))
    if hum:
        y += hum * np.sin(2 * np.pi * 120.0 * t)
    return y.astype(np.float32), f


def test_is_url():
    assert is_url("https://youtu.be/abc")
    assert is_url("HTTP://example.com/x.mp4")
    assert not is_url("/home/me/clip.mp4")
    assert not is_url("clip.mp4")


def test_ridge_follows_tone():
    y, f = chirp_signal()
    spec = compute_spectrogram(y, SR, SpectrogramConfig(normalise="median"))
    img = spec.normalised()
    for t_check in (2.0, 6.0, 10.0):
        col = np.argmin(np.abs(spec.times - t_check))
        peak = spec.freqs[np.argmax(img[:, col])]
        expected = f[int(t_check * SR)]
        assert abs(peak - expected) < 4.0, (t_check, peak, expected)


def test_normalisation_suppresses_steady_hum():
    y, f = chirp_signal(hum=0.2)
    spec = compute_spectrogram(y, SR, SpectrogramConfig())
    col = np.argmin(np.abs(spec.times - 6.0))
    raw_peak = spec.freqs[np.argmax(spec.db[:, col])]
    norm_peak = spec.freqs[np.argmax(spec.normalised("whiten")[:, col])]
    assert abs(raw_peak - 120.0) < 3.0  # hum dominates the raw spectrogram
    assert abs(norm_peak - f[6 * SR]) < 4.0  # but not the normalised one


def test_band_is_cropped_and_resolution_is_sane():
    y, _ = chirp_signal(duration=3.0)
    spec = compute_spectrogram(y, SR, SpectrogramConfig(fmin=100, fmax=900, win_s=1.0, pad_factor=2))
    assert spec.freqs[0] >= 100 and spec.freqs[-1] <= 900
    assert np.isclose(spec.freqs[1] - spec.freqs[0], 0.5, atol=1e-6)  # 8000 / (8000*2)


def test_rejects_fmax_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        compute_spectrogram(np.zeros(SR * 2, np.float32), SR, SpectrogramConfig(fmax=4000))


def test_silence_does_not_produce_nan():
    spec = compute_spectrogram(np.zeros(SR * 2, np.float32), SR)
    assert np.isfinite(spec.normalised()).all()


@needs_ffmpeg
def test_ingest_downmixes_and_resamples(tmp_path: Path):
    t = np.arange(int(3.0 * 44100)) / 44100
    stereo = np.stack([np.sin(2 * np.pi * 500 * t), np.sin(2 * np.pi * 500 * t)], axis=1)
    src = tmp_path / "in.wav"
    wavfile.write(src, 44100, (stereo * 20000).astype(np.int16))
    clip = ingest(str(src), tmp_path / "out", sample_rate=SR)
    assert clip.sample_rate == SR and clip.samples.ndim == 1
    assert abs(clip.duration - 3.0) < 0.05
    assert clip.wav_path.exists()


@needs_ffmpeg
def test_ingest_start_and_duration(tmp_path: Path):
    y, _ = chirp_signal(duration=10.0)
    src = tmp_path / "in.wav"
    wavfile.write(src, SR, y)
    clip = ingest(str(src), tmp_path / "out", sample_rate=SR, start=2.0, duration=4.0)
    assert abs(clip.duration - 4.0) < 0.05


@needs_ffmpeg
def test_cli_writes_png(tmp_path: Path):
    y, _ = chirp_signal(duration=6.0)
    src = tmp_path / "rec.wav"
    wavfile.write(src, SR, y)
    res = CliRunner().invoke(app, ["spectrogram", str(src), "-o", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    png = tmp_path / "out" / "rec_spectrogram.png"
    assert png.exists() and png.stat().st_size > 10_000


def test_save_png_max_pools_long_clips(tmp_path: Path):
    y, _ = chirp_signal(duration=12.0)
    spec = compute_spectrogram(y, SR, SpectrogramConfig(hop_s=0.01))  # 1200 frames
    out = save_png(spec, tmp_path / "s.png", max_columns=300)
    assert out.exists()


def test_missing_file_is_a_clean_error(tmp_path: Path):
    res = CliRunner().invoke(app, ["spectrogram", str(tmp_path / "nope.wav")])
    assert res.exit_code == 1
    assert "no such file" in res.output


@needs_ffmpeg
def test_ingest_url_via_local_http_server(tmp_path: Path):
    """End-to-end URL path (yt-dlp generic extractor -> ffmpeg) against a local server."""
    import functools
    import http.server
    import threading

    y, _ = chirp_signal(duration=4.0)
    serve = tmp_path / "serve"
    serve.mkdir()
    wavfile.write(serve / "flyover.wav", SR, y)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/flyover.wav"
        clip = ingest(url, tmp_path / "out", sample_rate=SR, user_agent="doppler-locate-test/0.1")
    finally:
        server.shutdown()
    assert abs(clip.duration - 4.0) < 0.05
