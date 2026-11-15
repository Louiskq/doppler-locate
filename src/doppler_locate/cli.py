"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from .audio import IngestError, SpectrogramConfig, compute_spectrogram, ingest, save_png
from .audio.spectrogram import NORMALISE_MODES

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Estimate where a recording was made from aircraft Doppler curves."""


@app.command()
def spectrogram(
    source: Annotated[str, typer.Argument(help="Local audio/video file, or a URL (via yt-dlp).")],
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o", help="Output directory.")] = Path("out"),
    sample_rate: Annotated[int, typer.Option("--sr", help="Working sample rate (Hz).")] = 8000,
    start: Annotated[float | None, typer.Option(help="Start offset in seconds.")] = None,
    duration: Annotated[float | None, typer.Option(help="Max duration in seconds.")] = None,
    fmin: Annotated[float, typer.Option(help="Lowest frequency shown (Hz).")] = 20.0,
    fmax: Annotated[float, typer.Option(help="Highest frequency shown (Hz).")] = 2000.0,
    win: Annotated[float, typer.Option(help="Window length (s); resolution ~ 1/win.")] = 0.5,
    hop: Annotated[float, typer.Option(help="Hop between windows (s).")] = 0.05,
    pad: Annotated[int, typer.Option(help="Zero-padding factor.")] = 4,
    normalise: Annotated[str, typer.Option(help=f"One of {', '.join(NORMALISE_MODES)}.")] = "whiten",
) -> None:
    """Extract audio to mono WAV and render a normalised spectrogram PNG."""
    if normalise not in NORMALISE_MODES:
        raise typer.BadParameter(f"must be one of {NORMALISE_MODES}", param_hint="--normalise")
    cfg = SpectrogramConfig(fmin=fmin, fmax=fmax, win_s=win, hop_s=hop, pad_factor=pad, normalise=normalise)
    try:
        clip = ingest(source, out_dir, sample_rate, start, duration)
        spec = compute_spectrogram(clip.samples, clip.sample_rate, cfg)
    except (IngestError, ValueError) as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    png = save_png(spec, out_dir / f"{clip.wav_path.stem}_spectrogram.png", title=clip.wav_path.name)
    df = spec.freqs[1] - spec.freqs[0]
    typer.echo(f"audio : {clip.wav_path} ({clip.duration:.1f} s @ {clip.sample_rate} Hz)")
    typer.echo(f"spec  : {spec.db.shape[1]} frames x {spec.db.shape[0]} bins, bin spacing {df:.3f} Hz")
    typer.echo(f"png   : {png}")
