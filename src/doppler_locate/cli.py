"""Command-line interface."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from .audio import IngestError, SpectrogramConfig, compute_spectrogram, ingest, save_png
from .audio.spectrogram import NORMALISE_MODES
from .detect import RidgeConfig, extract_box, extract_curves, extract_path, parse_box, parse_path
from .detect.plots import save_fit_plot, save_overlay
from .physics import speed_of_sound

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
    user_agent: Annotated[
        str | None, typer.Option(help="HTTP User-Agent for URL downloads (some hosts require one).")
    ] = None,
) -> None:
    """Extract audio to mono WAV and render a normalised spectrogram PNG."""
    if normalise not in NORMALISE_MODES:
        raise typer.BadParameter(f"must be one of {NORMALISE_MODES}", param_hint="--normalise")
    cfg = SpectrogramConfig(fmin=fmin, fmax=fmax, win_s=win, hop_s=hop, pad_factor=pad, normalise=normalise)
    try:
        clip = ingest(source, out_dir, sample_rate, start, duration, user_agent)
        spec = compute_spectrogram(clip.samples, clip.sample_rate, cfg)
    except (IngestError, ValueError) as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    png = save_png(spec, out_dir / f"{clip.wav_path.stem}_spectrogram.png", title=clip.wav_path.name)
    df = spec.freqs[1] - spec.freqs[0]
    typer.echo(f"audio : {clip.wav_path} ({clip.duration:.1f} s @ {clip.sample_rate} Hz)")
    typer.echo(f"spec  : {spec.db.shape[1]} frames x {spec.db.shape[0]} bins, bin spacing {df:.3f} Hz")
    typer.echo(f"png   : {png}")


@app.command()
def extract(
    source: Annotated[str, typer.Argument(help="Local audio/video file, or a URL (via yt-dlp).")],
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o", help="Output directory.")] = Path("out"),
    sample_rate: Annotated[int, typer.Option("--sr", help="Working sample rate (Hz).")] = 8000,
    start: Annotated[float | None, typer.Option(help="Start offset in seconds.")] = None,
    duration: Annotated[float | None, typer.Option(help="Max duration in seconds.")] = None,
    fmin: Annotated[float, typer.Option(help="Lowest frequency analysed (Hz).")] = 20.0,
    fmax: Annotated[float, typer.Option(help="Highest frequency analysed (Hz).")] = 2000.0,
    win: Annotated[float, typer.Option(help="Window length (s); resolution ~ 1/win.")] = 0.5,
    hop: Annotated[float, typer.Option(help="Hop between windows (s).")] = 0.05,
    temp: Annotated[float, typer.Option(help="Air temperature (deg C) for the speed of sound.")] = 15.0,
    snr: Annotated[float, typer.Option(help="Detection threshold (robust z). Lower finds fainter ridges.")] = 3.0,
    box: Annotated[list[str] | None, typer.Option(help="Manual curve box 't0-t1,f0-f1' (s, Hz). Repeatable.")] = None,
    path: Annotated[list[str] | None, typer.Option(help="Manual curve path 't,f;t,f;...'. Repeatable.")] = None,
    tol: Annotated[float, typer.Option(help="Frequency tolerance (Hz) around a manual --path.")] = 10.0,
    manual_only: Annotated[bool, typer.Option(help="Skip automatic detection; use only --box/--path.")] = False,
    user_agent: Annotated[str | None, typer.Option(help="HTTP User-Agent for URL downloads.")] = None,
) -> None:
    """Detect Doppler curves of passing aircraft and fit speed / closest-approach distance."""
    cfg = SpectrogramConfig(fmin=fmin, fmax=fmax, win_s=win, hop_s=hop, normalise="whiten")
    try:
        clip = ingest(source, out_dir, sample_rate, start, duration, user_agent)
        spec = compute_spectrogram(clip.samples, clip.sample_rate, cfg)
        z = spec.normalised()
        manual = []
        for text in box or []:
            manual.append(extract_box(spec, z, parse_box(text), len(manual)))
        for text in path or []:
            manual.append(extract_path(spec, z, parse_path(text), tol, len(manual)))
        if manual_only and not manual:
            raise ValueError("--manual-only needs at least one --box or --path")
        result = extract_curves(
            spec, z, ridge_cfg=RidgeConfig(snr_threshold=snr), c=speed_of_sound(temp),
            manual_tracks=manual, auto=not manual_only,
        )  # fmt: skip
    except (IngestError, ValueError) as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e

    stem = clip.wav_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}_curves.json").write_text(json.dumps(result.to_dict(), indent=2))
    overlay = save_overlay(spec, z, result, out_dir / f"{stem}_curves.png")
    typer.echo(f"audio : {clip.wav_path} ({clip.duration:.1f} s)  c = {result.speed_of_sound_mps:.1f} m/s")
    typer.echo(f"found : {len(result.tracks)} ridges in {len(result.groups)} harmonic group(s)")
    for note in result.notes:
        typer.echo(f"note  : {note}")
    for i, fit in enumerate(result.fits):
        v = fit.values
        if fit.values["speed_mps"] != fit.values["speed_mps"]:  # NaN
            typer.echo(f"  [{i}] harmonics {fit.harmonics}: {', '.join(fit.flags)}")
            continue
        s = fit.sigmas
        typer.echo(
            f"  [{i}] harmonics {sorted(set(fit.harmonics))}  "
            f"v = {v['speed_mps']:.1f} +/- {s['speed_mps']:.1f} m/s   "
            f"closest approach = {v['cpa_distance_m']:.0f} +/- {s['cpa_distance_m']:.0f} m   "
            f"t_cpa = {v['t_emit_cpa_s']:.2f} +/- {s['t_emit_cpa_s']:.2f} s (heard {fit.t_heard_cpa_s:.2f})   "
            f"f0 = {v['fundamental_hz']:.1f} Hz   rms = {fit.rms_hz:.2f} Hz   "
            f"{'OK' if fit.ok else 'REJECTED'}{' [' + ', '.join(fit.flags) + ']' if fit.flags else ''}"
        )
        save_fit_plot(result, i, out_dir / f"{stem}_curve{i}.png")
    if any(f.ok for f in result.fits):
        typer.echo(
            "note  : +/- are statistical only. The straight-line model is biased for accelerating or "
            "turning aircraft (10-25% on real airport departures); treat speed and distance as hints."
        )
    typer.echo(f"json  : {out_dir / f'{stem}_curves.json'}")
    typer.echo(f"png   : {overlay}")


@app.command("fetch-adsb")
def fetch_adsb(
    time: Annotated[str, typer.Option(help="Approximate recording start, e.g. 2026-11-14T12:00Z.")],
    bbox: Annotated[str, typer.Option(help="Search region 'south,west,north,east' (degrees).")],
    time_window: Annotated[str, typer.Option(help="Uncertainty on --time, e.g. 30m (+/-).")] = "30m",
    duration: Annotated[str, typer.Option(help="Recording length, e.g. 5m.")] = "0s",
    pad: Annotated[str, typer.Option(help="Extra time either side: sound heard now was emitted earlier.")] = "10m",
    margin_km: Annotated[float, typer.Option(help="Keep aircraft this far outside the bbox (audibility).")] = 40.0,
    instance: Annotated[str, typer.Option(help="adsb.lol instance: prod-0, prod-1 or staging-0.")] = "prod-0",
    cache: Annotated[Path | None, typer.Option(help="Cache directory (default ~/.cache/doppler-locate).")] = None,
    include_stale: Annotated[bool, typer.Option(help="Keep points flagged stale (default: drop).")] = False,
) -> None:
    """Download (and cache) historical ADS-B for a time window and region."""
    from datetime import timedelta

    from .adsb import LICENSE, AdsbStore, ReleaseNotFound, fetch_window, tracks_from_table
    from .timeutil import parse_bbox, parse_duration, parse_time

    try:
        t0 = parse_time(time)
        win, dur, pad_s = parse_duration(time_window), parse_duration(duration), parse_duration(pad)
        box = parse_bbox(bbox)
        t_lo, t_hi = t0 - timedelta(seconds=win + pad_s), t0 + timedelta(seconds=win + dur + pad_s)
        table, info = fetch_window(
            t_lo, t_hi, box, margin_km, instance, AdsbStore(cache), drop_stale=not include_stale,
            progress=typer.echo,
        )  # fmt: skip
    except (ValueError, ReleaseNotFound) as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    tracks = tracks_from_table(table)
    typer.echo(f"window: {t_lo:%Y-%m-%d %H:%M}Z .. {t_hi:%Y-%m-%d %H:%M}Z   region: {box} (+{margin_km:g} km)")
    for d in info:
        typer.echo(f"  {d['day']}: {d['n_points']} points  [{'downloaded' if d['downloaded'] else 'cache hit'}]  {d['cache']}")
    typer.echo(f"{len(tracks)} aircraft tracks; altitude source: {dict(Counter(t.meta['alt_source'] for t in tracks))}")
    typer.echo(f"data: adsb.lol, {LICENSE}")
