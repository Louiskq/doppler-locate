"""End-to-end analysis: audio -> Doppler curves -> ADS-B + ground heights -> location search."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

import pyarrow.parquet as pq

from .adsb import LICENSE, AdsbStore, fetch_window, tracks_from_table
from .audio import SpectrogramConfig, compute_spectrogram, ingest
from .detect import FitConfig, RidgeConfig, extract_curves
from .output import LIMITATIONS, predicted_curves, save_match_plot, write_map
from .physics import CopernicusDEM, speed_of_sound
from .remote import Remote
from .search import (
    CountryLocator,
    HeightField,
    LocateResult,
    Locator,
    SearchConfig,
    TileConfig,
    curves_from_extraction,
    curves_from_ridges,
)
from .timeutil import parse_bbox, parse_duration, parse_time


@dataclass
class AnalysisRequest:
    source: str
    time: str  # approximate recording start (ISO-8601, UTC)
    bbox: str  # "south,west,north,east"
    time_window: str = "30m"
    margin_km: float = 40.0
    pad: str = "10m"
    instance: str = "prod-0"
    temp_c: float = 15.0
    snr: float = 3.0
    fine_m: float = 200.0
    heights_m: float = 100.0
    decoys: int = 9  # chance-level test (needs >= 9 to be powered); 0 switches it off
    decoy_pad: str = "1h"
    explore: bool = False  # allow a single explained curve (slower, weaker evidence)
    sample_rate: int = 8000
    matching: str = "ridges"  # "ridges" (each ridge on its own) or "groups" (Stage 2 harmonic groups)
    tile_km: float = 0.0  # > 0: tiled country-scale search with this tile size (and a resumable checkpoint)
    tile_top: int = 4  # tiles refined in full in a tiled search


def _fetch_data(req: AnalysisRequest, t_lo, t_hi, remote: Remote | None, work: Path, say: Callable[[str], None]):
    """ADS-B table and height field, locally or via the remote machine."""
    box = parse_bbox(req.bbox)
    if remote is None:
        table, info = fetch_window(t_lo, t_hi, box, req.margin_km, req.instance, AdsbStore(), progress=say)
        dem = CopernicusDEM()
        heights = HeightField.from_dem(dem, _padded(box, req.margin_km), _heights_spacing(box, req.heights_m))
        return table, heights, info
    say(f"remote {remote.host}: fetching ADS-B (cached on the remote; only the filtered slice is copied back)")
    rpath = remote.temp_path(".parquet")
    out = remote.run(["fetch-adsb", "--time", t_lo.isoformat(), "--time-window", "0s", "--duration",
                      f"{(t_hi - t_lo).total_seconds():.0f}s", "--pad", "0s", "--bbox", req.bbox,
                      "--margin-km", str(req.margin_km), "--instance", req.instance, "--export", rpath])  # fmt: skip
    say("  " + "\n  ".join(ln for ln in out.splitlines() if "downloaded" in ln or "cache hit" in ln or "aircraft tracks" in ln))
    local = work / "adsb_slice.parquet"
    n = remote.fetch(rpath, local)
    say(f"  copied {n / 1e6:.2f} MB")
    hpath = remote.temp_path(".npz")
    remote.run(["dem-grid", "--bbox", req.bbox, "--spacing-m", f"{_heights_spacing(box, req.heights_m):.0f}", "--out", hpath])
    hlocal = work / "heights.npz"
    n = remote.fetch(hpath, hlocal)
    say(f"  height grid copied: {n / 1e6:.2f} MB")
    return pq.read_table(local), HeightField.load(hlocal), [{"remote": remote.host}]


def _heights_spacing(box, requested_m: float, max_nodes: float = 1.2e7) -> float:
    """Ground-height grid spacing: as requested, but coarser for a country so the grid stays a manageable size."""
    s, w, n, e = box
    area_m2 = (n - s) * 111_200.0 * (e - w) * 111_320.0 * math.cos(math.radians(0.5 * (s + n)))
    return max(requested_m, math.sqrt(area_m2 / max_nodes))


def _padded(box, margin_km):  # heights are only needed over the search bbox itself
    return box


def analyze(
    req: AnalysisRequest,
    out_dir: Path,
    remote: Remote | None = None,
    say: Callable[[str], None] = lambda m: None,
) -> tuple[LocateResult, dict]:
    t_begin = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = speed_of_sound(req.temp_c)

    say("1/4 audio -> Doppler curves")
    clip = ingest(req.source, out_dir, req.sample_rate)
    spec = compute_spectrogram(clip.samples, clip.sample_rate, SpectrogramConfig())
    extraction = extract_curves(spec, ridge_cfg=RidgeConfig(snr_threshold=req.snr), c=c, fit_groups=req.matching != "ridges")
    if req.matching == "ridges":
        hop = float(spec.times[1] - spec.times[0])
        fit_cfg = FitConfig(c=c, corr_factor=max(1.0, spec.config.win_s / hop), df_hz=float(spec.freqs[1] - spec.freqs[0]))
        curves = curves_from_ridges(extraction.tracks, fit_cfg)
    else:
        curves = curves_from_extraction(extraction)
    say(f"  {len(extraction.tracks)} ridges, {len(extraction.fits)} groups, {len(curves)} curves for matching ({req.matching}; {clip.duration:.0f} s of audio)")
    summary: dict = {
        "audio": {"file": str(clip.wav_path), "duration_s": clip.duration, "speed_of_sound_mps": c},
        "extraction": extraction.to_dict(),
        "curves_used": [
            {"label": c.label, "n_points": len(c.t), "t_start_s": float(c.t.min()), "t_end_s": float(c.t.max()),
             "hint_t_emit_cpa_s": c.t_emit_cpa, "hint_speed_mps": c.speed, "hint_distance_m": c.distance,
             "time_sigma_s": c.time_sigma_s, "flags": list(c.flags)}
            for c in curves
        ],
        "matching": req.matching,
        "adsb_license": LICENSE,
    }
    if not curves:
        res = LocateResult([], "no_confident_match", ["no usable Doppler curves were extracted from the audio"],
                           (None, None, None), {})  # type: ignore[arg-type]
        summary["result"] = res.to_dict()
        summary["limitations"] = LIMITATIONS
        (out_dir / "analysis.json").write_text(json.dumps(summary, indent=2))
        return res, summary

    t0 = parse_time(req.time)
    w = parse_duration(req.time_window)
    pad = parse_duration(req.pad)
    extra = parse_duration(req.decoy_pad) if req.decoys > 0 else 0.0
    t_lo = t0 - timedelta(seconds=w + pad + extra)
    t_hi = t0 + timedelta(seconds=w + clip.duration + pad + extra)
    say(f"2/4 ADS-B + ground heights for {t_lo:%Y-%m-%d %H:%M}Z .. {t_hi:%H:%M}Z")
    table, heights, info = _fetch_data(req, t_lo, t_hi, remote, out_dir, say)
    tracks = tracks_from_table(table)
    say(f"  {len(tracks)} aircraft tracks")
    summary["adsb"] = {"n_tracks": len(tracks), "days": info}

    say("3/4 location search")
    cfg = SearchConfig(c=c, fine_m=req.fine_m, min_consistent=1 if req.explore else 0)
    if req.tile_km > 0:
        tcfg = TileConfig(tile_km=req.tile_km, top_tiles=req.tile_top)
        locator = CountryLocator(tracks, parse_bbox(req.bbox), heights, cfg, tcfg, checkpoint=out_dir / "checkpoint.jsonl", progress=say)
        say(f"  tiled search: {len(locator.tiles)} tiles of ~{req.tile_km:.0f} km (resumable: {out_dir / 'checkpoint.jsonl'})")
        res = locator.locate(curves, t0.timestamp(), w, decoys=req.decoys)
    else:
        locator = Locator(tracks, parse_bbox(req.bbox), heights, cfg)
        res = locator.locate(curves, t0.timestamp(), w, decoys=req.decoys)
    summary["config"] = asdict(cfg)
    summary["result"] = res.to_dict()
    summary["limitations"] = LIMITATIONS
    outputs: dict[str, str] = {}
    if res.candidates:
        box = parse_bbox(req.bbox)
        outputs["map"] = str(write_map(out_dir / "map.html", res, tracks, box))
        matches = predicted_curves(res.candidates[0], curves, tracks, heights, t0.timestamp(), c)
        plot = save_match_plot(out_dir / "match_curves.png", matches, title=f"Observed ridges vs predicted curves at candidate #1 ({res.verdict})")
        if plot:
            outputs["match_plot"] = str(plot)
        summary["best_match_curves"] = [{k: m[k] for k in ("label", "flight", "icao", "rms_hz", "coverage")} for m in matches]
    summary["outputs"] = outputs
    summary["runtime_s"] = round(time.perf_counter() - t_begin, 1)
    (out_dir / "analysis.json").write_text(json.dumps(summary, indent=2, default=float))
    say(f"4/4 done in {summary['runtime_s']} s")
    return res, summary
