"""Country-scale search: the same physics as `Locator`, run tile by tile.

A single `Locator` over a whole country would spend its time on places no flight came near. Here
  1. the region is cut into overlapping tiles (~60 km);
  2. *flight-first pruning*: for each tile only aircraft that were airborne at about the right time
     and came within audible reach of the tile are kept, so most tiles are dismissed at once;
  3. every surviving tile gets a quick scan (coarse -> fine grid, no refinement). Scans are written to
     a checkpoint file, so an interrupted run resumes where it stopped;
  4. only the best few tiles are refined in full, and other regions that fit nearly as well are
     reported as rivals (which makes a "likely" answer "ambiguous");
  5. the chance-level test repeats the *whole-region* scan with shifted clocks. Searching a country
     gives chance more places to produce a good fit than searching a town, so the decoys must search
     the same area, and the best score anywhere is what is compared.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..physics.geo import ecef_to_geodetic
from ..physics.track import AircraftTrack
from .geometry import KM_PER_DEG_LAT, HeightField, TrackGeometry
from .locate import LocateResult, Locator, ObservedCurve, SearchConfig, apply_chance_test, decoy_shifts

KM_PER_DEG_LON_EQ = 111.32
UNBOUNDED_FLAGS = {"poorly_constrained_distance", "distance_at_bound"}


@dataclass(frozen=True)
class TileConfig:
    tile_km: float = 60.0
    overlap_km: float = 12.0  # tiles are searched this much beyond their edge, so no optimum is cut in half
    reach_km: float = 40.0  # aircraft farther than this from a tile are ignored (nothing that far is audible)
    top_tiles: int = 4  # tiles refined in full
    rival_ratio: float = 1.2  # another region within this factor of the best score (plus the model-error floor, `sigma_floor_hz`) counts as a rival
    rival_sep_km: float = 15.0  # ... if it is at least this far away from the best candidate
    track_step_s: float = 10.0  # sampling of tracks for the pruning test


@dataclass
class Tile:
    index: int
    core: tuple[float, float, float, float]  # south, west, north, east
    search: tuple[float, float, float, float]  # core plus overlap, clipped to the region

    @property
    def centre(self) -> tuple[float, float]:
        return 0.5 * (self.core[0] + self.core[2]), 0.5 * (self.core[1] + self.core[3])


@dataclass
class TileScore:
    tile: int
    score: float  # best robust rms (Hz) of the quick scan; inf = nothing plausible in this tile
    n_tracks: int  # aircraft kept by the pruning
    seconds: float = 0.0


def make_tiles(bbox: tuple[float, float, float, float], tile_km: float, overlap_km: float) -> list[Tile]:
    """Tiles of about `tile_km` on a side covering `bbox` (equal-sized within each latitude row)."""
    s, w, n, e = bbox
    n_rows = max(1, math.ceil((n - s) * KM_PER_DEG_LAT / tile_km))
    dlat = (n - s) / n_rows
    pad_lat = overlap_km / KM_PER_DEG_LAT
    tiles: list[Tile] = []
    for r in range(n_rows):
        t_s, t_n = s + r * dlat, (n if r == n_rows - 1 else s + (r + 1) * dlat)
        coslat = math.cos(math.radians(0.5 * (t_s + t_n)))
        n_cols = max(1, math.ceil((e - w) * KM_PER_DEG_LON_EQ * coslat / tile_km))
        dlon = (e - w) / n_cols
        pad_lon = overlap_km / (KM_PER_DEG_LON_EQ * coslat)
        for c in range(n_cols):
            t_w, t_e = w + c * dlon, (e if c == n_cols - 1 else w + (c + 1) * dlon)
            search = (max(s, t_s - pad_lat), max(w, t_w - pad_lon), min(n, t_n + pad_lat), min(e, t_e + pad_lon))
            tiles.append(Tile(len(tiles), (t_s, t_w, t_n, t_e), search))
    return tiles


def km_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dy = (lat2 - lat1) * KM_PER_DEG_LAT
    dx = (lon2 - lon1) * KM_PER_DEG_LON_EQ * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return math.hypot(dx, dy)


class CountryLocator:
    def __init__(
        self,
        tracks: list[AircraftTrack],
        bbox: tuple[float, float, float, float],
        heights: HeightField,
        cfg: SearchConfig | None = None,
        tile_cfg: TileConfig | None = None,
        checkpoint: Path | str | None = None,
        progress: Callable[[str], None] | None = None,
    ):
        self.cfg, self.tc = cfg or SearchConfig(), tile_cfg or TileConfig()
        self.bbox, self.heights, self.tracks = bbox, heights, tracks
        self.say = progress or (lambda m: None)
        if not heights.covers(bbox):
            raise ValueError("the height field does not cover the search region")
        self.tiles = make_tiles(bbox, self.tc.tile_km, self.tc.overlap_km)
        self.geoms = [TrackGeometry(t) for t in tracks]  # built once and shared by every tile
        self._sample_tracks()
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self._done: dict[str, dict] = {}

    # ---- flight-first pruning
    def _sample_tracks(self) -> None:
        """Coarse (time, lat, lon) samples of every track, for the cheap 'was it near this tile' test."""
        step = max(1, round(self.tc.track_step_s / 1.0))  # geometries are sampled at 1 s
        ts, las, los, ids = [], [], [], []
        for i, g in enumerate(self.geoms):
            ok = g.valid[::step]
            if not ok.any():
                continue
            la, lo, _ = ecef_to_geodetic(g.pos[::step][ok])
            ts.append(g.te[::step][ok])
            las.append(la)
            los.append(lo)
            ids.append(np.full(len(la), i))
        cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dtype=dt)  # noqa: E731
        self._pt_t, self._pt_lat, self._pt_lon, self._pt_id = cat(ts, float), cat(las, float), cat(los, float), cat(ids, int)

    def _reach_m(self, curves: list[ObservedCurve]) -> float:
        cfg = self.cfg
        reach = self.tc.reach_km * 1000.0
        if any(UNBOUNDED_FLAGS & set(c.flags) for c in curves):
            return reach
        return min(reach, max(c.distance for c in curves) * cfg.dist_tol + 3000.0)

    def _time_window(self, curves: list[ObservedCurve], T0: float, W: float) -> tuple[float, float]:
        slack = max(self.cfg.delta_slack_s, max(c.time_sigma_s for c in curves)) + 30.0
        return T0 + min(c.t_emit_cpa for c in curves) - W - slack, T0 + max(c.t_emit_cpa for c in curves) + W + slack

    def relevant_tracks(self, tile: Tile, curves: list[ObservedCurve], T0: float, W: float) -> list[int]:
        """Indices of aircraft that were up at about the right time and passed within reach of the tile."""
        s, w, n, e = tile.search
        reach_km = self._reach_m(curves) / 1000.0 + self.tc.track_step_s * 0.3  # a track sample can be ~3 km before the closest point
        pad_lat = reach_km / KM_PER_DEG_LAT
        pad_lon = reach_km / (KM_PER_DEG_LON_EQ * max(math.cos(math.radians(max(abs(s), abs(n)))), 0.05))
        t_lo, t_hi = self._time_window(curves, T0, W)
        m = (
            (self._pt_t >= t_lo) & (self._pt_t <= t_hi)
            & (self._pt_lat >= s - pad_lat) & (self._pt_lat <= n + pad_lat)
            & (self._pt_lon >= w - pad_lon) & (self._pt_lon <= e + pad_lon)
        )  # fmt: skip
        return sorted({int(i) for i in self._pt_id[m]})

    # ---- one tile
    def _tile_locator(self, tile: Tile, ids: list[int]) -> Locator:
        return Locator([self.tracks[i] for i in ids], tile.search, self.heights.subset(tile.search), self.cfg,
                       geoms=[self.geoms[i] for i in ids])  # fmt: skip

    def _tile_search(self, tile: Tile, curves, T0, W, refine: bool) -> tuple[LocateResult | None, int]:
        ids = self.relevant_tracks(tile, curves, T0, W)
        if not ids:
            return None, 0
        return self._tile_locator(tile, ids).search(curves, T0, W, refine=refine), len(ids)

    # ---- checkpointed scan
    def signature(self, curves: list[ObservedCurve], T0: float, W: float) -> str:
        parts = [repr(self.bbox), repr(asdict(self.tc)), repr(asdict(self.cfg)), repr((T0, W)), repr(len(self.tracks)),
                 repr(round(sum(float(t.t[-1] - t.t[0]) for t in self.tracks)))]  # fmt: skip
        parts += [repr((c.label, len(c.t), round(float(c.f.sum()), 3), round(float(c.t.sum()), 3), c.t_emit_cpa)) for c in curves]
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    def _load_checkpoint(self) -> None:
        self._done = {}
        if self.checkpoint is not None and self.checkpoint.exists():
            for line in self.checkpoint.read_text().splitlines():
                try:
                    rec = json.loads(line)
                    self._done[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue  # a half-written last line after an interruption

    def _save(self, rec: dict) -> None:
        self._done[rec["key"]] = rec
        if self.checkpoint is not None:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with self.checkpoint.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")

    def scan(self, curves: list[ObservedCurve], T0: float, W: float, sig: str, tag: str = "real") -> list[TileScore]:
        """Quick (unrefined) search of every tile that has any plausible aircraft."""
        out: list[TileScore] = []
        n_resumed = 0
        for tile in self.tiles:
            key = f"{sig}|{tag}|{tile.index}"
            if key in self._done:
                r = self._done[key]
                out.append(TileScore(tile.index, r["score"] if r["score"] is not None else math.inf, r["n_tracks"], r["seconds"]))
                n_resumed += 1
                continue
            t0 = time.perf_counter()
            res, n_tr = self._tile_search(tile, curves, T0, W, refine=False)
            score = math.inf
            if res is not None and res.candidates:
                score = float(res.stats.get("best_grid_rms_hz", math.inf))
            dt = time.perf_counter() - t0
            self._save({"key": key, "score": score if math.isfinite(score) else None, "n_tracks": n_tr, "seconds": round(dt, 2)})
            out.append(TileScore(tile.index, score, n_tr, dt))
            if n_tr:
                self.say(f"  [{tag}] tile {tile.index + 1}/{len(self.tiles)}: {n_tr} aircraft, best {score:.2f} Hz ({dt:.0f} s)")
        if n_resumed:
            self.say(f"  [{tag}] resumed {n_resumed} of {len(self.tiles)} tiles from the checkpoint")
        return out

    # ---- full run
    def locate(self, curves: list[ObservedCurve], T0: float, W: float, decoys: int = 0) -> LocateResult:
        t_begin = time.perf_counter()
        if not curves:
            raise ValueError("need at least one observed curve")
        self._load_checkpoint()
        sig = self.signature(curves, T0, W)
        scores = self.scan(curves, T0, W, sig)
        live = sorted((s for s in scores if math.isfinite(s.score)), key=lambda s: s.score)
        stats: dict = {
            "region_tiles": len(self.tiles), "tiles_with_aircraft": sum(s.n_tracks > 0 for s in scores),
            "tiles_with_a_plausible_match": len(live), "tile_km": self.tc.tile_km, "signature": sig,
        }  # fmt: skip
        if not live:
            e = np.empty(0)
            stats["t_total_s"] = round(time.perf_counter() - t_begin, 1)
            return LocateResult([], "no_confident_match", ["no (flight, location) pair anywhere in the region is consistent with the curves"], (e, e, e), stats)

        real = live[0].score
        near = lambda x: self.tc.rival_ratio * x + self.cfg.sigma_floor_hz  # noqa: E731  quick-scan scores depend on grid alignment: allow the noise floor
        contenders = [s for s in live[: self.tc.top_tiles] if s.score <= near(real)]
        refined: list[tuple[Tile, LocateResult]] = []
        for s in contenders:
            tile = self.tiles[s.tile]
            self.say(f"refining tile {tile.index + 1} (scan score {s.score:.2f} Hz)")
            res, _ = self._tile_search(tile, curves, T0, W, refine=True)
            if res is not None and res.candidates:
                refined.append((tile, res))
        if not refined:
            e = np.empty(0)
            stats["t_total_s"] = round(time.perf_counter() - t_begin, 1)
            return LocateResult([], "no_confident_match", ["the best tiles produced no candidate on refinement"], (e, e, e), stats)
        refined.sort(key=lambda tr: tr[1].candidates[0].score_hz)
        best_tile, res = refined[0]
        b = res.candidates[0]
        rivals = []
        for tile, other in refined[1:]:
            c = other.candidates[0]
            if c.score_hz <= near(b.score_hz) and km_between(b.lat, b.lon, c.lat, c.lon) >= self.tc.rival_sep_km:
                rivals.append({"lat": c.lat, "lon": c.lon, "score_hz": c.score_hz, "rms_hz": c.rms_hz, "tile": tile.index,
                               "flights": [f["callsign"] or f["icao"] for f in c.flights if f["explained"]],
                               "km_from_best": round(km_between(b.lat, b.lon, c.lat, c.lon), 1)})  # fmt: skip
        stats.update(res.stats)
        stats["best_tile"] = best_tile.index
        stats["best_grid_rms_hz"] = real
        stats["rival_regions"] = rivals
        stats["top_tiles"] = [{"tile": s.tile, "centre": [round(x, 3) for x in self.tiles[s.tile].centre], "score_hz": round(s.score, 3)} for s in live[:10]]
        res.stats = stats
        if rivals:
            where = "; ".join(f"{r['lat']:.3f}, {r['lon']:.3f} ({r['km_from_best']:.0f} km away)" for r in rivals[:3])
            res.reasons.append(f"{len(rivals)} other region(s) fit about as well: {where}")
            if res.verdict == "likely":
                res.verdict = "ambiguous"

        stale = "; not tested against chance (use decoys >= 9)"
        if decoys > 0:
            res.reasons = [r.replace(stale, "") for r in res.reasons]
        if decoys > 0 and res.verdict != "no_confident_match":
            shifts = decoy_shifts(self.tracks, T0, W, decoys)
            self.say(f"chance test: scanning the whole region at {len(shifts)} shifted clocks")
            best = []
            for sft in shifts:
                dscan = self.scan(curves, T0 + sft, W, sig, tag=f"decoy{sft:+.0f}")
                best.append(min((s.score for s in dscan), default=math.inf))
            apply_chance_test(res, real, shifts, best)
        stats["t_total_s"] = round(time.perf_counter() - t_begin, 1)
        return res
