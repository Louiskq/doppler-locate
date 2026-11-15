"""Parquet cache of filtered ADS-B extracts, with reuse of any extract that covers a request."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .adsb_lol import Query, extract_day

_DEFAULT_ROOT = Path(os.environ.get("DOPPLER_LOCATE_CACHE", "~/.cache/doppler-locate")).expanduser()


def expand_bbox(bbox: tuple[float, float, float, float], margin_km: float) -> tuple[float, float, float, float]:
    """Grow (south, west, north, east) by `margin_km` on every side (conservative in longitude)."""
    s, w, n, e = bbox
    dlat = margin_km / 111.2
    coslat = max(math.cos(math.radians(min(max(abs(s), abs(n)) + dlat, 89.0))), 0.05)
    dlon = min(margin_km / (111.32 * coslat), 180.0)
    return max(s - dlat, -90.0), max(w - dlon, -180.0), min(n + dlat, 90.0), min(e + dlon, 180.0)


def _covers(have: dict, want: dict) -> bool:
    hb, wb = have["bbox"], want["bbox"]
    return (
        hb[0] <= wb[0] and hb[1] <= wb[1] and hb[2] >= wb[2] and hb[3] >= wb[3]
        and have["t_start"] <= want["t_start"] and have["t_end"] >= want["t_end"]
        and have["drop_stale"] == want["drop_stale"] and have["drop_ground"] == want["drop_ground"]
    )  # fmt: skip


def filter_table(table: pa.Table, t_start: float, t_end: float, bbox) -> pa.Table:
    s, w, n, e = bbox
    t, lat, lon = (table[c].to_numpy() for c in ("t", "lat", "lon"))
    in_lon = (lon >= w) & (lon <= e) if w <= e else (lon >= w) | (lon <= e)
    mask = (t >= t_start) & (t <= t_end) & (lat >= s) & (lat <= n) & in_lon
    return table.filter(pa.array(mask))


class AdsbStore:
    def __init__(self, root: Path | str | None = None):
        self.root = (Path(root).expanduser() if root else _DEFAULT_ROOT) / "adsb"

    def _dir(self, instance: str, day: date) -> Path:
        return self.root / instance / f"{day:%Y-%m-%d}"

    def find(self, instance: str, day: date, request: dict) -> Path | None:
        d = self._dir(instance, day)
        for meta_path in sorted(d.glob("*.json")) if d.exists() else []:
            try:
                have = json.loads(meta_path.read_text())["request"]
            except (OSError, ValueError, KeyError):
                continue
            if _covers(have, request) and meta_path.with_suffix(".parquet").exists():
                return meta_path.with_suffix(".parquet")
        return None

    def save(self, instance: str, day: date, request: dict, table: pa.Table, provenance: dict) -> Path:
        d = self._dir(instance, day)
        d.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(json.dumps(request, sort_keys=True).encode()).hexdigest()[:12]
        tmp = d / f"{key}.parquet.part"
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(d / f"{key}.parquet")
        meta = {
            "request": request,
            "n_points": table.num_rows,
            "n_aircraft": len(set(table["icao"].to_pylist())),
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            **provenance,
        }
        (d / f"{key}.json").write_text(json.dumps(meta, indent=2))
        return d / f"{key}.parquet"


def _days(t_start: datetime, t_end: datetime):
    day = t_start.date()
    while day <= t_end.date():
        lo = datetime(day.year, day.month, day.day, tzinfo=UTC)
        yield day, max(t_start, lo).timestamp(), min(t_end, lo + timedelta(days=1)).timestamp()
        day += timedelta(days=1)


def fetch_window(
    t_start: datetime,
    t_end: datetime,
    bbox: tuple[float, float, float, float],
    margin_km: float = 40.0,
    instance: str = "prod-0",
    store: AdsbStore | None = None,
    drop_stale: bool = True,
    drop_ground: bool = True,
    progress: Callable[[str], None] | None = None,
    widen_s: float = 3600.0,
) -> tuple[pa.Table, list[dict]]:
    """ADS-B points within [t_start, t_end] (UTC) and `bbox` grown by `margin_km`.

    Returns (table, per-day info). Days already cached (by any covering extract) are not
    downloaded again. On a cache miss the extraction is widened by `widen_s` (hour-aligned,
    within the UTC day) because the whole day is streamed anyway; later requests for nearby
    times then hit the cache instead of re-downloading ~3 GB.
    """
    store = store or AdsbStore()
    wide = expand_bbox(bbox, margin_km)
    tables, info = [], []
    for day, lo, hi in _days(t_start, t_end):
        request = {
            "t_start": lo, "t_end": hi, "bbox": list(wide),
            "drop_stale": drop_stale, "drop_ground": drop_ground,
        }  # fmt: skip
        cached = store.find(instance, day, request)
        if cached is not None:
            table = filter_table(pq.read_table(cached), lo, hi, wide)
            info.append({"day": str(day), "cache": str(cached), "downloaded": False, "n_points": table.num_rows})
        else:
            day0 = datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()
            wlo = max(day0, math.floor((lo - widen_s) / 3600.0) * 3600.0)
            whi = min(day0 + 86400.0, math.ceil((hi + widen_s) / 3600.0) * 3600.0)
            request = {**request, "t_start": wlo, "t_end": whi}
            q = Query(wlo, whi, wide, drop_stale, drop_ground)
            t0 = time.time()
            table, prov = extract_day(day, q, instance, progress)
            path = store.save(instance, day, request, table, prov)
            table = filter_table(table, lo, hi, wide)
            info.append({"day": str(day), "cache": str(path), "downloaded": True, "n_points": table.num_rows, **prov})
            if progress:
                progress(f"  {day}: {table.num_rows} points kept, {time.time() - t0:.0f} s, cached at {path}")
        tables.append(table)
    return (pa.concat_tables(tables) if tables else pa.table({}, schema=tables[0].schema if tables else None)), info
