"""adsb.lol historical ADS-B (globe_history releases on GitHub; licence ODbL 1.0).

One release per UTC day per instance, split into `.tar.aa`, `.tar.ab`, ... parts. The tar holds
`heatmap/` (binary point cloud, unused here) and `traces/<xx>/trace_full_<icao>.json`, one gzip'd
JSON file per aircraft in readsb's trace format. There is no index, so a day must be streamed
sequentially (~3 GB, a few minutes of CPU); everything outside the requested time/area is dropped
as soon as each aircraft is parsed, so memory stays small and nothing large is written to disk.

Trace point layout (verified on real data):
  [seconds_after_file_timestamp, lat, lon, alt_baro_ft|"ground", gs_kt, track_deg, flags,
   baro_rate_fpm, aircraft_details|None, source, alt_geom_ft, geom_rate_fpm, ias, roll]
flags: 1 = stale position, 2 = start of a new leg, 4 = rate is geometric, 8 = altitude geometric.
"""

from __future__ import annotations

import gzip
import json
import os
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from operator import itemgetter

import numpy as np
import orjson
import pyarrow as pa

from .http import PartsStream

LICENSE = "ODbL 1.0 (https://opendatacommons.org/licenses/odbl/1-0/); (c) adsb.lol contributors"
USER_AGENT = "doppler-locate/0.1"
STALE, NEW_LEG = 1, 2

SCHEMA = pa.schema(
    [
        ("icao", pa.string()), ("callsign", pa.string()), ("reg", pa.string()), ("type", pa.string()),
        ("t", pa.float64()), ("lat", pa.float64()), ("lon", pa.float64()),
        ("alt_baro_ft", pa.float64()), ("alt_geom_ft", pa.float64()),
        ("gs_kt", pa.float64()), ("track_deg", pa.float64()),
        ("baro_rate_fpm", pa.float64()), ("geom_rate_fpm", pa.float64()),
        ("flags", pa.int16()), ("source", pa.string()), ("on_ground", pa.bool_()),
    ]
)  # fmt: skip


class ReleaseNotFound(RuntimeError):
    pass


@dataclass(frozen=True)
class Part:
    name: str
    url: str
    size: int | None


@dataclass(frozen=True)
class Query:
    """What to keep from a day's traces. `bbox` is (south, west, north, east) and is used as given
    (callers add any audibility margin)."""

    t_start: float  # UTC epoch seconds
    t_end: float
    bbox: tuple[float, float, float, float]
    drop_stale: bool = True
    drop_ground: bool = True


def release_tag(day: date, instance: str = "prod-0") -> str:
    return f"v{day:%Y.%m.%d}-planes-readsb-{instance}"


def _get_json(url: str):
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.load(r)


def list_parts(day: date, instance: str = "prod-0") -> list[Part]:
    """The ordered tar parts of a day's release (via the GitHub API; probes URLs if rate-limited)."""
    tag = release_tag(day, instance)
    repo = f"adsblol/globe_history_{day.year}"
    try:
        rel = _get_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
        assets = sorted((a for a in rel["assets"] if ".tar." in a["name"]), key=lambda a: a["name"])
        if not assets:
            raise ReleaseNotFound(f"release {tag} has no tar parts")
        return [Part(a["name"], a["browser_download_url"], int(a["size"])) for a in assets]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ReleaseNotFound(f"no release {tag} in {repo}") from e
        if e.code not in (403, 429):
            raise
    parts: list[Part] = []  # API rate-limited: probe .aa, .ab, ... directly
    for i in range(26):
        name = f"{tag}.tar.a{chr(ord('a') + i)}"
        url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                parts.append(Part(name, url, int(r.headers.get("Content-Length", 0)) or None))
        except urllib.error.HTTPError as e2:
            if e2.code == 404:
                break
            raise
    if not parts:
        raise ReleaseNotFound(f"no release {tag} in {repo}")
    return parts


def _decode(raw: bytes) -> dict:
    return orjson.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


_T, _LAT, _LON = itemgetter(0), itemgetter(1), itemgetter(2)


def _num(x) -> float:
    return float(x) if isinstance(x, (int, float)) else np.nan


def select_points(trace: dict, q: Query) -> dict | None:
    """Rows of one aircraft inside the query (plus one neighbour either side for interpolation)."""
    tr = trace["trace"]
    n = len(tr)
    if n < 2:
        return None
    base = float(trace["timestamp"])
    off = np.fromiter(map(_T, tr), float, n)
    in_time = (off + base >= q.t_start) & (off + base <= q.t_end)
    if not in_time.any():
        return None
    s, w, north, e = q.bbox
    lat = np.fromiter(map(_LAT, tr), float, n)
    lon = np.fromiter(map(_LON, tr), float, n)
    in_lon = (lon >= w) & (lon <= e) if w <= e else (lon >= w) | (lon <= e)
    hit = in_time & (lat >= s) & (lat <= north) & in_lon
    if not hit.any():
        return None
    keep = hit.copy()  # one neighbour each side so the interpolant is defined at the region edge
    keep[1:] |= hit[:-1]
    keep[:-1] |= hit[1:]
    idx = np.nonzero(keep)[0]
    pts = [tr[i] for i in idx]

    flags = np.array([int(p[6]) if isinstance(p[6], (int, float)) else 0 for p in pts], dtype=np.int16)
    ground = np.array([p[3] == "ground" for p in pts])
    ok = np.ones(len(pts), bool)
    if q.drop_stale:
        ok &= (flags & STALE) == 0
    if q.drop_ground:
        ok &= ~ground
    if ok.sum() < 2:
        return None

    # callsign: forward-fill the latest 'flight' seen in the aircraft details up to each point
    first = int(idx[0])
    callsign: list[str | None] = [None] * len(pts)
    last, j = None, 0
    for i in range(min(first, n)):  # earlier details still apply
        d = tr[i][8]
        if d and d.get("flight"):
            last = d["flight"].strip() or last
    for i in range(first, int(idx[-1]) + 1):
        d = tr[i][8]
        if d and d.get("flight"):
            last = d["flight"].strip() or last
        if j < len(idx) and idx[j] == i:
            callsign[j] = last
            j += 1

    def col(k: int) -> np.ndarray:
        return np.array([_num(p[k]) if len(p) > k else np.nan for p in pts])

    sel = np.nonzero(ok)[0]
    return {
        "icao": [trace["icao"]] * len(sel),
        "callsign": [callsign[i] for i in sel],
        "reg": [trace.get("r")] * len(sel),
        "type": [trace.get("t")] * len(sel),
        "t": (base + off[idx])[sel],
        "lat": lat[idx][sel],
        "lon": lon[idx][sel],
        "alt_baro_ft": col(3)[sel],
        "alt_geom_ft": col(10)[sel],
        "gs_kt": col(4)[sel],
        "track_deg": col(5)[sel],
        "baro_rate_fpm": col(7)[sel],
        "geom_rate_fpm": col(11)[sel],
        "flags": flags[sel],
        "source": [str(pts[i][9]) for i in sel],
        "on_ground": ground[sel],
    }


def extract_from_stream(
    fileobj, query: Query, progress: Callable[[str], None] | None = None, progress_every: int = 5000
) -> pa.Table:
    """Stream a day's tar from `fileobj`, keeping only points inside `query`."""
    cols: dict[str, list] = {f.name: [] for f in SCHEMA}
    n_seen = n_kept = 0
    t0 = time.time()
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for m in tf:
            if not (m.isfile() and m.name.rsplit("/", 1)[-1].startswith("trace_full_")):
                continue
            n_seen += 1
            try:
                trace = _decode(tf.extractfile(m).read())
                rows = select_points(trace, query)
            except (OSError, ValueError, KeyError):  # corrupt member: skip, never abort a day
                rows = None
            if rows is not None:
                n_kept += 1
                for k, v in rows.items():
                    cols[k].append(np.asarray(v) if not isinstance(v, list) else v)
            if progress and n_seen % progress_every == 0:
                progress(f"  {n_seen} aircraft scanned, {n_kept} kept, {time.time() - t0:.0f} s")
    arrays = []
    for f in SCHEMA:
        parts = cols[f.name]
        if not parts:
            arrays.append(pa.array([], type=f.type))
        elif isinstance(parts[0], np.ndarray):
            arrays.append(pa.array(np.concatenate(parts), type=f.type))
        else:
            arrays.append(pa.array([x for p in parts for x in p], type=f.type))
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def extract_day(
    day: date,
    query: Query,
    instance: str = "prod-0",
    progress: Callable[[str], None] | None = None,
) -> tuple[pa.Table, dict]:
    """Download (streaming) and filter one UTC day. Returns (table, provenance metadata)."""
    parts = list_parts(day, instance)
    if progress:
        progress(f"{release_tag(day, instance)}: {len(parts)} parts, {sum(p.size or 0 for p in parts) / 1e9:.2f} GB")
    stream = PartsStream([p.url for p in parts], [p.size for p in parts], USER_AGENT)
    t0 = time.time()
    table = extract_from_stream(stream, query, progress)
    meta = {
        "release_tag": release_tag(day, instance),
        "parts": [p.name for p in parts],
        "downloaded_bytes": stream.total,
        "resumes": stream.resumes,
        "seconds": round(time.time() - t0, 1),
        "license": LICENSE,
    }
    return table, meta
