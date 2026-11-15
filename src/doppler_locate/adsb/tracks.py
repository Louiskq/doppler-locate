"""Turn an ADS-B point table into `AircraftTrack`s in SI units with ellipsoidal heights."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pyarrow as pa

from ..physics.dem import geoid_undulation
from ..physics.track import AircraftTrack

FT = 0.3048
KT = 1852.0 / 3600.0
FPM = FT / 60.0
DEFAULT_SOURCES = frozenset({"adsb_icao", "adsb_icao_nt", "adsr_icao", "mlat"})


def ellipsoidal_height_m(alt_baro_ft, alt_geom_ft, lat, lon, t) -> tuple[np.ndarray, str, float]:
    """Height above the WGS84 ellipsoid for each point, plus how it was obtained.

    ADS-B geometric altitude is already ellipsoidal. Where it is missing at some points it is
    reconstructed as baro + (geom - baro) interpolated in time (the offset varies slowly with
    pressure). With no geometric altitude at all we fall back to barometric altitude plus the
    EGM2008 geoid height, which can be off by ~100 m (unknown QNH): flagged `baro+geoid`.
    Returns (heights_m, source, geom_fraction); heights are NaN where nothing can be inferred.
    """
    baro, geom = np.asarray(alt_baro_ft, float) * FT, np.asarray(alt_geom_ft, float) * FT
    known = np.isfinite(geom)
    frac = float(known.mean()) if len(known) else 0.0
    both = known & np.isfinite(baro)
    if known.any():
        if both.any():
            fill = baro + np.interp(t, t[both], (geom - baro)[both])
            h = np.where(known, geom, fill)
        else:
            h = np.where(known, geom, np.interp(t, t[known], geom[known]))
        return h, ("geom" if frac >= 0.9 else "geom_filled"), frac
    if np.isfinite(baro).any():
        n = float(geoid_undulation(float(np.mean(lat)), float(np.mean(lon))))
        return baro + n, "baro+geoid", 0.0
    return np.full(len(t), np.nan), "none", 0.0


def tracks_from_table(
    table: pa.Table,
    allowed_sources: frozenset[str] | None = DEFAULT_SOURCES,
    max_gap_s: float = 60.0,
    min_points: int = 3,
) -> list[AircraftTrack]:
    """One `AircraftTrack` per aircraft (gaps longer than `max_gap_s` are unusable segments)."""
    if table.num_rows == 0:
        return []
    c = {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}
    if allowed_sources is not None:
        keep = np.isin(c["source"], list(allowed_sources))
        c = {k: v[keep] for k, v in c.items()}
    out: list[AircraftTrack] = []
    for icao in np.unique(c["icao"]):
        m = c["icao"] == icao
        order = np.argsort(c["t"][m], kind="stable")
        g = {k: v[m][order] for k, v in c.items()}
        h, alt_source, frac = ellipsoidal_height_m(g["alt_baro_ft"], g["alt_geom_ft"], g["lat"], g["lon"], g["t"])
        ok = np.isfinite(h) & np.isfinite(g["lat"]) & np.isfinite(g["lon"])
        if ok.sum() < min_points:
            continue
        rate = np.where(np.isfinite(g["geom_rate_fpm"]), g["geom_rate_fpm"], g["baro_rate_fpm"])
        names = [s for s in g["callsign"][ok] if s]
        track = AircraftTrack.from_adsb(
            g["t"][ok], g["lat"][ok], g["lon"][ok], h[ok],
            gs_mps=g["gs_kt"][ok] * KT, track_deg=g["track_deg"][ok],
            vrate_mps=np.nan_to_num(rate[ok]) * FPM, max_gap_s=max_gap_s,
            icao=str(icao), callsign=Counter(names).most_common(1)[0][0] if names else None,
        )  # fmt: skip
        meta = {
            "alt_source": alt_source,
            "alt_geom_fraction": frac,
            "sources": sorted(set(g["source"][ok])),
            "type": next((x for x in g["type"][ok] if x), None),
            "registration": next((x for x in g["reg"][ok] if x), None),
            "velocity_consistency": track.velocity_consistency(),
        }
        out.append(replace(track, meta=meta))
    return out
