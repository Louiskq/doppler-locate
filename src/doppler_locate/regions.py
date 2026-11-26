"""Rough bounding boxes of countries ('south,west,north,east'), for `--country`.

These are boxes, not borders: they include sea and bits of neighbouring countries, which only costs
a little search time. Mainland extents; far-flung territories are left out. For anything else, or a
tighter region, pass `--bbox`.
"""

from __future__ import annotations

COUNTRY_BBOX: dict[str, tuple[float, float, float, float]] = {
    "IE": (51.3, -10.7, 55.5, -5.9),
    "GB": (49.8, -8.7, 60.9, 1.8),
    "FR": (41.3, -5.2, 51.1, 9.6),
    "DE": (47.2, 5.8, 55.1, 15.1),
    "NL": (50.7, 3.3, 53.6, 7.3),
    "BE": (49.5, 2.5, 51.6, 6.5),
    "LU": (49.4, 5.7, 50.2, 6.6),
    "CH": (45.8, 5.9, 47.9, 10.6),
    "AT": (46.3, 9.5, 49.1, 17.2),
    "ES": (35.9, -9.5, 43.9, 3.4),
    "PT": (36.9, -9.6, 42.2, -6.1),
    "IT": (35.4, 6.6, 47.1, 18.6),
    "DK": (54.5, 8.0, 57.8, 12.7),
    "SE": (55.3, 10.9, 69.1, 24.2),
    "NO": (57.9, 4.5, 71.2, 31.2),
    "FI": (59.7, 20.5, 70.1, 31.6),
    "PL": (49.0, 14.1, 54.9, 24.2),
    "CZ": (48.5, 12.0, 51.1, 18.9),
    "US-CONTIGUOUS": (24.4, -125.0, 49.4, -66.9),
}


def country_bbox(code: str) -> str:
    """'IE' -> 'south,west,north,east' text."""
    key = code.strip().upper()
    if key not in COUNTRY_BBOX:
        raise ValueError(f"no built-in region for {code!r} (known: {', '.join(sorted(COUNTRY_BBOX))}); pass --bbox instead")
    return ",".join(str(v) for v in COUNTRY_BBOX[key])
