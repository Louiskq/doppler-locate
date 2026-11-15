"""Small parsers for command-line times, durations and bounding boxes."""

from __future__ import annotations

import re
from datetime import UTC, datetime

_DUR = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)\s*$", re.IGNORECASE)
_UNIT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_time(text: str) -> datetime:
    """ISO-8601 time -> timezone-aware UTC datetime. A missing zone is read as UTC."""
    t = text.strip().replace("Z", "+00:00").replace("z", "+00:00")
    dt = datetime.fromisoformat(t)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def parse_duration(text: str) -> float:
    """'30m', '2h', '90s', '1.5h' -> seconds."""
    m = _DUR.match(text)
    if not m:
        raise ValueError(f"bad duration {text!r}; expected e.g. 30m, 2h, 90s")
    return float(m.group(1)) * _UNIT[m.group(2).lower()]


def parse_bbox(text: str) -> tuple[float, float, float, float]:
    """'south,west,north,east' in degrees -> tuple, validated."""
    try:
        s, w, n, e = (float(x) for x in text.split(","))
    except ValueError as err:
        raise ValueError(f"bad bbox {text!r}; expected 'south,west,north,east'") from err
    if not (-90 <= s < n <= 90 and -180 <= w <= 180 and -180 <= e <= 180):
        raise ValueError(f"bbox {text!r} out of range (need -90<=south<north<=90, lon in [-180,180])")
    return s, w, n, e
