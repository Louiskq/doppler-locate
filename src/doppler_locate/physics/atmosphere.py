"""Atmospheric properties."""

from __future__ import annotations

import math


def speed_of_sound(temp_c: float = 15.0) -> float:
    """Speed of sound in dry air (m/s) at `temp_c` degrees Celsius (ideal gas, gamma=1.4)."""
    return 20.0468 * math.sqrt(temp_c + 273.15)
