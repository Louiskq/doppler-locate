"""Analytic Doppler model for a straight, constant-speed flyover.

Observer at the origin; the source moves along a straight line at constant speed v whose
closest point to the observer is at (slant) distance d, reached at emission time t0.
Retarded time is solved exactly:  c (t_rx - t_e) = sqrt(d^2 + v^2 (t_e - t0)^2).

This is the *fitting* model for Stage 2. The full geodesic/ADS-B forward model (Stage 3)
generalises it to real tracks.
"""

from __future__ import annotations

import numpy as np


def emission_time(t_rx, t0: float, v: float, d: float, c: float = 343.0):
    """Emission time t_e for each reception time t_rx (v < c required)."""
    s = np.asarray(t_rx, dtype=float) - t0
    c2, v2 = c * c, v * v
    root = np.sqrt(c2 * v2 * s * s + (c2 - v2) * d * d)
    return t0 + (c2 * s - root) / (c2 - v2)


def received_frequency(t_rx, t0: float, v: float, d: float, f0: float, c: float = 343.0):
    """Received frequency at reception time t_rx for a source of frequency f0.

    f_rx = f0 / (1 + v_r / c), v_r = d(range)/d(t_e) (positive when receding).
    """
    t_rx = np.asarray(t_rx, dtype=float)
    te = emission_time(t_rx, t0, v, d, c)
    rng = c * (t_rx - te)
    v_r = v * v * (te - t0) / rng
    return f0 / (1.0 + v_r / c)


def heard_cpa_time(t0: float, d: float, c: float = 343.0) -> float:
    """Reception time of the sound emitted at closest approach (= t0 + d / c)."""
    return t0 + d / c
