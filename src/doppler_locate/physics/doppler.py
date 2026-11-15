"""Forward Doppler model: what an observer hears from an aircraft on a known track.

For reception time t_rx the emission time t_e solves, exactly,

    |r_obs - r_ac(t_e) - w (t_rx - t_e)| = c (t_rx - t_e)

(w = uniform wind vector; w = 0 gives the plain retarded-time equation) and the received
frequency is

    f_rx / f0 = (c + n.w) / (c - n.(v_ac - w)),   n = unit vector, source -> observer (air frame)

which reduces to f0 c / (c - v_radial) without wind. The solve is Newton's method; the aircraft
path is the cubic Hermite interpolant of the ADS-B samples (see `track.py`). Observers are
independent, so many candidate locations are evaluated in parallel by one numba kernel.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .geo import enu_to_ecef_vector, geodetic_to_ecef
from .track import AircraftTrack

_MAX_ITER = 12
_TOL_S = 1e-9
_EPS = 2.220446049250313e-16


@njit(cache=True)
def _hermite(tq, j, t, p, v):
    h = t[j + 1] - t[j]
    s = (tq - t[j]) / h
    s2, s3 = s * s, s * s * s
    h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
    d0, d1, d2, d3 = (6 * s2 - 6 * s) / h, 3 * s2 - 4 * s + 1, -(6 * s2 - 6 * s) / h, 3 * s2 - 2 * s
    px = h00 * p[j, 0] + h10 * h * v[j, 0] + h01 * p[j + 1, 0] + h11 * h * v[j + 1, 0]
    py = h00 * p[j, 1] + h10 * h * v[j, 1] + h01 * p[j + 1, 1] + h11 * h * v[j + 1, 1]
    pz = h00 * p[j, 2] + h10 * h * v[j, 2] + h01 * p[j + 1, 2] + h11 * h * v[j + 1, 2]
    vx = d0 * p[j, 0] + d1 * v[j, 0] + d2 * p[j + 1, 0] + d3 * v[j + 1, 0]
    vy = d0 * p[j, 1] + d1 * v[j, 1] + d2 * p[j + 1, 1] + d3 * v[j + 1, 1]
    vz = d0 * p[j, 2] + d1 * v[j, 2] + d2 * p[j + 1, 2] + d3 * v[j + 1, 2]
    return px, py, pz, vx, vy, vz


@njit(cache=True)
def _segment(tq, t):
    j = np.searchsorted(t, tq, side="right") - 1
    return min(max(j, 0), t.shape[0] - 2)


@njit(parallel=True, cache=True)
def _kernel(obs, t_rx, t_off, t, p, v, seg_ok, c, w0, w1, w2, out_ratio, out_te):
    n_obs, m = obs.shape[0], t_rx.shape[0]
    n = t.shape[0]
    for k in prange(n_obs):
        ox, oy, oz = obs[k, 0], obs[k, 1], obs[k, 2]
        for i in range(m):
            tr = t_rx[i] + t_off[k]
            tc = min(max(tr, t[0]), t[n - 1])
            j = _segment(tc, t)
            px, py, pz, vx, vy, vz = _hermite(tc, j, t, p, v)
            te = tr - np.sqrt((ox - px) ** 2 + (oy - py) ** 2 + (oz - pz) ** 2) / c
            converged = False
            nx = ny = nz = 0.0
            for _ in range(_MAX_ITER):
                tc = min(max(te, t[0]), t[n - 1])
                j = _segment(tc, t)
                px, py, pz, vx, vy, vz = _hermite(tc, j, t, p, v)
                tau = tr - te
                dx, dy, dz = ox - px - w0 * tau, oy - py - w1 * tau, oz - pz - w2 * tau
                dist = np.sqrt(dx * dx + dy * dy + dz * dz)
                nx, ny, nz = dx / dist, dy / dist, dz / dist
                g = dist - c * tau
                gp = c - (nx * (vx - w0) + ny * (vy - w1) + nz * (vz - w2))
                step = g / gp
                te -= step
                # convergence floor: doubles near 1.8e9 (Unix epoch seconds) resolve only ~2e-7 s
                if abs(step) < max(_TOL_S, 16.0 * _EPS * max(abs(te), abs(tr))):
                    converged = True
                    break
            tc = te
            ok = converged and tc >= t[0] and tc <= t[n - 1]
            if ok:
                j = _segment(tc, t)
                px, py, pz, vx, vy, vz = _hermite(tc, j, t, p, v)
                tau = tr - te
                dx, dy, dz = ox - px - w0 * tau, oy - py - w1 * tau, oz - pz - w2 * tau
                dist = np.sqrt(dx * dx + dy * dy + dz * dz)
                nx, ny, nz = dx / dist, dy / dist, dz / dist
                ok = seg_ok[j]
            if ok:
                num = c + nx * w0 + ny * w1 + nz * w2
                den = c - (nx * (vx - w0) + ny * (vy - w1) + nz * (vz - w2))
                out_ratio[k, i] = num / den
                out_te[k, i] = te
            else:
                out_ratio[k, i] = np.nan
                out_te[k, i] = np.nan


class ForwardResult(NamedTuple):
    ratio: np.ndarray  # (n_obs, m) received / source frequency; NaN where undefined
    t_emit: np.ndarray  # (n_obs, m) emission times; NaN where undefined


def observer_ecef(lat_deg, lon_deg, ground_height_m, ear_height_m: float = 1.5) -> np.ndarray:
    """ECEF position of a listener. `ground_height_m` is *ellipsoidal* (see `dem.py`)."""
    return geodetic_to_ecef(lat_deg, lon_deg, np.asarray(ground_height_m, float) + ear_height_m)


def wind_ecef(lat_deg: float, lon_deg: float, east_mps: float, north_mps: float, up_mps: float = 0.0):
    """Uniform wind (the direction the air moves *towards*) as an ECEF vector."""
    return enu_to_ecef_vector(lat_deg, lon_deg, [east_mps, north_mps, up_mps])


def predict_ratio(
    track: AircraftTrack,
    observers_ecef,
    t_rx,
    c: float = 343.0,
    wind=(0.0, 0.0, 0.0),
    t_offsets=None,
) -> ForwardResult:
    """Received/source frequency ratio for each observer (rows) and reception time (columns).

    `t_offsets` (one per observer, default 0) is added to `t_rx` for that observer, so candidates
    with different clock-offset hypotheses can share one call (and one set of relative times).
    """
    obs = np.ascontiguousarray(np.atleast_2d(np.asarray(observers_ecef, dtype=float)))
    if obs.shape[1] != 3:
        raise ValueError("observers_ecef must have shape (3,) or (K, 3)")
    t_rx = np.ascontiguousarray(np.atleast_1d(np.asarray(t_rx, dtype=float)))
    w = np.asarray(wind, dtype=float)
    n_obs = obs.shape[0]
    t_off = np.zeros(n_obs) if t_offsets is None else np.ascontiguousarray(np.broadcast_to(np.asarray(t_offsets, float), (n_obs,)))
    ratio = np.empty((obs.shape[0], t_rx.shape[0]))
    t_emit = np.empty_like(ratio)
    _kernel(
        obs, t_rx, t_off, np.ascontiguousarray(track.t), np.ascontiguousarray(track.pos),
        np.ascontiguousarray(track.vel), np.ascontiguousarray(track.seg_ok),
        float(c), float(w[0]), float(w[1]), float(w[2]), ratio, t_emit,
    )  # fmt: skip
    return ForwardResult(ratio, t_emit)
