"""Search grid, ground-height field and closest-approach geometry for the location search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

from ..physics.geo import geodetic_to_ecef
from ..physics.track import AircraftTrack

KM_PER_DEG_LAT = 111.2


@dataclass(frozen=True)
class Grid:
    """Regular latitude/longitude grid with (approximately) metric spacing."""

    lat: np.ndarray
    lon: np.ndarray

    @classmethod
    def from_bbox(cls, bbox: tuple[float, float, float, float], spacing_m: float) -> Grid:
        s, w, n, e = bbox
        dlat = spacing_m / 1000.0 / KM_PER_DEG_LAT
        dlon = spacing_m / 1000.0 / (111.32 * math.cos(math.radians(0.5 * (s + n))))
        lat = s + dlat * np.arange(math.floor((n - s) / dlat) + 1)
        lon = w + dlon * np.arange(math.floor((e - w) / dlon) + 1)
        return cls(lat, lon)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.lat), len(self.lon)

    @property
    def spacing_m(self) -> float:
        return float(0.5 * ((self.lat[1] - self.lat[0]) * KM_PER_DEG_LAT * 1000.0
                            + (self.lon[1] - self.lon[0]) * 111320.0 * math.cos(math.radians(self.lat.mean()))))  # fmt: skip

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """(lat, lon) of every node, flattened row-major (lat rows)."""
        la, lo = np.meshgrid(self.lat, self.lon, indexing="ij")
        return la.ravel(), lo.ravel()


class HeightField:
    """Ground height above the WGS84 ellipsoid on a regular lat/lon grid, bilinear in between.

    Built where the DEM lives (the VM) and shipped as a small .npz, so the machine running the
    search never needs the multi-GB DEM tiles.
    """

    def __init__(self, lat: np.ndarray, lon: np.ndarray, h: np.ndarray):
        if h.shape != (len(lat), len(lon)):
            raise ValueError("height array shape must be (len(lat), len(lon))")
        self.lat, self.lon, self.h = np.asarray(lat, float), np.asarray(lon, float), np.asarray(h, float)

    @classmethod
    def constant(cls, height_m: float, bbox: tuple[float, float, float, float]) -> HeightField:
        s, w, n, e = bbox
        return cls(np.array([s - 1.0, n + 1.0]), np.array([w - 1.0, e + 1.0]), np.full((2, 2), float(height_m)))

    @classmethod
    def from_dem(cls, dem, bbox: tuple[float, float, float, float], spacing_m: float = 50.0) -> HeightField:
        """Sample a `CopernicusDEM` (orthometric + geoid) on a grid covering `bbox` plus a margin."""
        s, w, n, e = bbox
        pad = 2.0 * spacing_m / 1000.0 / KM_PER_DEG_LAT
        g = Grid.from_bbox((s - pad, w - pad, n + pad, e + pad), spacing_m)
        la, lo = g.mesh()
        # geoid undulation varies on ~100 km scales: sample it coarsely and interpolate
        from ..physics.dem import geoid_undulation

        gl = np.linspace(g.lat[0], g.lat[-1], 9)
        go = np.linspace(g.lon[0], g.lon[-1], 9)
        gla, glo = np.meshgrid(gl, go, indexing="ij")
        undul = HeightField(gl, go, geoid_undulation(gla.ravel(), glo.ravel()).reshape(9, 9))
        h = dem.elevation(la, lo) + undul.at(la, lo)
        return cls(g.lat, g.lon, h.reshape(g.shape))

    def at(self, lat, lon) -> np.ndarray:
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        fi = np.clip((lat - self.lat[0]) / (self.lat[-1] - self.lat[0]) * (len(self.lat) - 1), 0, len(self.lat) - 1 - 1e-9)
        fj = np.clip((lon - self.lon[0]) / (self.lon[-1] - self.lon[0]) * (len(self.lon) - 1), 0, len(self.lon) - 1 - 1e-9)
        i0, j0 = fi.astype(int), fj.astype(int)
        a, b = fi - i0, fj - j0
        h = self.h
        return (h[i0, j0] * (1 - a) * (1 - b) + h[i0 + 1, j0] * a * (1 - b)
                + h[i0, j0 + 1] * (1 - a) * b + h[i0 + 1, j0 + 1] * a * b)  # fmt: skip

    def save(self, path: Path | str) -> None:
        np.savez_compressed(path, lat=self.lat, lon=self.lon, h=self.h.astype(np.float32))

    @classmethod
    def load(cls, path: Path | str) -> HeightField:
        z = np.load(path)
        return cls(z["lat"], z["lon"], z["h"].astype(float))

    def covers(self, bbox: tuple[float, float, float, float]) -> bool:
        s, w, n, e = bbox
        return self.lat[0] <= s and self.lat[-1] >= n and self.lon[0] <= w and self.lon[-1] >= e

    def subset(self, bbox: tuple[float, float, float, float]) -> HeightField:
        """The part of the field covering `bbox` (plus one node of margin). Shares memory with the parent."""
        s, w, n, e = bbox
        if not self.covers(bbox):
            raise ValueError("the height field does not cover the requested bbox")
        i0 = max(int(np.searchsorted(self.lat, s, side="right")) - 2, 0)
        i1 = min(int(np.searchsorted(self.lat, n, side="left")) + 1, len(self.lat) - 1)
        j0 = max(int(np.searchsorted(self.lon, w, side="right")) - 2, 0)
        j1 = min(int(np.searchsorted(self.lon, e, side="left")) + 1, len(self.lon) - 1)
        return HeightField(self.lat[i0 : i1 + 1], self.lon[j0 : j1 + 1], self.h[i0 : i1 + 1, j0 : j1 + 1])


def observer_positions(lat, lon, heights: HeightField, ear_height_m: float = 1.5) -> np.ndarray:
    return geodetic_to_ecef(lat, lon, heights.at(lat, lon) + ear_height_m)


@njit(parallel=True, cache=True)
def _cpa_kernel(obs, te, pos, vel, valid, lo, hi, dmax, out_d, out_t, out_v):
    n = te.shape[0]
    step = te[1] - te[0] if n > 1 else 1.0
    for k in prange(obs.shape[0]):
        ox, oy, oz = obs[k, 0], obs[k, 1], obs[k, 2]
        if (ox < lo[0] - dmax or ox > hi[0] + dmax or oy < lo[1] - dmax or oy > hi[1] + dmax
                or oz < lo[2] - dmax or oz > hi[2] + dmax):  # fmt: skip
            out_d[k] = np.nan
            out_t[k] = np.nan
            out_v[k] = np.nan
            continue
        best, bi = np.inf, -1
        for i in range(n):
            if valid[i]:
                d2 = (pos[i, 0] - ox) ** 2 + (pos[i, 1] - oy) ** 2 + (pos[i, 2] - oz) ** 2
                if d2 < best:
                    best, bi = d2, i
        if bi < 0:
            out_d[k] = np.nan
            out_t[k] = np.nan
            out_v[k] = np.nan
            continue
        t_c, s2 = te[bi], best
        if 0 < bi < n - 1 and valid[bi - 1] and valid[bi + 1]:
            sm = (pos[bi - 1, 0] - ox) ** 2 + (pos[bi - 1, 1] - oy) ** 2 + (pos[bi - 1, 2] - oz) ** 2
            sp = (pos[bi + 1, 0] - ox) ** 2 + (pos[bi + 1, 1] - oy) ** 2 + (pos[bi + 1, 2] - oz) ** 2
            a = sm - 2.0 * best + sp
            if a > 0.0:
                b = 0.5 * (sp - sm)
                off = min(max(-b / a, -1.0), 1.0)
                t_c = te[bi] + off * step
                s2 = max(best - b * b / (2.0 * a), 0.0)
        out_d[k] = math.sqrt(s2)
        out_t[k] = t_c
        out_v[k] = math.sqrt(vel[bi, 0] ** 2 + vel[bi, 1] ** 2 + vel[bi, 2] ** 2)


class TrackGeometry:
    """A track sampled on a regular emission-time grid for fast closest-approach queries."""

    def __init__(self, track: AircraftTrack, step_s: float = 1.0):
        self.track = track
        te = np.arange(track.t[0], track.t[-1] + 0.5 * step_s, step_s)
        pos, vel, ok = track.evaluate(te)
        self.te, self.pos, self.vel, self.valid = te, np.nan_to_num(pos), np.nan_to_num(vel), ok
        self.lo = np.nanmin(np.where(ok[:, None], pos, np.nan), axis=0) if ok.any() else np.zeros(3)
        self.hi = np.nanmax(np.where(ok[:, None], pos, np.nan), axis=0) if ok.any() else np.zeros(3)

    def closest_approach(self, obs: np.ndarray, dmax: float = np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(distance m, emission time s, speed m/s at closest approach) for each observer row;
        NaN where the track never comes within `dmax` (bounding-box pre-check) or is unusable."""
        obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
        d, t, v = (np.empty(len(obs)) for _ in range(3))
        _cpa_kernel(obs, self.te, self.pos, self.vel, self.valid, self.lo, self.hi, float(min(dmax, 1e12)), d, t, v)
        return d, t, v
