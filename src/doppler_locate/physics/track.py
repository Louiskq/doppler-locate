"""Aircraft tracks with smooth (cubic Hermite) interpolation in ECEF."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geo import enu_basis, geodetic_to_ecef


@dataclass(frozen=True)
class AircraftTrack:
    """Sampled aircraft trajectory in ECEF. Time is float seconds in any consistent epoch.

    Between samples the path is the cubic Hermite interpolant through the sample positions and
    velocities (C1-continuous, exact for cubic paths). Segments longer than `max_gap_s` are
    marked unusable: interpolating across a long gap would be a guess, not a measurement.
    """

    t: np.ndarray  # (n,) strictly increasing
    pos: np.ndarray  # (n, 3) ECEF metres
    vel: np.ndarray  # (n, 3) ECEF m/s (ground-relative)
    seg_ok: np.ndarray  # (n-1,) bool: segment short enough to interpolate
    icao: str | None = None
    callsign: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)

    @classmethod
    def from_ecef(
        cls, t, pos, vel=None, max_gap_s: float = 60.0, icao: str | None = None, callsign: str | None = None
    ) -> AircraftTrack:
        t = np.asarray(t, dtype=float)
        pos = np.asarray(pos, dtype=float)
        if t.ndim != 1 or len(t) < 2 or pos.shape != (len(t), 3):
            raise ValueError("need t of shape (n,) with n >= 2 and pos of shape (n, 3)")
        order = np.argsort(t, kind="stable")
        t, pos = t[order], pos[order]
        vel_in = None if vel is None else np.asarray(vel, dtype=float)[order]
        keep = np.concatenate([[True], np.diff(t) > 0])  # drop duplicate timestamps
        t, pos = t[keep], pos[keep]
        vel_in = None if vel_in is None else vel_in[keep]
        if len(t) < 2:
            raise ValueError("need at least two distinct timestamps")
        fd = np.gradient(pos, t, axis=0)  # finite-difference velocity (fills gaps in `vel`)
        if vel_in is None:
            v = fd
        else:
            v = np.where(np.isfinite(vel_in), vel_in, fd)
        return cls(t, pos, v, np.diff(t) <= max_gap_s, icao, callsign)

    @classmethod
    def from_adsb(
        cls,
        t,
        lat_deg,
        lon_deg,
        alt_m,
        gs_mps=None,
        track_deg=None,
        vrate_mps=None,
        max_gap_s: float = 60.0,
        icao: str | None = None,
        callsign: str | None = None,
    ) -> AircraftTrack:
        """Build from ADS-B fields in SI units. `alt_m` must be height above the WGS84 ellipsoid
        (ADS-B geometric altitude), not barometric altitude. Missing velocities are estimated."""
        lat, lon = np.asarray(lat_deg, float), np.asarray(lon_deg, float)
        pos = geodetic_to_ecef(lat, lon, np.asarray(alt_m, float))
        vel = None
        if gs_mps is not None and track_deg is not None:
            gs, trk = np.asarray(gs_mps, float), np.radians(np.asarray(track_deg, float))
            vu = np.zeros_like(gs) if vrate_mps is None else np.nan_to_num(np.asarray(vrate_mps, float))
            vel = np.empty_like(pos)
            for i in range(len(gs)):
                enu = np.array([gs[i] * np.sin(trk[i]), gs[i] * np.cos(trk[i]), vu[i]])
                vel[i] = enu @ enu_basis(lat[i], lon[i])
        return cls.from_ecef(t, pos, vel, max_gap_s, icao, callsign)

    def evaluate(self, t_query) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolated (position, velocity, valid) at `t_query`; invalid outside the track or
        inside an unusable gap (values there are NaN)."""
        tq = np.atleast_1d(np.asarray(t_query, dtype=float))
        j = np.clip(np.searchsorted(self.t, tq, side="right") - 1, 0, self.n - 2)
        h = self.t[j + 1] - self.t[j]
        s = ((tq - self.t[j]) / h)[:, None]
        p0, p1, v0, v1 = self.pos[j], self.pos[j + 1], self.vel[j], self.vel[j + 1]
        hh = h[:, None]
        p = (
            (2 * s**3 - 3 * s**2 + 1) * p0
            + (s**3 - 2 * s**2 + s) * hh * v0
            + (-2 * s**3 + 3 * s**2) * p1
            + (s**3 - s**2) * hh * v1
        )
        v = ((6 * s**2 - 6 * s) / hh) * (p0 - p1) + (3 * s**2 - 4 * s + 1) * v0 + (3 * s**2 - 2 * s) * v1
        valid = (tq >= self.t[0]) & (tq <= self.t[-1]) & self.seg_ok[j]
        p[~valid] = np.nan
        v[~valid] = np.nan
        return p, v, valid

    def velocity_consistency(self) -> float:
        """Median relative disagreement between sample velocities and the chord speed between
        samples (a large value suggests unreliable ADS-B velocities or an unusually curved path)."""
        chord = np.diff(self.pos, axis=0) / np.diff(self.t)[:, None]
        vmid = 0.5 * (self.vel[:-1] + self.vel[1:])
        denom = np.maximum(np.linalg.norm(chord, axis=1), 1.0)
        return float(np.median(np.linalg.norm(chord - vmid, axis=1) / denom))
