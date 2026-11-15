"""WGS84 geodesy: geodetic <-> ECEF and local East-North-Up (ENU) frames."""

from __future__ import annotations

import numpy as np

A = 6378137.0  # semi-major axis (m)
F = 1.0 / 298.257223563  # flattening
B = A * (1.0 - F)
E2 = F * (2.0 - F)  # first eccentricity squared


def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    """Geodetic latitude/longitude (deg) and ellipsoidal height (m) -> ECEF (..., 3) in metres."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    sl, cl = np.sin(lat), np.cos(lat)
    n = A / np.sqrt(1.0 - E2 * sl * sl)
    h = np.asarray(h_m, dtype=float)
    return np.stack(
        [(n + h) * cl * np.cos(lon), (n + h) * cl * np.sin(lon), (n * (1.0 - E2) + h) * sl], axis=-1
    )


def ecef_to_geodetic(xyz):
    """ECEF (..., 3) -> (lat_deg, lon_deg, h_m). Iterative; accurate to well below a millimetre."""
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - E2))
    for _ in range(8):
        sl = np.sin(lat)
        n = A / np.sqrt(1.0 - E2 * sl * sl)
        lat = np.arctan2(z + E2 * n * sl, p)
    sl, cl = np.sin(lat), np.cos(lat)
    h = p * cl + z * sl - A * np.sqrt(1.0 - E2 * sl * sl)  # stable at the poles too
    return np.degrees(lat), np.degrees(lon), h


def enu_basis(lat_deg, lon_deg) -> np.ndarray:
    """Rows are the East, North, Up unit vectors expressed in ECEF, shape (3, 3)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


def enu_to_ecef_vector(lat_deg, lon_deg, enu) -> np.ndarray:
    """Rotate a vector given as (east, north, up) at (lat, lon) into ECEF components."""
    return np.asarray(enu, dtype=float) @ enu_basis(lat_deg, lon_deg)


def ecef_to_enu(xyz, lat0_deg, lon0_deg, h0_m) -> np.ndarray:
    """ECEF points -> local ENU coordinates relative to the geodetic origin (lat0, lon0, h0)."""
    origin = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    return (np.asarray(xyz, dtype=float) - origin) @ enu_basis(lat0_deg, lon0_deg).T
