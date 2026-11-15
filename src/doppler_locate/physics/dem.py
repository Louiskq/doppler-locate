"""Ground elevation from the Copernicus GLO-30 DEM (free, anonymous AWS Open Data) plus the
EGM2008 geoid, giving *ellipsoidal* heights that match ADS-B geometric altitude.

Licence/attribution: "Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and
(c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and
ESA; all rights reserved." GLO-30 is a *surface* model (tree tops, buildings), not bare earth.
Heights are orthometric (EGM2008). Open-ocean tiles do not exist; they are treated as sea level.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

_BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
_DEFAULT_CACHE = Path(os.environ.get("DOPPLER_LOCATE_CACHE", "~/.cache/doppler-locate")).expanduser() / "dem"


def tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def geoid_undulation(lat_deg, lon_deg) -> np.ndarray:
    """EGM2008 geoid height N (m): ellipsoidal height = orthometric height + N."""
    import pyproj
    from pyproj import Transformer

    pyproj.network.set_network_enabled(True)  # fetches the small geoid grid on first use
    tr = Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg, float), np.asarray(lon_deg, float))
    _, _, h_ortho = tr.transform(lon, lat, np.zeros_like(lat))
    return -np.asarray(h_ortho)


class CopernicusDEM:
    def __init__(self, cache_dir: Path | str | None = None, user_agent: str = "doppler-locate/0.1"):
        self.cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE
        self.user_agent = user_agent
        self._tiles: dict[tuple[int, int], tuple | None] = {}

    def _download(self, name: str) -> Path | None:
        path = self.cache_dir / f"{name}.tif"
        if path.exists():
            return path
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"{_BUCKET}/{name}/{name}.tif", headers={"User-Agent": self.user_agent})
        tmp = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # no tile: open ocean
                return None
            raise
        tmp.replace(path)
        return path

    def _tile(self, lat_floor: int, lon_floor: int):
        key = (lat_floor, lon_floor)
        if key not in self._tiles:
            import rasterio

            path = self._download(tile_name(lat_floor, lon_floor))
            if path is None:
                self._tiles[key] = None
            else:
                with rasterio.open(path) as src:
                    self._tiles[key] = (src.read(1).astype(np.float32), src.transform)
            if len(self._tiles) > 6:  # keep memory bounded (tiles are ~50 MB as float32)
                self._tiles.pop(next(iter(self._tiles)))
        return self._tiles[key]

    def elevation(self, lat_deg, lon_deg) -> np.ndarray:
        """Orthometric surface height (m, EGM2008), bilinearly interpolated; 0 over open ocean."""
        lat, lon = np.broadcast_arrays(np.atleast_1d(np.asarray(lat_deg, float)), np.atleast_1d(np.asarray(lon_deg, float)))
        out = np.zeros(lat.shape)
        lf, of = np.floor(lat).astype(int), np.floor(lon).astype(int)
        for key in {(int(a), int(b)) for a, b in zip(lf.ravel(), of.ravel())}:
            tile = self._tile(*key)
            if tile is None:
                continue
            arr, tf = tile
            m = (lf == key[0]) & (of == key[1])
            col = (lon[m] - tf.c) / tf.a - 0.5  # pixel-centre coordinates
            row = (lat[m] - tf.f) / tf.e - 0.5
            r0 = np.clip(np.floor(row).astype(int), 0, arr.shape[0] - 2)
            c0 = np.clip(np.floor(col).astype(int), 0, arr.shape[1] - 2)
            fr, fc = np.clip(row - r0, 0, 1), np.clip(col - c0, 0, 1)
            out[m] = (
                arr[r0, c0] * (1 - fr) * (1 - fc) + arr[r0, c0 + 1] * (1 - fr) * fc
                + arr[r0 + 1, c0] * fr * (1 - fc) + arr[r0 + 1, c0 + 1] * fr * fc
            )  # fmt: skip
        return out

    def ellipsoidal_height(self, lat_deg, lon_deg) -> np.ndarray:
        """Ground height above the WGS84 ellipsoid (what `observer_ecef` expects)."""
        return self.elevation(lat_deg, lon_deg) + geoid_undulation(lat_deg, lon_deg)
