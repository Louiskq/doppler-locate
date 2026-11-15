import numpy as np
import pytest
from rasterio.transform import Affine

from doppler_locate.physics import CopernicusDEM, geoid_undulation
from doppler_locate.physics.dem import tile_name


def test_tile_names():
    assert tile_name(51, -1) == "Copernicus_DSM_COG_10_N51_00_W001_00_DEM"
    assert tile_name(56, -6) == "Copernicus_DSM_COG_10_N56_00_W006_00_DEM"
    assert tile_name(-34, 151) == "Copernicus_DSM_COG_10_S34_00_E151_00_DEM"
    assert tile_name(0, 0) == "Copernicus_DSM_COG_10_N00_00_E000_00_DEM"


def test_bilinear_sampling_is_exact_for_a_planar_surface(tmp_path):
    n = 10
    tf = Affine(0.1, 0, -1.0, 0, -0.1, 52.0)  # tile covering lon [-1, 0], lat [51, 52]
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    lon_c, lat_c = -1.0 + 0.1 * (cols + 0.5), 52.0 - 0.1 * (rows + 0.5)
    plane = lambda lat, lon: 100.0 + 50.0 * (lon + 1.0) + 30.0 * (52.0 - lat)
    dem = CopernicusDEM(cache_dir=tmp_path)
    dem._tiles[(51, -1)] = (plane(lat_c, lon_c).astype(np.float32), tf)
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(51.06, 51.94, 200), rng.uniform(-0.94, -0.06, 200)  # away from the edge pixels
    np.testing.assert_allclose(dem.elevation(lat, lon), plane(lat, lon), atol=1e-3)


def test_missing_tile_means_open_ocean_sea_level(tmp_path):
    dem = CopernicusDEM(cache_dir=tmp_path)
    dem._tiles[(50, -30)] = None  # as if the bucket returned 404
    np.testing.assert_array_equal(dem.elevation([50.5], [-29.5]), [0.0])


@pytest.mark.network
def test_geoid_undulation_matches_egm2008():
    n = geoid_undulation([51.5, 56.7969, 39.74], [-0.1, -5.0036, -104.99])
    assert 44 < n[0] < 48 and 53 < n[1] < 58 and -19 < n[2] < -15


@pytest.mark.network
def test_real_tile_ben_nevis_summit(tmp_path):
    dem = CopernicusDEM(cache_dir=tmp_path, user_agent="doppler-locate-test/0.1")
    h = dem.elevation([56.7969], [-5.0036])[0]
    assert 1320 < h < 1370  # official summit height 1345 m; GLO-30 is a surface model
    assert dem.ellipsoidal_height([56.7969], [-5.0036])[0] == pytest.approx(h + 55.4, abs=2.0)
