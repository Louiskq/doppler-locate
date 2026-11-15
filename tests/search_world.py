import math

import numpy as np

from doppler_locate.physics import AircraftTrack, observer_ecef, predict_ratio
from doppler_locate.search import HeightField, Locator, ObservedCurve, SearchConfig, TrackGeometry

C = 343.0
LAT0, LON0, GROUND = 55.90, -3.40, 90.0
BBOX = (55.78, -3.60, 56.02, -3.20)
T0 = 1_794_657_000.0  # nominal recording start (Unix s)
DELTA_TRUE = 12.0  # the real start is T0 + 12 s
W = 60.0
KY, KX = 111200.0, 111320.0 * math.cos(math.radians(LAT0))


def make_flight(icao, heading_deg, offset_m, alt_m, speed, t_cpa_abs, half_s=450.0, step=4.0):
    """Straight constant-speed flight passing `offset_m` left of the listener at t_cpa_abs."""
    hd = math.radians(heading_deg)
    u = np.array([math.sin(hd), math.cos(hd)])
    n = np.array([-math.cos(hd), math.sin(hd)])  # left of the direction of travel
    t = np.arange(t_cpa_abs - half_s, t_cpa_abs + half_s, step)
    xy = offset_m * n[None, :] + np.outer(speed * (t - t_cpa_abs), u)
    return AircraftTrack.from_adsb(
        t, LAT0 + xy[:, 1] / KY, LON0 + xy[:, 0] / KX, np.full(len(t), alt_m),
        gs_mps=np.full(len(t), speed), track_deg=np.full(len(t), heading_deg % 360), icao=icao,
        callsign=icao.upper(),
    )  # fmt: skip


def true_observer():
    return observer_ecef(LAT0, LON0, GROUND, 1.5)


def curve_for(track, f0, harmonics=(1, 2), noise=0.1, seed=0, hint_v=1.1, hint_d=0.8, hint_t=0.7, label=""):
    """Observed curve as the listener would extract it, with biased Stage-2-like hints."""
    obs = true_observer()
    geo = TrackGeometry(track)
    d, tc, v = (a[0] for a in geo.closest_approach(obs))
    t_start = T0 + DELTA_TRUE
    t_audio = np.arange(tc - t_start - 35.0, tc - t_start + 35.0, 0.25)
    ratio = predict_ratio(track, obs, t_audio + t_start, C).ratio[0]
    rng = np.random.default_rng(seed)
    pts = [(t_audio, k * f0 * ratio + rng.normal(0, noise, len(t_audio)), np.full(len(t_audio), float(k))) for k in harmonics]
    t = np.concatenate([p[0] for p in pts])
    return ObservedCurve(t, np.concatenate([p[1] for p in pts]), np.concatenate([p[2] for p in pts]),
                         t_emit_cpa=tc - t_start + hint_t, speed=v * hint_v, distance=d * hint_d, label=label)  # fmt: skip


def make_locator(tracks, **cfg):
    return Locator(tracks, BBOX, HeightField.constant(GROUND, BBOX), SearchConfig(**cfg))


def metres(lat, lon):
    return math.hypot((lon - LON0) * KX, (lat - LAT0) * KY)
