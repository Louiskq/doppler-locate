"""Interactive HTML map (folium/Leaflet): posterior heatmap, candidates with radii, matched tracks."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from ..physics.geo import ecef_to_geodetic
from ..physics.track import AircraftTrack
from ..search.locate import LocateResult
from .report import LIMITATIONS, VERDICT_TEXT

_COLORS = ["#d7191c", "#2b83ba", "#1a9641", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#555555"]


def track_latlon(track: AircraftTrack, bbox, margin_deg: float = 0.5, max_points: int = 400) -> list[list[float]]:
    """Usable part of a track as [[lat, lon], ...] near the search region (downsampled)."""
    ok = np.ones(track.n, dtype=bool)
    ok[:-1] &= track.seg_ok  # a point is usable if it starts a usable segment
    ok[1:] |= track.seg_ok & ok[:-1]
    lat, lon, _ = ecef_to_geodetic(track.pos)
    s, w, n, e = bbox
    near = ok & (lat >= s - margin_deg) & (lat <= n + margin_deg) & (lon >= w - margin_deg) & (lon <= e + margin_deg)
    pts = np.stack([lat[near], lon[near]], axis=1)
    if len(pts) > max_points:
        pts = pts[:: int(np.ceil(len(pts) / max_points))]
    return pts.tolist()


def write_map(
    path: Path | str,
    result: LocateResult,
    tracks: list[AircraftTrack],
    bbox: tuple[float, float, float, float],
    top_n: int = 5,
) -> Path:
    import folium
    from folium.plugins import HeatMap

    s, w, n, e = bbox
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=11 if max(n - s, e - w) < 2.0 else 7, tiles="OpenStreetMap", control_scale=True)
    folium.Rectangle([[s, w], [n, e]], color="#444", weight=1, fill=False, tooltip="search region").add_to(m)

    lat, lon, wt = result.heat
    if lat is not None and len(lat):
        wmax = float(np.max(wt))
        HeatMap([[float(a), float(b), float(c / wmax)] for a, b, c in zip(lat, lon, wt)], name="posterior (where the data allow)",
                radius=16, blur=20, min_opacity=0.25).add_to(m)  # fmt: skip

    by_icao = {t.icao: t for t in tracks}
    flights_layer = folium.FeatureGroup(name="matched flights", show=True)
    for i, c in enumerate(result.candidates[:top_n]):
        color = _COLORS[i % len(_COLORS)]
        for r, dash, label in ((c.r95_m, "6 6", "95%"), (c.r68_m, None, "68%")):
            if np.isfinite(r):
                folium.Circle([c.lat, c.lon], radius=float(r), color=color, weight=2, fill=False, dash_array=dash,
                              tooltip=f"#{i + 1} {label} radius {r:.0f} m").add_to(m)  # fmt: skip
        who = "".join(
            f"<li>{html.escape(str(f['callsign'] or f['icao']))} ({f['icao']}) &rarr; {html.escape(f['curve'])}, "
            f"h = {f['f0_hz']:.1f} Hz</li>" for f in c.flights if f["explained"]
        )
        popup = (f"<b>Candidate #{i + 1}</b><br>{c.lat:.5f}, {c.lon:.5f} (ground {c.ground_height_m:.0f} m)<br>"
                 f"rms {c.rms_hz:.2f} Hz &middot; {c.n_explained}/{c.n_curves} curves &middot; {c.n_flights} flight(s)<br>"
                 f"68% within {c.r68_m:.0f} m, 95% within {c.r95_m:.0f} m<br>posterior share {c.mass:.0%}<br>"
                 f"clock offset {c.delta_s:+.1f} s<ul>{who}</ul>")  # fmt: skip
        folium.Marker([c.lat, c.lon], popup=folium.Popup(popup, max_width=360), tooltip=f"#{i + 1}",
                      icon=folium.Icon(color="red" if i == 0 else "blue", icon="headphones", prefix="fa")).add_to(m)  # fmt: skip
        for f in c.flights:
            tr = by_icao.get(f["icao"]) if f["explained"] else None
            if tr is not None:
                pts = track_latlon(tr, bbox)
                if len(pts) > 1:
                    folium.PolyLine(pts, color=color, weight=3 if i == 0 else 2, opacity=0.85,
                                    tooltip=f"{f['callsign'] or f['icao']} ({f['icao']}) matched to {f['curve']}").add_to(flights_layer)  # fmt: skip
    flights_layer.add_to(m)

    others = folium.FeatureGroup(name="all aircraft in the data", show=False)
    others_box, others_margin = bbox, 0.5
    if len(tracks) > 400 and result.candidates:  # a country-wide map would be huge: only draw aircraft near the best candidate
        c0 = result.candidates[0]
        others_box, others_margin = (c0.lat - 0.75, c0.lon - 1.2, c0.lat + 0.75, c0.lon + 1.2), 0.0
    for tr in tracks:
        pts = track_latlon(tr, others_box, margin_deg=others_margin, max_points=150)
        if len(pts) > 1:
            folium.PolyLine(pts, color="#999", weight=1, opacity=0.6, tooltip=str(tr.callsign or tr.icao)).add_to(others)
    others.add_to(m)

    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in result.reasons)
    limits = "".join(f"<li>{html.escape(x)}</li>" for x in LIMITATIONS)
    banner = (
        '<div style="position:fixed;top:10px;left:55px;z-index:9999;background:white;padding:8px 12px;max-width:430px;'
        'border:2px solid #444;border-radius:6px;font:13px sans-serif;max-height:70vh;overflow:auto">'
        f"<b>{html.escape(VERDICT_TEXT.get(result.verdict, result.verdict))}</b><ul style='margin:4px 0 4px 16px;padding:0'>{reasons}</ul>"
        + (f"<div>chance-level test p = {result.decoy_p:.2f}</div>" if result.decoy_p is not None else "")
        + f"<details><summary>Limitations</summary><ul style='margin:4px 0 0 16px;padding:0'>{limits}</ul></details></div>"
    )
    m.get_root().html.add_child(folium.Element(banner))
    folium.LayerControl().add_to(m)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path
