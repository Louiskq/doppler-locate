"""Observed ridge versus predicted curve for the matched flights of a candidate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ..physics.doppler import predict_ratio
from ..physics.track import AircraftTrack
from ..search.geometry import HeightField, observer_positions
from ..search.locate import Candidate, ObservedCurve


def predicted_curves(
    cand: Candidate,
    curves: list[ObservedCurve],
    tracks: list[AircraftTrack],
    heights: HeightField,
    t0_abs: float,
    c: float = 343.0,
    wind=(0.0, 0.0, 0.0),
    ear_height_m: float = 1.5,
) -> list[dict]:
    """For each explained curve: observed (t, f), the model prediction at the candidate, and the rms."""
    by_label = {cv.label: cv for cv in curves}
    by_icao = {t.icao: t for t in tracks}
    obs = observer_positions(np.array([cand.lat]), np.array([cand.lon]), heights, ear_height_m)
    out = []
    for f in cand.flights:
        cv, tr = by_label.get(f["curve"]), by_icao.get(f["icao"])
        if not f["explained"] or cv is None or tr is None:
            continue
        ratio = predict_ratio(tr, obs, t0_abs + cand.delta_s + cv.t, c, wind).ratio[0]
        pred = cv.k * f["f0_hz"] * ratio
        ok = np.isfinite(pred)
        rms = float(np.sqrt(np.mean((cv.f[ok] - pred[ok]) ** 2))) if ok.any() else float("nan")
        out.append({"label": cv.label, "flight": tr.callsign or tr.icao, "icao": tr.icao,
                    "t": cv.t, "f_obs": cv.f, "f_pred": pred, "rms_hz": rms, "coverage": float(ok.mean())})  # fmt: skip
    return out


def save_match_plot(path: Path | str, matches: list[dict], title: str = "", dpi: int = 120, good_rms: float = 2.0) -> Path | None:
    """One panel per matched curve: observed ridge points (dots) and the predicted curve (line)."""
    if not matches:
        return None
    n = len(matches)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig = Figure(figsize=(7 * cols, 3.2 * rows), dpi=dpi)
    axes = np.atleast_1d(fig.subplots(rows, cols, squeeze=False)).ravel()
    for ax, mt in zip(axes, matches):
        ax.plot(mt["t"], mt["f_obs"], ".", ms=3, color="#2b83ba", label="observed ridge")
        ax.plot(mt["t"], mt["f_pred"], "-", lw=1.2, color="#d7191c", label="predicted (candidate #1)")
        poor = not (mt["rms_hz"] <= good_rms)
        ax.set_title(f"{mt['label']} -> {mt['flight']} ({mt['icao']})   rms {mt['rms_hz']:.2f} Hz, {mt['coverage']:.0%} covered" + ("   POOR MATCH (not counted)" if poor else ""),
                     fontsize=9, color="#d7191c" if poor else "black")
        ax.set_xlabel("audio time (s)")
        ax.set_ylabel("frequency (Hz)")
        ax.legend(fontsize=7, loc="best")
    for ax in axes[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
