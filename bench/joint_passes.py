"""One recorder, many recordings: score a grid jointly over every passage of the Livermore set.

    uv run python bench/joint_passes.py CASES_CSV DATA_DIR [--shift S] [--spacing M] [--workers N]

CASES_CSV is the dataset's final_results_40_cases.csv (columns `case`, `received_start_utc`). DATA_DIR
holds one folder per case with audio.wav, adsb_slice.parquet and heights.npz (as written by `analyze`).
Per passage: a free-clock score map of its largest harmonic family (one flight, clock within +/-18 s).
Joint score J = mean over passages of min((rms / best rms of that passage)^2, 25); the cap stops one
passage vetoing a place on its own. --shift moves every passage's clock by the same amount: run it with
several shifts as decoys and compare the best J against the real clock (shift 0). Maps are cached per
(case, shift, spacing) in the case folder. This is a research script, not part of the CLI.
"""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

BBOX = (37.2, -122.3, 38.1, -121.3)
TRUTH = (37.6632, -121.7818)  # triangulated from the passages (see README, Stage 7)
CLOCK = 18.0


def passage_map(args):
    d, start, shift, sp = args
    cache = d / f"map_{shift:+.0f}_{sp:.0f}.npz"
    if cache.exists():
        z = np.load(cache)
        return d.name, z["rms"], int(z["n_curves"])
    import pyarrow.parquet as pq

    from doppler_locate.adsb import tracks_from_table
    from doppler_locate.audio import SpectrogramConfig, compute_spectrogram
    from doppler_locate.audio.ingest import load_wav
    from doppler_locate.detect import FitConfig, RidgeConfig, extract_curves
    from doppler_locate.physics import speed_of_sound
    from doppler_locate.search import Locator, SearchConfig, curves_from_ridges
    from doppler_locate.search.geometry import Grid, HeightField, observer_positions
    from doppler_locate.search.locate import harmonic_families

    c = speed_of_sound(15.0)
    t0 = datetime.fromisoformat(start).timestamp() + shift
    x, fs = load_wav(d / "audio.wav")
    spec = compute_spectrogram(x, fs, SpectrogramConfig())
    # line_s=1.0: these maps were made with line integration on (the default at the time)
    ex = extract_curves(spec, ridge_cfg=RidgeConfig(snr_threshold=3.0, line_s=1.0), c=c, fit_groups=False)
    hop = float(spec.times[1] - spec.times[0])
    curves = curves_from_ridges(ex.tracks, FitConfig(c=c, corr_factor=max(1.0, spec.config.win_s / hop),
                                                     df_hz=float(spec.freqs[1] - spec.freqs[0])))
    la, lo = Grid.from_bbox(BBOX, sp).mesh()
    rms = np.full(la.size, 50.0)
    if curves:
        fam = harmonic_families(curves)
        fids = sorted(set(fam), key=lambda f: -sum(len(curves[k].t) for k in range(len(curves)) if fam[k] == f))
        members = [curves[k].subsample(60) for k in range(len(curves)) if fam[k] == fids[0]]
        tracks = tracks_from_table(pq.read_table(d / "adsb_slice.parquet"))
        heights = HeightField.load(d / "heights.npz")
        loc = Locator(tracks, BBOX, heights, SearchConfig(c=c))
        obs = observer_positions(la, lo, heights, 1.5)
        t_mid = float(np.mean([m.t.mean() for m in members]))
        dist, tca, _ = loc._all_cpa(obs, 30000.0, list(range(len(tracks))))
        shifts = np.arange(-CLOCK, CLOCK + 0.01, 0.5)
        npts = sum(len(m.t) for m in members)
        best = np.full(len(obs), np.inf)
        for f in range(len(tracks)):
            near = np.nonzero(np.isfinite(dist[f]) & (np.abs(tca[f] - (t0 + t_mid)) <= CLOCK + 40.0))[0]
            if len(near) == 0:
                continue
            tot = np.zeros((len(near), len(shifts)))
            for m in members:
                chi, _, _ = loc._chi2(f, m, obs[near], np.zeros(len(near)), t0, shifts, dt=0.25, shift_range=CLOCK)
                tot += np.where(np.isfinite(chi), chi, len(m.t) * 100.0)
            best[near] = np.minimum(best[near], tot.min(axis=1))
        rms = np.where(np.isfinite(best), np.sqrt(best / npts), 50.0)
    np.savez(cache, rms=rms, n_curves=len(curves))
    return d.name, rms, len(curves)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases_csv")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--spacing", type=float, default=400.0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with open(a.cases_csv) as f:
        rows = [r for r in csv.DictReader(f) if (a.data_dir / r["case"] / "adsb_slice.parquet").exists()]
    from doppler_locate.search.geometry import Grid

    la, lo = (v.ravel() for v in Grid.from_bbox(BBOX, a.spacing).mesh())
    coslat = math.cos(math.radians(TRUTH[0]))
    ti = int(np.argmin(np.hypot(la - TRUTH[0], (lo - TRUTH[1]) * coslat)))
    km = lambda i: math.hypot((la[i] - TRUTH[0]) * 111.2, (lo[i] - TRUTH[1]) * 111.2 * coslat)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(passage_map, [(a.data_dir / r["case"], r["received_start_utc"], a.shift, a.spacing) for r in rows]))
    J = np.zeros(la.size)
    used = 0
    for case, rms, nc in res:
        if nc == 0 or rms.min() >= 50.0:
            continue
        used += 1
        J += np.minimum((rms / rms.min()) ** 2, 25.0)
    J /= max(used, 1)
    o = np.argsort(J)
    print(f"shift {a.shift:+.0f} s, {used} passages: best J = {J[o[0]]:.3f} at {km(o[0]):.1f} km from the truth; "
          f"truth cell J = {J[ti]:.3f}, rank {int((J < J[ti]).sum()) + 1} of {J.size}")
    print("  top 8 (J, km from truth):", [(round(float(J[i]), 3), round(km(i), 1)) for i in o[:8]])


if __name__ == "__main__":
    main()
