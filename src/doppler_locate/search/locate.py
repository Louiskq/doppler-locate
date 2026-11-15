"""Location search: which place on the map, and which flights, best explain the observed curves?

Pipeline
  1. Coarse pass. For every flight and every node of a coarse grid, the geometric closest approach
     gives (distance, time, speed). A (flight, node) pair is *plausible* for a curve if those match
     the curve's fitted distance / speed / closest-approach time within loose tolerances (the
     straight-line fit is biased on real tracks, so these are hints, not measurements). With several
     curves the flyovers must also imply the same recording clock offset, i.e. the gaps between
     flyovers must match the flights' gaps.
  2. Fine pass. On a fine grid inside (and next to) the surviving cells, the full forward model
     predicts each curve from each plausible flight; the source frequency of every curve is solved
     in closed form and the shared clock offset by a search over +/- a few seconds. The score is the
     joint rms frequency error over all curves.
  3. Refinement of the best local minima with Nelder-Mead, a posterior-style uncertainty from the
     score landscape, and an explicit verdict that includes "no confident match".
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange
from scipy import ndimage
from scipy.optimize import minimize

from ..detect.types import CurveFit, HarmonicGroup
from ..physics.doppler import predict_ratio
from ..physics.track import AircraftTrack
from .geometry import KM_PER_DEG_LAT, Grid, HeightField, TrackGeometry, observer_positions

# ----------------------------------------------------------------------------- inputs


@dataclass
class ObservedCurve:
    """One extracted curve: ridge points (audio time, Hz, harmonic number) plus its Stage 2 fit."""

    t: np.ndarray
    f: np.ndarray
    k: np.ndarray
    t_emit_cpa: float  # audio-clock time of closest approach (emission)
    speed: float  # fitted straight-line speed, m/s (a hint)
    distance: float  # fitted closest-approach distance, m (a hint)
    flags: tuple[str, ...] = ()
    label: str = ""

    @classmethod
    def from_fit(cls, group: HarmonicGroup, fit: CurveFit, max_points: int = 300, label: str = "") -> ObservedCurve:
        t, f, k = group.stacked()
        order = np.argsort(t, kind="stable")
        t, f, k = t[order], f[order], k[order]
        stride = max(1, math.ceil(len(t) / max_points))
        v = fit.values
        return cls(t[::stride], f[::stride], k[::stride], v["t_emit_cpa_s"], v["speed_mps"], v["cpa_distance_m"], tuple(fit.flags), label)

    @property
    def duration(self) -> float:
        return float(self.t.max() - self.t.min())

    def subsample(self, n: int) -> ObservedCurve:
        stride = max(1, math.ceil(len(self.t) / n))
        return ObservedCurve(self.t[::stride], self.f[::stride], self.k[::stride], self.t_emit_cpa, self.speed, self.distance, self.flags, self.label)


def curves_from_extraction(result, max_points: int = 300) -> list[ObservedCurve]:
    """Usable curves from a Stage 2 `ExtractionResult` (fits that converged and are not rejected)."""
    out = []
    for i, (g, f) in enumerate(zip(result.groups, result.fits)):
        if f.ok and np.isfinite(f.values["speed_mps"]):
            out.append(ObservedCurve.from_fit(g, f, max_points, label=f"curve{i}"))
    return out


@dataclass(frozen=True)
class SearchConfig:
    c: float = 343.0
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)  # ECEF m/s
    coarse_m: float = 1000.0
    max_coarse_nodes: int = 6000
    fine_m: float = 200.0
    max_fine_nodes: int = 300_000
    speed_tol: float = 1.6  # accept v_flight / v_fit within [1/x, x]
    dist_tol: float = 2.5  # accept d_flight / d_fit within [1/x, x]
    delta_slack_s: float = 6.0  # allowance on closest-approach time (fit error)
    time_consistency_s: float = 6.0  # allowance on the shared clock offset between curves
    shift_range_s: float = 6.0
    shift_step_s: float = 0.25
    dt_grid_s: float = 0.1
    prescreen_points: int = 40  # cheap first look at the reference curve: few points ...
    prescreen_dt_s: float = 0.25  # ... on a coarse time grid
    prescreen_factor: float = 1.0  # ... and a lenient threshold (x outlier_rms_hz)
    max_missing_frac: float = 0.3
    missing_penalty_hz: float = 10.0
    ear_height_m: float = 1.5
    sigma_floor_hz: float = 1.0  # noise + model-error floor for the posterior
    corr_s: float = 0.5  # spectrogram window: sets the number of independent points
    n_eff_cap: float = 20.0  # model errors are systematic and do not average down: temper the posterior
    n_candidates: int = 8
    refine: bool = True
    max_rms_hz: float = 3.0  # explained curves worse than this => "no confident match"
    outlier_rms_hz: float = 8.0  # an unexplained curve costs this rms; a curve fitting worse is left unexplained
    min_consistent: int = 0  # curves that must share a flight + clock offset for a node to survive (0 = auto: 2 if there are 2+ curves, else 1)
    max_curves: int = 6  # keep the best-constrained curves only (the search cost grows with their square)
    min_mass: float = 0.6  # posterior mass the best candidate must hold to be "confident"


# ----------------------------------------------------------------------------- kernels


@njit(parallel=True, cache=True)
def _consistent(delta, tol, need, out):
    """out[x] = True if, for some curve k0 and flight f0, at least `need` curves (k0 included) have a
    plausible flight whose clock offset agrees with f0's within tol. delta is (K, F, X) with NaN where
    a flight is not plausible for a curve."""
    n_k, n_f, n_x = delta.shape
    for x in prange(n_x):
        ok = False
        for k0 in range(n_k):
            for f0 in range(n_f):
                d0 = delta[k0, f0, x]
                if np.isnan(d0):
                    continue
                count = 1
                for k in range(n_k):
                    if k == k0:
                        continue
                    for f in range(n_f):
                        dk = delta[k, f, x]
                        if (not np.isnan(dk)) and abs(dk - d0) <= tol:
                            count += 1
                            break
                if count >= need:
                    ok = True
                    break
            if ok:
                break
        out[x] = ok


@njit(parallel=True, cache=True)
def _chi2_kernel(R, tau0, dt, t_aud, f_obs, kk, shifts, pen2, max_missing, out_chi2, out_f0, out_nv):
    """chi2[x, j]: squared frequency error of the observed points against k * f0 * R(t + shift_j)
    with f0 solved in closed form. R[x, m] is the ratio at grid time tau0 + m * dt."""
    n_x, n_m = R.shape
    n = t_aud.shape[0]
    n_j = shifts.shape[0]
    for x in prange(n_x):
        for j in range(n_j):
            saf = 0.0
            saa = 0.0
            sff = 0.0
            nv = 0
            for i in range(n):
                u = (t_aud[i] + shifts[j] - tau0) / dt
                m = math.floor(u)
                if m < 0 or m + 1 >= n_m:
                    continue
                r0 = R[x, m]
                r1 = R[x, m + 1]
                if np.isnan(r0) or np.isnan(r1):
                    continue
                a = kk[i] * (r0 + (r1 - r0) * (u - m))
                saf += a * f_obs[i]
                saa += a * a
                sff += f_obs[i] * f_obs[i]
                nv += 1
            miss = n - nv
            out_nv[x, j] = nv
            if nv < 5 or miss > max_missing * n or saa <= 0.0:
                out_chi2[x, j] = np.inf
                out_f0[x, j] = np.nan
            else:
                out_chi2[x, j] = max(sff - saf * saf / saa, 0.0) + miss * pen2
                out_f0[x, j] = saf / saa


# ----------------------------------------------------------------------------- results


@dataclass
class Candidate:
    lat: float
    lon: float
    ground_height_m: float
    rms_hz: float
    delta_s: float  # recording start = T0 + delta_s
    flights: list[dict]  # per curve: icao, callsign, f0_hz, coverage, explained
    n_explained: int = 0
    n_curves: int = 0
    mass: float = 0.0  # share of the posterior held by this candidate's mode
    r68_m: float = float("nan")
    r95_m: float = float("nan")
    refined: bool = False

    def to_dict(self) -> dict:
        return {
            "lat": self.lat, "lon": self.lon, "ground_height_m": self.ground_height_m,
            "rms_hz": self.rms_hz, "clock_offset_s": self.delta_s, "flights": self.flights,
            "curves_explained": self.n_explained, "curves_total": self.n_curves,
            "posterior_mass": self.mass, "radius_68_m": self.r68_m, "radius_95_m": self.r95_m,
            "refined": self.refined,
        }  # fmt: skip


@dataclass
class LocateResult:
    candidates: list[Candidate]
    verdict: str  # "confident" | "ambiguous" | "no_confident_match"
    reasons: list[str]
    heat: tuple[np.ndarray, np.ndarray, np.ndarray]  # (lat, lon, posterior weight) of searched nodes
    stats: dict = field(default_factory=dict)
    decoy_p: float | None = None

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict, "reasons": self.reasons,
            "candidates": [c.to_dict() for c in self.candidates],
            "decoy_p_value": self.decoy_p, "stats": self.stats,
        }  # fmt: skip


# ----------------------------------------------------------------------------- search


def _local_xy(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111320.0 * math.cos(math.radians(lat0)), (np.asarray(lat) - lat0) * KM_PER_DEG_LAT * 1000.0


class Locator:
    def __init__(
        self,
        tracks: list[AircraftTrack],
        bbox: tuple[float, float, float, float],
        heights: HeightField,
        cfg: SearchConfig | None = None,
        progress=None,
    ):
        self.cfg = cfg or SearchConfig()
        self.bbox, self.heights, self.say = bbox, heights, progress or (lambda m: None)
        if not heights.covers(bbox):
            raise ValueError("the height field does not cover the search bbox")
        self.tracks = tracks
        self.geoms = [TrackGeometry(t) for t in tracks]

    # ---- gating
    def _gate(self, curve: ObservedCurve, d, t, v, T0, W, slack_m):
        cfg = self.cfg
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(d)
            if not {"poorly_constrained_distance", "distance_at_bound"} & set(curve.flags):
                ok &= (d >= curve.distance / cfg.dist_tol - slack_m) & (d <= curve.distance * cfg.dist_tol + slack_m)
            if "poorly_constrained_speed" not in curve.flags:
                tol = cfg.speed_tol * (1.4 if "one_sided_coverage" in curve.flags else 1.0)
                ok &= (v >= curve.speed / tol) & (v <= curve.speed * tol)
            delta = t - (T0 + curve.t_emit_cpa)
            ok &= np.abs(delta) <= W + cfg.delta_slack_s + slack_m / np.maximum(v, 30.0)
        return ok, delta

    def _all_cpa(self, obs, dmax, flight_ids):
        d, t, v = (np.full((len(flight_ids), len(obs)), np.nan) for _ in range(3))
        for r, f in enumerate(flight_ids):
            d[r], t[r], v[r] = self.geoms[f].closest_approach(obs, dmax)
        return d, t, v

    def _delta_stack(self, curves, d, t, v, T0, W, slack_m):
        n_k, (n_f, n_x) = len(curves), d.shape
        delta = np.full((n_k, n_f, n_x), np.nan)
        for k, cv in enumerate(curves):
            ok, dl = self._gate(cv, d, t, v, T0, W, slack_m)
            delta[k][ok] = dl[ok]
        return delta

    # ---- fine scoring of one (flight, curve) over nodes
    def _chi2(self, flight: int, curve: ObservedCurve, obs, delta_ref, T0, shifts, dt: float | None = None):
        cfg = self.cfg
        dt = cfg.dt_grid_s if dt is None else dt
        n = len(obs)
        tau0 = curve.t.min() - cfg.shift_range_s - 2 * dt
        n_m = math.ceil((curve.duration + 2 * cfg.shift_range_s) / dt) + 5
        t_rel = tau0 + dt * np.arange(n_m)
        chi2, f0, nv = np.empty((n, len(shifts))), np.empty((n, len(shifts))), np.empty((n, len(shifts)), dtype=np.int64)
        step = max(1, int(4e6 // n_m))  # bound the ratio-grid memory
        for a in range(0, n, step):
            b = min(a + step, n)
            R = predict_ratio(self.tracks[flight], obs[a:b], t_rel, cfg.c, cfg.wind, t_offsets=T0 + delta_ref[a:b]).ratio
            _chi2_kernel(R, tau0, dt, curve.t, curve.f, curve.k, shifts, cfg.missing_penalty_hz**2,
                         cfg.max_missing_frac, chi2[a:b], f0[a:b], nv[a:b])  # fmt: skip
        return chi2, f0, nv

    def search(self, curves: list[ObservedCurve], T0: float, time_window_s: float, refine: bool | None = None) -> LocateResult:
        cfg = self.cfg
        if not curves:
            raise ValueError("need at least one observed curve")
        t_begin = time.perf_counter()
        stats: dict = {}
        curves = sorted(curves, key=lambda c: (len(c.flags), -len(c.t)))[: cfg.max_curves]  # best-constrained first
        need = cfg.min_consistent if cfg.min_consistent > 0 else (2 if len(curves) >= 2 else 1)
        need = max(1, min(need, len(curves)))
        n_curves, W = len(curves), float(time_window_s)
        s, w, n, e = self.bbox
        area = (n - s) * KM_PER_DEG_LAT * 1000.0 * (e - w) * 111320.0 * math.cos(math.radians(0.5 * (s + n)))

        # ---- coarse pass
        sp_c = max(cfg.coarse_m, math.sqrt(area / cfg.max_coarse_nodes))
        cg = Grid.from_bbox(self.bbox, sp_c)
        cla, clo = cg.mesh()
        cobs = observer_positions(cla, clo, self.heights, cfg.ear_height_m)
        flag_unbounded = any({"poorly_constrained_distance", "distance_at_bound"} & set(c.flags) for c in curves)
        dmax = np.inf if flag_unbounded else max(c.distance for c in curves) * cfg.dist_tol + 2 * sp_c
        all_ids = list(range(len(self.tracks)))
        d, t, v = self._all_cpa(cobs, dmax, all_ids)
        delta = self._delta_stack(curves, d, t, v, T0, W, 0.71 * sp_c)
        ok_c = np.zeros(len(cobs), dtype=bool)
        _consistent(np.ascontiguousarray(delta), cfg.time_consistency_s + 2 * 0.71 * sp_c / 50.0, need, ok_c)
        stats["coarse_nodes"], stats["coarse_survivors"] = len(cobs), int(ok_c.sum())
        stats["coarse_spacing_m"] = round(sp_c)
        if not ok_c.any():
            return self._empty(["no (flight, location) pair is consistent with the curves' speed, distance and timing"], stats, t_begin)
        active = sorted({f for f in all_ids if np.isfinite(delta[:, f][:, ok_c]).any()})
        stats["flights_after_coarse"] = len(active)
        stats["t_coarse_s"] = round(time.perf_counter() - t_begin, 2)

        # ---- fine nodes: fine grid restricted to surviving coarse cells (+1 cell)
        surv = ndimage.binary_dilation(ok_c.reshape(cg.shape), iterations=1)
        sp_f = cfg.fine_m
        while True:
            fg = Grid.from_bbox(self.bbox, sp_f)
            fla, flo = fg.mesh()
            ci = np.clip(np.rint((fla - cg.lat[0]) / (cg.lat[1] - cg.lat[0])).astype(int), 0, cg.shape[0] - 1)
            cj = np.clip(np.rint((flo - cg.lon[0]) / (cg.lon[1] - cg.lon[0])).astype(int), 0, cg.shape[1] - 1)
            keep = surv[ci, cj]
            if keep.sum() <= cfg.max_fine_nodes:
                break
            sp_f *= math.sqrt(keep.sum() / cfg.max_fine_nodes) * 1.05
        stats["fine_spacing_m"] = round(sp_f)
        node_lat, node_lon = fla[keep], flo[keep]
        obs = observer_positions(node_lat, node_lon, self.heights, cfg.ear_height_m)
        n_s = len(obs)
        stats["fine_nodes"] = int(n_s)

        slack_f = 0.71 * sp_f
        d, t, v = self._all_cpa(obs, dmax, active)
        delta = self._delta_stack(curves, d, t, v, T0, W, slack_f)
        tol_f = cfg.time_consistency_s + 2 * slack_f / 50.0
        ok_f = np.zeros(n_s, dtype=bool)
        _consistent(np.ascontiguousarray(delta), tol_f, need, ok_f)
        stats["fine_survivors"] = int(ok_f.sum())
        if not ok_f.any():
            return self._empty(["no fine-grid location is consistent with the curves"], stats, t_begin)

        # ---- fine scoring (outlier-tolerant)
        shifts = np.arange(-cfg.shift_range_s, cfg.shift_range_s + 0.5 * cfg.shift_step_s, cfg.shift_step_s)
        n_j = len(shifts)
        n_pts = float(sum(len(c.t) for c in curves))
        cap = np.array([len(c.t) * cfg.outlier_rms_hz**2 for c in curves])  # cost of leaving a curve unexplained
        best_cost = np.full(n_s, np.inf)  # robust total chi2 (Hz^2)
        best_delta = np.full(n_s, np.nan)
        best_assign = np.full((n_s, n_curves), -1, dtype=int)
        best_f0 = np.full((n_s, n_curves), np.nan)
        best_nv = np.zeros((n_s, n_curves), dtype=int)
        best_chi = np.zeros((n_s, n_curves))

        fast = [c.subsample(cfg.prescreen_points) for c in curves]
        n_prescreened = 0
        for k0 in range(n_curves):
            for a0, f0 in enumerate(active):
                nodes0 = np.nonzero(ok_f & np.isfinite(delta[k0, a0]))[0]
                if len(nodes0) == 0:
                    continue
                dref = delta[k0, a0][nodes0]
                # cheap pre-screen of the reference curve, then the full evaluation on the survivors
                cf = fast[k0]
                chi_p, _, _ = self._chi2(f0, cf, obs[nodes0], dref, T0, shifts, dt=cfg.prescreen_dt_s)
                lim = len(cf.t) * (cfg.outlier_rms_hz * cfg.prescreen_factor) ** 2
                ok_p = np.min(np.where(np.isfinite(chi_p), chi_p, np.inf), axis=1) < lim
                if not ok_p.any():
                    continue
                nodes0, dref = nodes0[ok_p], dref[ok_p]
                n_prescreened += int(ok_p.sum())
                chi0, f00, nv0 = self._chi2(f0, curves[k0], obs[nodes0], dref, T0, shifts)
                keep0 = np.isfinite(chi0).any(axis=1) & (np.min(np.where(np.isfinite(chi0), chi0, np.inf), axis=1) < cap[k0])
                if not keep0.any():
                    continue
                nodes0, dref, chi0, f00, nv0 = nodes0[keep0], dref[keep0], chi0[keep0], f00[keep0], nv0[keep0]
                n0 = len(nodes0)
                tot = np.zeros((n0, n_j))
                arg_f = [np.full((n0, n_j), -1, dtype=int) for _ in range(n_curves)]
                val_f0 = [np.full((n0, n_j), np.nan) for _ in range(n_curves)]
                val_nv = [np.zeros((n0, n_j), dtype=int) for _ in range(n_curves)]
                val_chi = [np.full((n0, n_j), cap[k]) for k in range(n_curves)]
                expl0 = chi0 < cap[k0]
                tot += np.where(expl0, chi0, np.inf)
                arg_f[k0] = np.where(expl0, f0, -1)
                val_f0[k0], val_nv[k0], val_chi[k0] = f00, nv0, np.where(expl0, chi0, cap[k0])
                for k, cv in enumerate(curves):
                    if k == k0:
                        continue
                    best_k = np.full((n0, n_j), cap[k])
                    for a1, f1 in enumerate(active):
                        dk = delta[k, a1][nodes0]
                        sel = np.nonzero(np.isfinite(dk) & (np.abs(dk - dref) <= tol_f))[0]
                        if len(sel) == 0:
                            continue
                        chi2, f0v, nv = self._chi2(f1, cv, obs[nodes0[sel]], dref[sel], T0, shifts)
                        better = chi2 < best_k[sel]
                        best_k[sel] = np.where(better, chi2, best_k[sel])
                        arg_f[k][sel] = np.where(better, f1, arg_f[k][sel])
                        val_f0[k][sel] = np.where(better, f0v, val_f0[k][sel])
                        val_nv[k][sel] = np.where(better, nv, val_nv[k][sel])
                        val_chi[k][sel] = np.where(better, chi2, val_chi[k][sel])
                    tot += best_k
                jbest = np.argmin(tot, axis=1)
                rows = np.arange(n0)
                cost = tot[rows, jbest]
                upd = cost < best_cost[nodes0]
                gi = nodes0[upd]
                best_cost[gi] = cost[upd]
                best_delta[gi] = dref[upd] + shifts[jbest[upd]]
                for k in range(n_curves):
                    best_assign[gi, k] = arg_f[k][rows, jbest][upd]
                    best_f0[gi, k] = val_f0[k][rows, jbest][upd]
                    best_nv[gi, k] = val_nv[k][rows, jbest][upd]
                    best_chi[gi, k] = val_chi[k][rows, jbest][upd]
        stats["nodes_after_prescreen"] = n_prescreened
        found = np.isfinite(best_cost)
        best_rms2 = best_cost / n_pts  # robust score used for ranking and the posterior
        stats["t_fine_s"] = round(time.perf_counter() - t_begin, 2)
        if not found.any():
            return self._empty(["the forward model could not explain any curve at any candidate location"], stats, t_begin)

        # ---- modes, refinement, uncertainty, verdict
        lat0, lon0 = float(node_lat.mean()), float(node_lon.mean())
        px, py = _local_xy(node_lat, node_lon, lat0, lon0)
        rms = np.sqrt(np.where(found, best_rms2, np.nan))
        n_eff = min(max(5.0, sum(c.duration for c in curves) / cfg.corr_s), cfg.n_eff_cap)
        rms_min = float(np.nanmin(rms))
        sig0 = max(rms_min, cfg.sigma_floor_hz)
        wgt = np.where(found, np.exp(-0.5 * n_eff * (best_rms2 - rms_min**2) / sig0**2), 0.0)
        wgt = wgt / wgt.sum()
        # A candidate is a *mode*: a connected region of non-negligible posterior. (With a clock
        # offset free inside the time window the answer is often a stripe along a flight track, not
        # a point, so grid spots would split one mode into several.)
        kidx = np.nonzero(keep)[0]
        w2 = np.zeros(fg.shape[0] * fg.shape[1])
        w2[kidx] = wgt
        core = ndimage.binary_dilation(w2.reshape(fg.shape) > 1e-4 * wgt.max(), iterations=3)
        lab, n_lab = ndimage.label(core, structure=np.ones((3, 3)))
        node_lab = lab.ravel()[kidx]
        modes = []
        for lbl in range(1, n_lab + 1):
            m = (node_lab == lbl) & found
            if m.any():
                idx = np.nonzero(m)[0]
                modes.append((float(best_rms2[idx].min()), int(idx[np.argmin(best_rms2[idx])]), idx))
        modes.sort(key=lambda r: r[0])
        modes = modes[: cfg.n_candidates]
        total_mass = float(sum(wgt[m[2]].sum() for m in modes))
        cands: list[Candidate] = []
        do_refine = cfg.refine if refine is None else refine
        for _, i, idx in modes:
            assign = [int(a) for a in best_assign[i]]
            cand = self._candidate(curves, assign, float(node_lat[i]), float(node_lon[i]), float(best_delta[i]), best_chi[i], best_f0[i], best_nv[i])
            if do_refine:
                cand = self._refine(cand, curves, assign, T0, sp_f)
            cand.mass = float(wgt[idx].sum() / total_mass) if total_mass > 0 else 0.0
            cx, cy = _local_xy(cand.lat, cand.lon, lat0, lon0)
            dist = np.hypot(px[idx] - cx, py[idx] - cy)
            o = np.argsort(dist)
            cum = np.cumsum(wgt[idx][o]) / wgt[idx].sum()
            cand.r68_m = float(max(dist[o][min(np.searchsorted(cum, 0.68), len(o) - 1)], sp_f / 2))
            cand.r95_m = float(max(dist[o][min(np.searchsorted(cum, 0.95), len(o) - 1)], sp_f / 2))
            cands.append(cand)
        cands.sort(key=lambda c: c.rms_hz)
        stats["t_total_s"] = round(time.perf_counter() - t_begin, 2)
        stats["n_points"] = int(n_pts)
        stats["best_grid_rms_hz"] = round(float(np.nanmin(rms)), 4)  # robust score incl. unexplained curves
        heat_mask = wgt > 1e-4 * wgt.max()
        verdict, reasons = self._verdict(cands, curves)
        return LocateResult(cands, verdict, reasons, (node_lat[heat_mask], node_lon[heat_mask], wgt[heat_mask]), stats)

    # ---- chance level
    def _coverage(self, t_lo: float, t_hi: float) -> float:
        return float(sum(max(0.0, min(t.t[-1], t_hi) - max(t.t[0], t_lo)) for t in self.tracks))

    def decoy_shifts(self, T0: float, W: float, n: int) -> list[float]:
        """Time shifts (s) that move the clock window past the real one, only where the loaded
        ADS-B data cover a comparable amount of traffic (otherwise a decoy would be unfairly easy)."""
        base = self._coverage(T0 - W, T0 + W)
        step = 2 * W + 120.0
        shifts: list[float] = []
        for m in range(1, 40):
            for sign in (1, -1):
                sft = sign * m * step
                if base > 0 and self._coverage(T0 + sft - W, T0 + sft + W) >= 0.5 * base:
                    shifts.append(sft)
                if len(shifts) >= n:
                    return shifts
        return shifts

    def locate(self, curves: list[ObservedCurve], T0: float, time_window_s: float, decoys: int = 0) -> LocateResult:
        """`search` plus an optional chance-level test against `decoys` shifted-clock searches."""
        res = self.search(curves, T0, time_window_s)
        if decoys > 0 and res.candidates:
            shifts = self.decoy_shifts(T0, time_window_s, decoys)
            best = [self.search(curves, T0 + sft, time_window_s, refine=False).stats.get("best_grid_rms_hz", np.inf) for sft in shifts]
            res.stats["decoy_shifts_s"] = shifts
            res.stats["decoy_best_rms_hz"] = [float(b) for b in best]
            if best:
                real = res.stats["best_grid_rms_hz"]
                n_as_good = sum(b <= real for b in best)
                res.decoy_p = (1 + n_as_good) / (len(best) + 1)
                powered = len(best) >= 9  # p < 0.1 is unreachable with fewer decoys
                if res.verdict != "no_confident_match" and res.decoy_p > 0.1 and (powered or n_as_good > 0):
                    res.verdict = "no_confident_match"
                    res.reasons.append(f"not distinguishable from chance ({n_as_good} of {len(best)} decoys matched as well; p = {res.decoy_p:.2f})")
                elif not powered:
                    res.reasons.append(f"chance-level test is weak: only {len(best)} fair decoys (need 9+ for p < 0.1); none matched as well as the real result")
            else:
                res.reasons.append("chance-level test skipped: the loaded ADS-B window is too short for decoys")
        return res

    # ---- helpers
    def _empty(self, reasons, stats, t_begin) -> LocateResult:
        stats["t_total_s"] = round(time.perf_counter() - t_begin, 2)
        e = np.empty(0)
        return LocateResult([], "no_confident_match", reasons, (e, e, e), stats)

    def _candidate(self, curves, assign, lat, lon, delta, chis, f0s, nvs) -> Candidate:
        """Build a Candidate; `assign[k] < 0` means curve k is left unexplained."""
        flights, chi_sum, n_sum = [], 0.0, 0
        for k, f in enumerate(assign):
            if f < 0:
                flights.append({"curve": curves[k].label or f"curve{k}", "icao": None, "callsign": None,
                                "f0_hz": None, "coverage": 0.0, "explained": False})  # fmt: skip
                continue
            tr = self.tracks[f]
            flights.append({"curve": curves[k].label or f"curve{k}", "icao": tr.icao, "callsign": tr.callsign,
                            "f0_hz": float(f0s[k]), "coverage": float(nvs[k] / len(curves[k].t)), "explained": True})  # fmt: skip
            chi_sum += float(chis[k])
            n_sum += len(curves[k].t)
        rms = math.sqrt(chi_sum / n_sum) if n_sum else float("inf")
        n_exp = sum(1 for f in assign if f >= 0)
        return Candidate(lat, lon, float(self.heights.at(lat, lon)), rms, delta, flights, n_exp, len(curves))

    def _eval_point(self, lat, lon, curves, assign, T0, delta_c, half=2.0, step=0.1):
        """rms (Hz) over the explained curves, best clock offset, per-curve f0 / valid counts / chi2,
        at one location with the flight assignment fixed."""
        cfg = self.cfg
        obs = observer_positions(np.array([lat]), np.array([lon]), self.heights, cfg.ear_height_m)
        shifts = np.arange(-half, half + 0.5 * step, step)
        tot = np.zeros(len(shifts))
        per = []
        n_pts = 0
        for cv, f in zip(curves, assign):
            if f < 0:
                per.append(None)
                continue
            chi2, f0v, nv = self._chi2(f, cv, obs, np.array([delta_c]), T0, shifts)
            tot += chi2[0]
            per.append((chi2[0], f0v[0], nv[0]))
            n_pts += len(cv.t)
        j = int(np.argmin(tot))
        off = shifts[j]
        if 0 < j < len(shifts) - 1 and np.isfinite(tot[j - 1 : j + 2]).all():
            den = tot[j - 1] - 2 * tot[j] + tot[j + 1]
            if den > 0:
                off += float(np.clip(0.5 * (tot[j - 1] - tot[j + 1]) / den, -1, 1) * step)
        f0s = np.array([np.nan if x is None else x[1][j] for x in per])
        nvs = np.array([0 if x is None else x[2][j] for x in per])
        chis = np.array([0.0 if x is None else x[0][j] for x in per])
        rms = math.sqrt(tot[j] / n_pts) if n_pts and np.isfinite(tot[j]) else 1e6
        return rms, delta_c + off, f0s, nvs, chis

    def _refine(self, cand: Candidate, curves, assign, T0, spacing_m) -> Candidate:
        lat0, lon0, d0 = cand.lat, cand.lon, cand.delta_s
        kx, ky = 111320.0 * math.cos(math.radians(lat0)), KM_PER_DEG_LAT * 1000.0
        state = {"delta": d0}

        def fun(p):
            la, lo = lat0 + p[1] / ky, lon0 + p[0] / kx
            r, dl, _, _, _ = self._eval_point(la, lo, curves, assign, T0, state["delta"])
            state["delta"] = 0.5 * state["delta"] + 0.5 * dl  # follow the clock offset
            return r

        res = minimize(fun, [0.0, 0.0], method="Nelder-Mead",
                       options={"initial_simplex": np.array([[0, 0], [spacing_m / 2, 0], [0, spacing_m / 2]]), "xatol": 0.5, "fatol": 1e-4, "maxiter": 120})  # fmt: skip
        la, lo = lat0 + res.x[1] / ky, lon0 + res.x[0] / kx
        r, dl, f0s, nvs, chis = self._eval_point(la, lo, curves, assign, T0, state["delta"])
        if r > cand.rms_hz:  # keep the grid result if the optimiser did not improve it
            return cand
        out = self._candidate(curves, assign, la, lo, dl, chis, f0s, nvs)
        out.refined = True
        return out

    def _verdict(self, cands: list[Candidate], curves) -> tuple[str, list[str]]:
        cfg = self.cfg
        if not cands:
            return "no_confident_match", ["no candidate survived"]
        best = cands[0]
        reasons = []
        explained = [f for f in best.flights if f["explained"]]
        if not explained:
            return "no_confident_match", ["no curve is explained by any flight"]
        if best.rms_hz > cfg.max_rms_hz:
            reasons.append(f"the explained curves fit poorly (rms {best.rms_hz:.2f} Hz > {cfg.max_rms_hz} Hz)")
        cover = min(f["coverage"] for f in explained)
        if cover < 0.7:
            reasons.append(f"a matched flight covers only {cover:.0%} of its curve")
        if reasons:
            return "no_confident_match", reasons
        note = f"{best.n_explained} of {best.n_curves} curves explained"
        if best.n_explained == 1 and best.n_curves > 1:
            return "no_confident_match", [f"only {note}: one curve alone can match some flight by chance, and the others match no flight (aircraft without ADS-B, or false ridges)"]
        if best.mass < cfg.min_mass:
            others = [c for c in cands[1:] if c.mass > 0.1]
            return "ambiguous", [f"{note}; best candidate holds {best.mass:.0%} of the posterior, {len(others)} other plausible location(s)"]
        return "confident", [f"{note}, rms {best.rms_hz:.2f} Hz, {best.mass:.0%} of posterior mass within ~{best.r95_m:.0f} m"]
