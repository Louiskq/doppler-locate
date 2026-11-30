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
    time_sigma_s: float = 0.0  # uncertainty of t_emit_cpa (0 = trust the fit; large for ridges with an extrapolated closest approach)

    @classmethod
    def from_fit(cls, group: HarmonicGroup, fit: CurveFit, max_points: int = 300, label: str = "") -> ObservedCurve:
        t, f, k = group.stacked()
        keep = fit.kept(len(t))  # points the fit rejected as outliers are not passed on
        t, f, k = t[keep], f[keep], k[keep]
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
        return ObservedCurve(self.t[::stride], self.f[::stride], self.k[::stride], self.t_emit_cpa, self.speed, self.distance, self.flags, self.label, self.time_sigma_s)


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
    clock_slack_s: float = 6.0  # the fitted clock offset must lie within the stated time window plus this
    shift_range_s: float = 6.0
    shift_step_s: float = 0.25
    dt_grid_s: float = 0.1
    prescreen_points: int = 40  # cheap first look at the reference curve: few points ...
    prescreen_dt_s: float = 0.25  # ... on a coarse time grid
    wide_step_s: float = 0.5  # clock-offset step when the reference curve's timing is unreliable
    wide_dt_s: float = 0.25  # coarser time grid for those (their ridges vary slowly)
    seed_chi_ratio: float = 4.0  # coarse seeds: chi2 within this factor of the best (rank-based: absolute scores are uninformative)
    fine_chi_ratio: float = 9.0  # same idea at the fine pre-screen for wide-reference hypotheses
    max_seeds: int = 12
    prescreen_factor: float = 1.0  # ... and a lenient threshold (x outlier_rms_hz)
    max_missing_frac: float = 0.3
    missing_penalty_hz: float = 10.0
    ear_height_m: float = 1.5
    sigma_floor_hz: float = 1.0  # noise + model-error floor for the posterior
    corr_s: float = 0.5  # spectrogram window: sets the number of independent points
    n_eff_cap: float = 20.0  # model errors are systematic and do not average down: temper the posterior
    n_candidates: int = 8
    refine: bool = True
    good_match_rms_hz: float = 2.0  # a curve counts toward the number of matched flights only if it fits this well
    max_rms_hz: float = 3.0  # explained curves worse than this => "no confident match"
    outlier_rms_hz: float = 8.0  # an unexplained curve costs this rms; a curve fitting worse is left unexplained
    min_consistent: int = 0  # curves that must share a flight + clock offset for a node to survive (0 = auto: 2 if there are 2+ curves, else 1)
    max_curves: int = 10  # keep the best-constrained curves only (cost grows with their number)
    n_reference: int = 4  # curves tried as the clock-offset reference (an answer needs >= 2 explained curves, so one is among the best)
    min_mass: float = 0.6  # posterior mass the best candidate must hold to be "confident"


# ----------------------------------------------------------------------------- kernels


@njit(parallel=True, cache=True)
def _consistent(delta, tol, need, sig, out):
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
                        if (not np.isnan(dk)) and abs(dk - d0) <= tol + sig[k0] + sig[k]:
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
    score_hz: float = float("inf")  # robust score: rms over ALL curves, unexplained ones at the outlier cost (ranking key)
    n_flights: int = 0  # distinct flights whose curve fits WELL (rms <= good_match_rms_hz); poor matches do not count
    n_good: int = 0  # curves that fit well
    harmonic_pair: bool = False  # two explained curves of one flight, from different harmonic families, have an integer frequency ratio
    n_sources: int = 0  # harmonic families (independent sound sources) among the curves that fit well
    mass: float = 0.0  # share of the posterior held by this candidate's mode
    r68_m: float = float("nan")
    r95_m: float = float("nan")
    refined: bool = False

    def to_dict(self) -> dict:
        return {
            "lat": self.lat, "lon": self.lon, "ground_height_m": self.ground_height_m,
            "rms_hz": self.rms_hz, "clock_offset_s": self.delta_s, "flights": self.flights,
            "curves_explained": self.n_explained, "curves_total": self.n_curves,
            "score_hz": self.score_hz, "flights_matched_well": self.n_flights, "curves_matched_well": self.n_good, "sources_matched_well": self.n_sources, "harmonic_pair": self.harmonic_pair,
            "posterior_mass": self.mass, "radius_68_m": self.r68_m, "radius_95_m": self.r95_m,
            "refined": self.refined,
        }  # fmt: skip


@dataclass
class LocateResult:
    candidates: list[Candidate]
    verdict: str  # "confident" (passed a powered chance test) | "likely" (all checks pass, chance not tested) | "ambiguous" | "no_confident_match"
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


# ----------------------------------------------------------------------------- chance level


def decoy_shifts(tracks: list[AircraftTrack], T0: float, W: float, n: int) -> list[float]:
    """Time shifts (s) that move the clock window past the real one, only where the loaded
    ADS-B data cover a comparable amount of traffic (otherwise a decoy would be unfairly easy)."""

    def coverage(t_lo: float, t_hi: float) -> float:
        return float(sum(max(0.0, min(t.t[-1], t_hi) - max(t.t[0], t_lo)) for t in tracks))

    base = coverage(T0 - W, T0 + W)
    step = 2 * W + 120.0
    shifts: list[float] = []
    for m in range(1, 40):
        for sign in (1, -1):
            sft = sign * m * step
            if base > 0 and coverage(T0 + sft - W, T0 + sft + W) >= 0.5 * base:
                shifts.append(sft)
            if len(shifts) >= n:
                return shifts
    return shifts


CHANCE_MARGIN = 0.10  # a decoy within this fraction of the real score counts as matching as well


def apply_chance_test(res: LocateResult, real: float, shifts: list[float], best: list[float], margin: float = CHANCE_MARGIN) -> None:
    """Compare the real search's best score with those of shifted-clock decoy searches (same data,
    wrong time) and update the verdict in place. Lower scores are better.

    A decoy counts as matching as well when its score is within `margin` of the real one, not only when
    it is lower: scores a few per cent apart are a tie (the score itself moves that much with the grid,
    the ridge points kept, and the ADS-B sampling). Counting only strict wins let a real score 4 % better
    than all 9 decoys pass at p = 0.10 on the Livermore passage N748SP, with the wrong flights."""
    res.stats["decoy_shifts_s"] = shifts
    res.stats["decoy_best_rms_hz"] = [float(b) for b in best]
    res.stats["chance_margin"] = margin
    if not best:
        res.reasons.append("chance-level test skipped: the loaded ADS-B window is too short for decoys")
        return
    n_as_good = sum(b <= real * (1.0 + margin) for b in best)
    res.decoy_p = (1 + n_as_good) / (len(best) + 1)
    powered = len(best) >= 9  # p < 0.1 is unreachable with fewer decoys
    if res.verdict in ("likely", "ambiguous") and res.decoy_p > 0.1 and (powered or n_as_good > 0):
        res.verdict = "no_confident_match"
        res.reasons.append(f"not distinguishable from chance ({n_as_good} of {len(best)} decoys matched as well, to within {margin:.0%}; p = {res.decoy_p:.2f})")
    elif res.verdict == "likely" and powered:
        res.verdict = "confident"
        res.reasons.append(f"passed the chance test (p = {res.decoy_p:.2f}, {len(best)} decoys)")
    elif not powered:
        res.reasons.append(f"chance-level test is weak: only {len(best)} fair decoys (need 9+ for p < 0.1); none matched to within {margin:.0%} of the real result")


def _small_ratios(max_n: int = 8) -> list[float]:
    return sorted({p / q for p in range(1, max_n + 1) for q in range(1, max_n + 1) if math.gcd(p, q) == 1})


def harmonic_families(curves: list[ObservedCurve], min_overlap_s: float = 2.0, ratio_tol: float = 0.007, rms_tol: float = 0.012, min_swing: float = 0.01) -> list[int]:
    """Family id per curve: curves that are harmonics of ONE sound source share an id.

    Two curves are linked when they overlap in time and one stays a fixed small-integer ratio p/q of the
    other (p, q <= 8; within `ratio_tol`, residual rms within `rms_tol` of the frequency) while it bends
    by at least `min_swing` of its frequency over the overlap (so the shared shape is evidence, not two
    flat tones). Links are transitive, so harmonics further apart (e.g. 3 and 14) join through others.
    Linked curves are one aircraft: the search must explain them with one flight, and they count as one
    source. (On the Livermore passages true harmonic pairs deviate <= 0.6 % from p/q with <= 1.2 % rms.)
    Linking two different sources by mistake only makes a match harder, never easier.
    """
    n = len(curves)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ratios = np.array(_small_ratios())
    for i in range(n):
        for j in range(i + 1, n):
            a, b = curves[i], curves[j]
            if len(a.t) < 2 or len(b.t) < 2:
                continue
            lo, hi = max(a.t.min(), b.t.min()), min(a.t.max(), b.t.max())
            if hi - lo < min_overlap_s:
                continue
            m = (a.t >= lo) & (a.t <= hi)
            if m.sum() < 10:
                continue
            fa = a.f[m] / a.k[m]
            ob = np.argsort(b.t, kind="stable")  # stacked harmonics need not be in time order
            fb = np.interp(a.t[m], b.t[ob], (b.f / b.k)[ob])
            fmid = float(np.median(fa))
            if np.percentile(fa, 95) - np.percentile(fa, 5) < min_swing * fmid:
                continue
            r0 = float(np.median(fa / fb))
            r = ratios[np.argmin(np.abs(ratios - r0))]
            if abs(r - r0) > ratio_tol * r:
                continue
            if math.sqrt(float(np.mean((fa - r * fb) ** 2))) <= rms_tol * fmid:
                parent[root(i)] = root(j)
    ids: dict[int, int] = {}
    return [ids.setdefault(root(i), len(ids)) for i in range(n)]


def _harmonic_pair(assign, f0s, families=None, tol: float = 0.03) -> bool:
    """True if two explained curves of one flight have source-frequency products h = k*f0 in an
    integer ratio (2..8): two ridges that agree on a flight *and* are harmonics are not a coincidence.

    Curves of one harmonic family are excluded: the search makes them share a flight, and their
    frequencies are in that ratio by construction, so their agreement is not independent evidence."""
    fams = list(range(len(assign))) if families is None else list(families)
    by_flight: dict[int, list[tuple[float, int]]] = {}
    for f, h, g in zip(assign, f0s, fams):
        if f >= 0 and np.isfinite(h):
            by_flight.setdefault(int(f), []).append((float(h), g))
    for hs in by_flight.values():
        for hi, gi in hs:
            for hj, gj in hs:
                if gi != gj and hi > 0:
                    r = hj / hi
                    if 1.9 <= r <= 8.1 and abs(r - round(r)) <= tol * round(r):
                        return True
    return False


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
        geoms: list[TrackGeometry] | None = None,
    ):
        self.cfg = cfg or SearchConfig()
        self.bbox, self.heights, self.say = bbox, heights, progress or (lambda m: None)
        if not heights.covers(bbox):
            raise ValueError("the height field does not cover the search bbox")
        self.tracks = tracks
        if geoms is not None and len(geoms) != len(tracks):
            raise ValueError("geoms must match tracks one-to-one")
        self.geoms = geoms if geoms is not None else [TrackGeometry(t) for t in tracks]  # shareable: building them is slow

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
            ok &= np.abs(delta) <= W + max(cfg.delta_slack_s, curve.time_sigma_s) + slack_m / np.maximum(v, 30.0)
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
    def _chi2(self, flight: int, curve: ObservedCurve, obs, delta_ref, T0, shifts, dt: float | None = None, shift_range: float | None = None):
        cfg = self.cfg
        dt = cfg.dt_grid_s if dt is None else dt
        sr = cfg.shift_range_s if shift_range is None else shift_range
        n = len(obs)
        tau0 = curve.t.min() - sr - 2 * dt
        n_m = math.ceil((curve.duration + 2 * sr) / dt) + 5
        t_rel = tau0 + dt * np.arange(n_m)
        chi2, f0, nv = np.empty((n, len(shifts))), np.empty((n, len(shifts))), np.empty((n, len(shifts)), dtype=np.int64)
        step = max(1, int(4e6 // n_m))  # bound the ratio-grid memory
        for a in range(0, n, step):
            b = min(a + step, n)
            R = predict_ratio(self.tracks[flight], obs[a:b], t_rel, cfg.c, cfg.wind, t_offsets=T0 + delta_ref[a:b]).ratio
            _chi2_kernel(R, tau0, dt, curve.t, curve.f, curve.k, shifts, cfg.missing_penalty_hz**2,
                         cfg.max_missing_frac, chi2[a:b], f0[a:b], nv[a:b])  # fmt: skip
        return chi2, f0, nv

    def search(self, curves: list[ObservedCurve], T0: float, time_window_s: float, refine: bool | None = None,
               families: list[int] | None = None) -> LocateResult:
        """Locate the listener. `families` (one id per curve; default: `harmonic_families`) marks curves of one
        sound source, which must be explained by one flight."""
        cfg = self.cfg
        if not curves:
            raise ValueError("need at least one observed curve")
        t_begin = time.perf_counter()
        stats: dict = {}
        if families is not None and len(families) != len(curves):
            raise ValueError("families must give one id per curve")
        order = sorted(range(len(curves)), key=lambda i: (len(curves[i].flags), -len(curves[i].t)))[: cfg.max_curves]  # best-constrained first
        curves = [curves[i] for i in order]
        fam = harmonic_families(curves) if families is None else [families[i] for i in order]
        stats["sources"] = len(set(fam))  # independent sound sources among the curves
        need = cfg.min_consistent if cfg.min_consistent > 0 else (2 if len(curves) >= 2 else 1)
        need = max(1, min(need, len(curves)))
        n_curves, W = len(curves), float(time_window_s)
        clock_lim = W + cfg.clock_slack_s  # the recording clock is only trusted to the stated window
        self._clock_lim = clock_lim
        self._fam = fam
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
        delta_c, tcpa_c = delta, t  # coarse delta / CPA times: kept for seeding the wide clock search below
        ok_c = np.zeros(len(cobs), dtype=bool)
        sig = np.array([c.time_sigma_s for c in curves])
        _consistent(np.ascontiguousarray(delta), cfg.time_consistency_s + 2 * 0.71 * sp_c / 50.0, need, sig, ok_c)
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
        tcpa_f = t
        delta = self._delta_stack(curves, d, t, v, T0, W, slack_f)
        tol_f = cfg.time_consistency_s + 2 * slack_f / 50.0
        ok_f = np.zeros(n_s, dtype=bool)
        _consistent(np.ascontiguousarray(delta), tol_f, need, sig, ok_f)
        stats["fine_survivors"] = int(ok_f.sum())
        if not ok_f.any():
            return self._empty(["no fine-grid location is consistent with the curves"], stats, t_begin)

        # ---- fine scoring (outlier-tolerant)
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
        shifts = np.arange(-cfg.shift_range_s, cfg.shift_range_s + 0.5 * cfg.shift_step_s, cfg.shift_step_s)
        n_j = len(shifts)
        chunk = max(100, int(3e6 // n_j))
        fx, fy = _local_xy(node_lat, node_lon, float(np.mean(self.bbox[::2])), float(np.mean(self.bbox[1::2])))
        cx, cy = _local_xy(cla, clo, float(np.mean(self.bbox[::2])), float(np.mean(self.bbox[1::2])))
        n_seeds = 0
        others: list[dict[int, list[int]]] = []  # per reference curve: family id -> the other curves in it
        for k0 in range(n_curves):
            groups: dict[int, list[int]] = {}
            for k in range(n_curves):
                if k != k0:
                    groups.setdefault(fam[k], []).append(k)
            others.append(groups)
        for k0 in range(min(cfg.n_reference, n_curves)):
            # a reference curve with unreliable timing is first located on the *coarse* grid over a wide
            # clock-offset range (ranking is sharp even at 1 km spacing); the best coarse nodes seed the
            # fast narrow-window fine pass below
            wide = sig[k0] > cfg.shift_range_s
            half_w = sig[k0] + tol_f
            shifts_w = np.arange(-half_w, half_w + 0.5 * cfg.wide_step_s, cfg.wide_step_s)
            for a0, f0 in enumerate(active):
                if wide:
                    nc = np.nonzero(ok_c & np.isfinite(delta_c[k0, f0]))[0]
                    if len(nc) == 0:
                        continue
                    dref_c = delta_c[k0, f0][nc]
                    chi_c, _, _ = self._chi2(f0, curves[k0], cobs[nc], dref_c, T0, shifts_w, dt=cfg.wide_dt_s, shift_range=half_w)
                    chi_c = np.where(np.abs(dref_c[:, None] + shifts_w[None, :]) <= clock_lim, chi_c, np.inf)
                    cmin = np.min(np.where(np.isfinite(chi_c), chi_c, np.inf), axis=1)
                    if not np.isfinite(cmin).any() or cmin.min() >= cap[k0]:
                        continue
                    jc = np.argmin(np.where(np.isfinite(chi_c), chi_c, np.inf), axis=1)
                    pick = np.nonzero(cmin <= min(cfg.seed_chi_ratio * max(cmin.min(), 1e-6), cap[k0]))[0]
                    pick = pick[np.argsort(cmin[pick])][: cfg.max_seeds]
                    n_seeds += len(pick)
                    chosen_dref = np.full(n_s, np.nan)
                    best_c = np.full(n_s, np.inf)
                    for q in pick:
                        near = np.hypot(fx - cx[nc[q]], fy - cy[nc[q]]) <= 1.6 * sp_c
                        better = near & (cmin[q] < best_c)
                        # clock offset and along-track position trade off: moving the listener changes the
                        # flight's closest-approach time, so shift the reference offset by that change
                        chosen_dref[better] = dref_c[q] + shifts_w[jc[q]] + (tcpa_f[a0][better] - tcpa_c[f0, nc[q]])
                        best_c[better] = cmin[q]
                    nodes0 = np.nonzero(np.isfinite(chosen_dref))[0]
                    dref = chosen_dref[nodes0]
                else:
                    nodes0 = np.nonzero(ok_f & np.isfinite(delta[k0, a0]))[0]
                    dref = delta[k0, a0][nodes0]
                if len(nodes0) == 0:
                    continue
                dt_h, half, dt_pre = None, cfg.shift_range_s, cfg.prescreen_dt_s
                # cheap pre-screen of the reference curve (chunked), then the full evaluation on the survivors
                cf = fast[k0]
                lim = len(cf.t) * (cfg.outlier_rms_hz * cfg.prescreen_factor) ** 2
                pre_min = np.full(len(nodes0), np.inf)
                for c0 in range(0, len(nodes0), chunk):
                    sl = slice(c0, c0 + chunk)
                    chi_p, _, _ = self._chi2(f0, cf, obs[nodes0[sl]], dref[sl], T0, shifts, dt=dt_pre, shift_range=half)
                    pre_min[sl] = np.min(np.where(np.isfinite(chi_p), chi_p, np.inf), axis=1)
                # absolute scores are weakly informative (most nodes score < 8 Hz): after a wide seeding keep
                # only nodes close to the best score of this hypothesis
                thr = min(lim, cfg.fine_chi_ratio * max(float(pre_min.min()), 1e-9)) if wide else lim
                ok_p = pre_min < thr
                if not ok_p.any():
                    continue
                nodes0, dref = nodes0[ok_p], dref[ok_p]
                n_prescreened += int(ok_p.sum())
                for c0 in range(0, len(nodes0), chunk):
                    nodes_c, dref_c = nodes0[c0 : c0 + chunk], dref[c0 : c0 + chunk]
                    chi0, f00, nv0 = self._chi2(f0, curves[k0], obs[nodes_c], dref_c, T0, shifts, dt=dt_h, shift_range=half)
                    keep0 = np.min(np.where(np.isfinite(chi0), chi0, np.inf), axis=1) < cap[k0]
                    if not keep0.any():
                        continue
                    nodes_c, dref_c, chi0, f00, nv0 = nodes_c[keep0], dref_c[keep0], chi0[keep0], f00[keep0], nv0[keep0]
                    n0 = len(nodes_c)
                    tot = np.zeros((n0, n_j))
                    arg_f = [np.full((n0, n_j), -1, dtype=int) for _ in range(n_curves)]
                    val_f0 = [np.full((n0, n_j), np.nan) for _ in range(n_curves)]
                    val_nv = [np.zeros((n0, n_j), dtype=int) for _ in range(n_curves)]
                    val_chi = [np.full((n0, n_j), cap[k]) for k in range(n_curves)]
                    expl0 = chi0 < cap[k0]
                    tot += np.where(expl0, chi0, np.inf)
                    arg_f[k0] = np.where(expl0, f0, -1)
                    val_f0[k0], val_nv[k0], val_chi[k0] = f00, nv0, np.where(expl0, chi0, cap[k0])
                    # every other curve picks its best flight; the curves of one harmonic family (one sound
                    # source) must share a flight, and the reference curve's family must use its flight
                    for fid, members in others[k0].items():
                        pairs = [(a0, f0)] if fid == fam[k0] else list(enumerate(active))
                        best_fam = np.full((n0, n_j), float(sum(cap[k] for k in members)))
                        for a1, f1 in pairs:
                            tot_f = np.zeros((n0, n_j))
                            per_k = []
                            for k in members:
                                ck = np.full((n0, n_j), cap[k])
                                dk = delta[k, a1][nodes_c]
                                sel = np.nonzero(np.isfinite(dk) & (np.abs(dk - dref_c) <= tol_f + sig[k0] + sig[k]))[0]
                                if len(sel):
                                    chi2, f0v, nv = self._chi2(f1, curves[k], obs[nodes_c[sel]], dref_c[sel], T0, shifts, dt=dt_h, shift_range=half)
                                    ck[sel] = np.minimum(chi2, cap[k])  # worse than the cap: left unexplained
                                    per_k.append((k, sel, chi2, f0v, nv))
                                tot_f += ck
                            if not per_k:
                                continue
                            better = tot_f < best_fam
                            if not better.any():
                                continue
                            best_fam = np.where(better, tot_f, best_fam)
                            for k in members:  # the family switches to flight f1 where it is better
                                arg_f[k][better] = -1
                                val_chi[k][better] = cap[k]
                            for k, sel, chi2, f0v, nv in per_k:
                                b = better[sel]
                                expl = b & (chi2 < cap[k])
                                rows_e = sel[:, None].repeat(n_j, axis=1)[expl]
                                cols_e = np.nonzero(expl)[1]
                                arg_f[k][rows_e, cols_e] = f1
                                val_f0[k][rows_e, cols_e] = f0v[expl]
                                val_nv[k][rows_e, cols_e] = nv[expl]
                                val_chi[k][rows_e, cols_e] = chi2[expl]
                        tot += best_fam
                    tot = np.where(np.abs(dref_c[:, None] + shifts[None, :]) <= clock_lim, tot, np.inf)
                    jbest = np.argmin(tot, axis=1)
                    rows = np.arange(n0)
                    cost = tot[rows, jbest]
                    upd = cost < best_cost[nodes_c]
                    gi = nodes_c[upd]
                    best_cost[gi] = cost[upd]
                    best_delta[gi] = dref_c[upd] + shifts[jbest[upd]]
                    for k in range(n_curves):
                        best_assign[gi, k] = arg_f[k][rows, jbest][upd]
                        best_f0[gi, k] = val_f0[k][rows, jbest][upd]
                        best_nv[gi, k] = val_nv[k][rows, jbest][upd]
                        best_chi[gi, k] = val_chi[k][rows, jbest][upd]
        stats["nodes_after_prescreen"] = n_prescreened
        stats["wide_seeds"] = int(n_seeds)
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
        cands: list[Candidate] = []
        do_refine = cfg.refine if refine is None else refine
        for _, i, idx in modes:
            assign = [int(a) for a in best_assign[i]]
            cand = self._candidate(curves, assign, float(node_lat[i]), float(node_lon[i]), float(best_delta[i]), best_chi[i], best_f0[i], best_nv[i])
            if do_refine:
                cand = self._refine(cand, curves, assign, T0, sp_f)
            cand.mass = float(wgt[idx].sum())  # share of the WHOLE posterior (wgt sums to 1), not of the reported modes only
            cx, cy = _local_xy(cand.lat, cand.lon, lat0, lon0)
            dist = np.hypot(px[idx] - cx, py[idx] - cy)
            o = np.argsort(dist)
            cum = np.cumsum(wgt[idx][o]) / wgt[idx].sum()
            cand.r68_m = float(max(dist[o][min(np.searchsorted(cum, 0.68), len(o) - 1)], sp_f / 2))
            cand.r95_m = float(max(dist[o][min(np.searchsorted(cum, 0.95), len(o) - 1)], sp_f / 2))
            cands.append(cand)
        cands.sort(key=lambda c: c.score_hz)  # robust score: explaining more curves must win
        stats["t_total_s"] = round(time.perf_counter() - t_begin, 2)
        stats["n_points"] = int(n_pts)
        stats["best_grid_rms_hz"] = round(float(np.nanmin(rms)), 4)  # robust score incl. unexplained curves
        heat_mask = wgt > 1e-4 * wgt.max()
        verdict, reasons = self._verdict(cands, curves)
        return LocateResult(cands, verdict, reasons, (node_lat[heat_mask], node_lon[heat_mask], wgt[heat_mask]), stats)

    # ---- chance level
    def decoy_shifts(self, T0: float, W: float, n: int) -> list[float]:
        return decoy_shifts(self.tracks, T0, W, n)

    def locate(self, curves: list[ObservedCurve], T0: float, time_window_s: float, decoys: int = 0) -> LocateResult:
        """`search` plus an optional chance-level test against `decoys` shifted-clock searches."""
        res = self.search(curves, T0, time_window_s)
        stale = "; not tested against chance (use decoys >= 9)"
        if decoys > 0:  # a chance test was requested: drop the 'untested' caveat (the outcome is appended below)
            res.reasons = [r.replace(stale, "") for r in res.reasons]
        if decoys > 0 and res.candidates and res.verdict != "no_confident_match":
            shifts = self.decoy_shifts(T0, time_window_s, decoys)
            best = [self.search(curves, T0 + sft, time_window_s, refine=False).stats.get("best_grid_rms_hz", np.inf) for sft in shifts]
            apply_chance_test(res, res.stats["best_grid_rms_hz"], shifts, best)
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
            rms_k = math.sqrt(float(chis[k]) / len(curves[k].t))
            flights[-1]["rms_hz"] = rms_k
            flights[-1]["good"] = rms_k <= self.cfg.good_match_rms_hz
        rms = math.sqrt(chi_sum / n_sum) if n_sum else float("inf")
        n_all = sum(len(cv.t) for cv in curves)
        cap_sum = sum(len(curves[k].t) for k, f in enumerate(assign) if f < 0) * self.cfg.outlier_rms_hz**2
        score = math.sqrt((chi_sum + cap_sum) / n_all) if n_all else float("inf")
        n_exp = sum(1 for f in assign if f >= 0)
        cand = Candidate(lat, lon, float(self.heights.at(lat, lon)), rms, delta, flights, n_exp, len(curves))
        cand.score_hz = score
        good = [f if (f >= 0 and fl.get("good")) else -1 for f, fl in zip(assign, flights)]
        cand.n_good = sum(1 for g in good if g >= 0)
        cand.n_flights = len({g for g in good if g >= 0})
        fam = getattr(self, "_fam", None)
        fam = fam if fam is not None and len(fam) == len(assign) else list(range(len(assign)))
        cand.harmonic_pair = _harmonic_pair(good, f0s, fam)
        cand.n_sources = len({fam[k] for k, g in enumerate(good) if g >= 0})  # independent sources among the good curves
        return cand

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
            return r + 10.0 * max(0.0, abs(dl) - getattr(self, "_clock_lim", np.inf))  # stay inside the stated window

        res = minimize(fun, [0.0, 0.0], method="Nelder-Mead",
                       options={"initial_simplex": np.array([[0, 0], [spacing_m / 2, 0], [0, spacing_m / 2]]), "xatol": 0.5, "fatol": 1e-4, "maxiter": 120})  # fmt: skip
        la, lo = lat0 + res.x[1] / ky, lon0 + res.x[0] / kx
        r, dl, f0s, nvs, chis = self._eval_point(la, lo, curves, assign, T0, state["delta"])
        if r > cand.rms_hz or abs(dl) > getattr(self, "_clock_lim", np.inf):  # keep the grid result if the optimiser did not improve it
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
        if best.n_good == 0:
            return "no_confident_match", [f"no curve fits well (best rms {best.rms_hz:.2f} Hz; a good match is <= {cfg.good_match_rms_hz} Hz)"]
        if best.rms_hz > cfg.max_rms_hz:
            reasons.append(f"the explained curves fit poorly (rms {best.rms_hz:.2f} Hz > {cfg.max_rms_hz} Hz)")
        cover = min(f["coverage"] for f in explained)
        if cover < 0.7:
            reasons.append(f"a matched flight covers only {cover:.0%} of its curve")
        if reasons:
            return "no_confident_match", reasons
        poor = best.n_explained - best.n_good
        note = (f"{best.n_good} of {best.n_curves} curves matched well ({best.n_flights} flight{'s' if best.n_flights != 1 else ''})"
                + (f", {poor} more only roughly (> {cfg.good_match_rms_hz} Hz) and not counted" if poor else ""))
        fam = getattr(self, "_fam", None)
        n_src = len(set(fam)) if fam is not None and len(fam) == best.n_curves else best.n_curves
        if n_src < best.n_curves:
            note += f"; the {best.n_curves} curves are harmonics of {n_src} sound source{'s' if n_src != 1 else ''}"
        if best.n_flights == 1 and n_src > 1 and not best.harmonic_pair:
            return "no_confident_match", [f"only {note}: a single curve can match some flight by chance, and the rest match no flight (aircraft without ADS-B, or false ridges)"]
        if best.n_flights == 1:
            return "ambiguous", [f"{note}: one aircraft cannot pin a position (left/right of its track and the clock offset stay ambiguous)"]
        if best.mass < cfg.min_mass:
            others = [c for c in cands[1:] if c.mass > 0.1]
            return "ambiguous", [f"{note}; best candidate holds {best.mass:.0%} of the posterior, {len(others)} other plausible location(s)"]
        return "likely", [f"{note}, rms {best.rms_hz:.2f} Hz, {best.mass:.0%} of posterior mass within ~{best.r95_m:.0f} m; not tested against chance (use decoys >= 9)"]
