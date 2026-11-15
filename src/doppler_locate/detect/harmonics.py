"""Group tracks that are harmonics of one source.

Harmonics of a moving source are scaled by the *same* Doppler factor at every instant, so
their frequency ratio is constant in time and equal to a ratio of small integers. Requiring a
time-constant ratio is much stronger than an integer-ratio test alone: unrelated sources do
not keep a constant ratio while the Doppler factor changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .types import HarmonicGroup, Track


@dataclass(frozen=True)
class HarmonicConfig:
    max_harmonic: int = 8
    ratio_spread_tol: float = 0.006  # robust relative spread of f_b/f_a over the overlap
    rational_tol: float = 0.012  # |ratio - p/q| / ratio
    min_overlap_s: float = 2.0
    max_interp_gap_s: float = 0.3


def _robust_spread(x: np.ndarray) -> float:
    med = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - med)) / med)


def pair_ratio(a: Track, b: Track, cfg: HarmonicConfig) -> float | None:
    """Median f_b/f_a over the overlap if it is time-constant and near a small rational."""
    lo, hi = max(a.times[0], b.times[0]), min(a.times[-1], b.times[-1])
    if hi - lo < cfg.min_overlap_s:
        return None
    m = (a.times >= lo) & (a.times <= hi)
    ta, fa = a.times[m], a.freqs[m]
    pos = np.clip(np.searchsorted(b.times, ta), 1, len(b.times) - 1)
    near = np.minimum(np.abs(b.times[pos] - ta), np.abs(b.times[pos - 1] - ta))
    ok = near <= cfg.max_interp_gap_s
    if ok.sum() < 10 or (ta[ok][-1] - ta[ok][0]) < cfg.min_overlap_s:
        return None
    ratio = np.interp(ta[ok], b.times, b.freqs) / fa[ok]
    if _robust_spread(ratio) > cfg.ratio_spread_tol:
        return None
    med = float(np.median(ratio))
    frac = Fraction(med).limit_denominator(cfg.max_harmonic)
    if frac.numerator > cfg.max_harmonic or abs(med - float(frac)) / med > cfg.rational_tol:
        return None
    return med


def _assign_numbers(rel: np.ndarray, cfg: HarmonicConfig) -> tuple[int, np.ndarray] | None:
    """Smallest q so that q * rel are all near integers (rel[0] == 1 is the lowest track)."""
    for q in range(1, cfg.max_harmonic + 1):
        n = q * rel
        nr = np.round(n)
        if np.all(nr >= 1) and np.all(nr <= cfg.max_harmonic * 2) and np.all(
            np.abs(n - nr) <= np.maximum(0.06, 0.01 * n)
        ):
            return q, nr.astype(int)
    return None


def group_harmonics(tracks: list[Track], cfg: HarmonicConfig | None = None) -> list[HarmonicGroup]:
    cfg = cfg or HarmonicConfig()
    n = len(tracks)
    edge: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(n):
            if i != j and np.median(tracks[j].freqs) > np.median(tracks[i].freqs):
                r = pair_ratio(tracks[i], tracks[j], cfg)
                if r is not None:
                    edge[(i, j)] = r
                    edge[(j, i)] = 1.0 / r

    seen: set[int] = set()
    groups: list[HarmonicGroup] = []
    order = sorted(range(n), key=lambda i: float(np.median(tracks[i].freqs)))
    for root in order:
        if root in seen:
            continue
        # BFS from the lowest-frequency unseen track, accumulating ratios to the root
        rel = {root: 1.0}
        queue = [root]
        while queue:
            cur = queue.pop(0)
            for (a, b), r in edge.items():
                if a == cur and b not in rel and b not in seen:
                    rel[b] = rel[a] * r
                    queue.append(b)
        members = sorted(rel, key=lambda i: rel[i])
        assigned = None
        while members:
            assigned = _assign_numbers(np.array([rel[i] for i in members]), cfg)
            if assigned is not None:
                break
            # drop the member whose ratio is least integer-like at q=1 and retry
            err = [abs(rel[i] - round(rel[i])) for i in members]
            members.pop(int(np.argmax(err)) if len(members) > 1 else 0)
            if members and members[0] != root and root in rel:
                members = [root] + [m for m in members if m != root]
        if not members or assigned is None:
            members, assigned = [root], (1, np.array([1]))
        _, nums = assigned
        seen.update(members)
        groups.append(HarmonicGroup([tracks[i] for i in members], [int(x) for x in nums]))
    return groups
