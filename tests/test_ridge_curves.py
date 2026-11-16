import numpy as np

from doppler_locate.detect import FitConfig, Track
from doppler_locate.detect.doppler_model import received_frequency
from doppler_locate.search import curves_from_ridges

C = 343.0
T0, V, D, F0 = 45.0, 80.0, 400.0, 180.0


def ridge(t_lo, t_hi, k=1, noise=0.15, seed=0, tid=0):
    t = np.arange(t_lo, t_hi, 0.05)
    f = k * received_frequency(t, T0, V, D, F0, C) + np.random.default_rng(seed).normal(0, noise, len(t))
    return Track(tid, t, f, np.full(len(t), 5.0))


def test_a_ridge_with_the_closest_approach_in_view_gets_a_trusted_time_hint():
    (cv,) = curves_from_ridges([ridge(20, 75)], FitConfig(c=C))
    assert cv.time_sigma_s == 0.0 and np.all(cv.k == 1.0)
    assert abs(cv.t_emit_cpa - T0) < 0.5 and abs(cv.speed - V) / V < 0.05
    assert "poorly_constrained_speed" not in cv.flags


def test_a_recede_tail_never_gets_a_trusted_time_hint():
    out = curves_from_ridges([ridge(52, 90)], FitConfig(c=C))
    # either dropped (closest approach extrapolated far outside the ridge) or kept with a large timing sigma
    assert all(c.time_sigma_s >= 20.0 for c in out)


def test_junk_and_short_ridges_are_skipped_and_weak_ones_are_capped():
    static = Track(1, np.arange(0, 60, 0.05), np.full(1200, 300.0), np.ones(1200))  # no Doppler shift
    short = ridge(40, 42, tid=2)
    tails = [ridge(52, 90, seed=i, tid=10 + i) for i in range(8)]
    out = curves_from_ridges([static, short, ridge(20, 75, tid=3)] + tails, FitConfig(c=C), max_curves=6, max_weak=2)
    labels = [c.label for c in out]
    assert "ridge1" not in labels and "ridge2" not in labels  # static tone and a 2 s fragment
    assert labels[0] == "ridge3"  # the well-constrained ridge ranks first
    assert sum(c.time_sigma_s >= 100.0 for c in out) <= 2  # at most max_weak unreliable ones
