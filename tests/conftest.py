import os

import numpy as np
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DOPPLER_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs internet; set DOPPLER_NETWORK_TESTS=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="module")
def world():
    """Three true flyovers around the listener, eight distractor flights, and their curves."""
    from .search_world import DELTA_TRUE, T0, curve_for, make_flight

    truth = [
        make_flight("aaa111", 90, 2500, 700, 80, T0 + DELTA_TRUE + 40),
        make_flight("bbb222", 0, -3500, 1200, 95, T0 + DELTA_TRUE + 75),
        make_flight("ccc333", 215, 1800, 500, 65, T0 + DELTA_TRUE + 110),
    ]
    rng = np.random.default_rng(7)
    distractors = [
        make_flight(
            f"ddd{i:03d}",
            float(rng.uniform(0, 360)),
            float(rng.choice([-1, 1]) * rng.uniform(1500, 7000)),
            float(rng.uniform(400, 1500)),
            float(rng.uniform(60, 120)),
            T0 + float(rng.uniform(-200, 300)),
        )
        for i in range(8)
    ]
    curves = [
        curve_for(truth[0], 143.0, seed=1, label="A"),
        curve_for(truth[1], 227.0, seed=2, label="B"),
        curve_for(truth[2], 311.0, seed=3, label="C"),
    ]
    return truth, distractors, curves
