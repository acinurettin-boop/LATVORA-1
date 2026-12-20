"""ConformalPID takes the 1/h weight of overlapping outcomes like the other online level trackers."""
from __future__ import annotations

import numpy as np
import pytest

from rmf.online_calibration import ConformalPIDCalibrator, replay_online_coverage
from rmf.online_sidecar import OnlineCalibrationSidecar


def _pits(n=400, seed=0):
    return np.random.default_rng(seed).beta(0.7, 0.7, n)      # over-dispersed: the level must move


def test_weight_one_is_update_bit_for_bit_and_weight_scales_the_step():
    u = _pits()
    a, b, c = (ConformalPIDCalibrator(target=0.8, kd=0.1) for _ in range(3))
    for x in u:
        a.update(x)
        b.update_weighted(x, 1.0)
        c.update_weighted(x, 0.2)
    assert a.q == b.q and a._int == b._int and a._s_mean == b._s_mean
    # one miss from the initial state: the P and I increments are w times the unweighted ones
    one, part = ConformalPIDCalibrator(target=0.8), ConformalPIDCalibrator(target=0.8)
    one.update(0.999)
    part.update_weighted(0.999, 0.2)
    assert part._base - 0.8 == pytest.approx(0.2 * (one._base - 0.8))
    assert part._int == pytest.approx(0.2 * one._int)
    assert c.n == a.n == len(u)
    with pytest.raises(ValueError):
        a.update_weighted(0.5, 0.0)


def test_sidecar_and_replay_weight_the_pid_tracker():
    u = _pits(200, 1)
    levels = {}
    for h in (1, 5):
        sc = OnlineCalibrationSidecar(target=0.8, method="conformal_pid")
        for i, x in enumerate(u):
            sc.record(0, h, float(x), i + 1)
        sc.advance(len(u) + 1)
        levels[h] = sc.cells[sc.key(0, h)].alt.level()
    assert levels[1] != levels[5]
    a = np.arange(len(u), dtype=np.int64) * 10
    r1 = replay_online_coverage(u, a, a + 5, np.ones(len(u)), method="conformal_pid")
    r5 = replay_online_coverage(u, a, a + 5, np.full(len(u), 5), method="conformal_pid")
    assert r1["mean_level"] != r5["mean_level"]
