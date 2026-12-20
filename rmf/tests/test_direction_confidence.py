"""Probability confidence must come from one increasing forecast law."""
import numpy as np
import pytest

from rmf.calibration import _direction_tilt, apply_calibration, CalibrationError
from rmf.config import load_config, config_hash
from rmf.profiles import preset_overrides
from test_latvora_v2 import PILOT_V2, WEIGHTS, _train_cfg, v2_store  # noqa: F401


def test_confidence_identity_and_profile_scope():
    default = load_config()
    assert config_hash(default) == config_hash(load_config(overrides=["calibration.peer_reversal=false"]))
    assert config_hash(default) != config_hash(load_config(overrides=["calibration.peer_reversal=true"]))
    assert config_hash(default) == config_hash(load_config(overrides=["calibration.direction_confidence=false"]))
    assert config_hash(default) != config_hash(load_config(overrides=["calibration.direction_confidence=true"]))
    for b in (60, 300, 900, 3600, 86400):
        for v in ("SELF", "REL"):
            values = preset_overrides("full-hybrid", v, b)
            assert bool(values.get("calibration.peer_reversal")) == (v=="REL" and b==900)
            assert bool(values.get("calibration.direction_confidence")) == ((v,b) in {("SELF", 900), ("REL", 900), ("REL", 300)})


def test_confidence_keeps_order_and_endpoints_for_distinct_calibrations():
    u = np.linspace(0., 1., 41)
    p = np.linspace(0., 1., 1001)
    maps = u[None, :] ** np.linspace(.6, 1.65, len(p))[:, None]
    tilted = _direction_tilt(u, maps, p, "confidence")
    assert (np.diff(tilted, axis=1) > 0).all()
    np.testing.assert_array_equal(tilted[:, [0, -1]], maps[:, [0, -1]])
    c = np.array([np.interp(x, u, g) for x, g in zip(p, maps)])
    actual = np.array([np.interp(x, u, g) for x, g in zip(p, tilted)])
    np.testing.assert_allclose(actual, c + .10 * np.tanh(80 * (c - .5)) * c * (1. - c), atol=1e-15)
    np.testing.assert_array_equal(np.argsort(actual), np.argsort(c))
    coarse = np.array([[0., 1.]])
    np.testing.assert_array_equal(_direction_tilt(coarse[0], coarse, np.array([.3]), "confidence"), coarse)
    with pytest.raises(CalibrationError):
        _direction_tilt(u, maps, p, "bad")


def test_confidence_survives_training_and_changes_only_the_immediate_query(tmp_path, v2_store):
    from copy import deepcopy
    from rmf import trainer
    from rmf.artifact import load_artifact
    store, _ = v2_store
    cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2, calibration__method="conformal_quantile",
                     calibration__conformal_min_rows=5, calibration__direction_confidence=True)
    trainer.train(cfg, tmp_path / "fit", device="cpu", weights=WEIGHTS, store=store)
    cal = load_artifact(tmp_path / "fit/model.rmf").calibration
    base = deepcopy(cal)
    assert base["conformal"].pop("direction_tilt") == "confidence"
    d, h = np.array([0,0,1,1]), np.array([1,3,1,3])
    x = np.ones((4,1))
    inp = dict(weights=x, loc=.015*x, scale=x, d=d, h=h)
    old, new = [apply_calibration(inp, obj["method"], obj) for obj in (base, cal)]
    zero = np.zeros(4)
    assert old.prob_above(zero)[0] != new.prob_above(zero)[0]
    for name in ("prob_above", "cdf", "nll", "crps"):
        before, after = [getattr(obj, name)(zero) for obj in (old, new)]
        assert np.isfinite(after).all()
        np.testing.assert_array_equal(before[1:], after[1:])


def test_narrow_knots_cannot_double_the_density_under_a_ten_percent_peer_tilt():
    from rmf.calibration import _peer_tilt
    base = np.array([[0., .7500000000000011, .7500000000000012, 1.], [0., .3, .6, 1.]])
    signal = np.array([.8, .8])
    proposed = base - .1 * signal[:, None] * base * (1. - base)
    assert np.diff(proposed[0])[1] == 2. * np.diff(base[0])[1]
    actual = _peer_tilt(base, signal)
    np.testing.assert_array_equal(actual[0], base[0])
    np.testing.assert_array_equal(actual[1], proposed[1])


def test_peer_reversal_uses_visible_peers_and_requires_target_support():
    from rmf.calibration import peer_reversal_signal
    batch = {"tgt_x":np.array([[[.5]], [[.5]], [[.5]], [[.5]]], dtype=np.float32),
             "tgt_mask":np.array([[True], [True], [False], [True]]),
             "xs_stat":np.array([[9., .25], [9., .75], [9., .25], [9., .75]],dtype=np.float32),
             "xs_n":np.array([10,10,11,9])}
    x = peer_reversal_signal(batch, ("z2","ret"), 10)
    np.testing.assert_array_equal(x, np.tanh([-.25, .25, 0., 0.]))
    with pytest.raises(CalibrationError):
        peer_reversal_signal(batch, ("z2",), 10)


def test_peer_reversal_follows_the_final_pit_and_retains_the_old_law_elsewhere(tmp_path, v2_store):
    from copy import deepcopy
    from rmf import trainer
    from rmf.artifact import load_artifact
    from rmf.xs import XS_STATS
    cfg = _train_cfg(mode="relational", epochs=1, net__rel_stats=list(XS_STATS)+["ret"],
                     calibration__method="conformal_quantile", calibration__conformal_min_rows=5,
                     calibration__issued_flat_pit=True, calibration__flat_local=True,
                     calibration__direction_confidence=True, calibration__peer_reversal=True)
    trainer.train(cfg, tmp_path/"run", device="cpu", weights=WEIGHTS, store=v2_store[0])
    cal = load_artifact(tmp_path/"run/model.rmf").calibration
    old = deepcopy(cal)
    assert old["conformal"].pop("peer_reversal") is True
    signal = np.array([.85,-.8,0.,.7,-.9])
    w = np.ones((5,1))
    args = dict(d=np.array([0,0,0,0,1]),h=np.array([1,1,1,3,1]),weights=w,loc=.02*w,
                scale=w,flat_rates=np.full(5,.1))
    before = apply_calibration(args, old["method"],old)
    for invalid in (None, [0.], np.full(5, np.nan), np.full(5, 1.01)):
        with pytest.raises(CalibrationError, match="peer reversal"):
            apply_calibration(dict(args,peer_reversal=invalid),cal["method"],cal)
    after = apply_calibration(dict(args,peer_reversal=signal),cal["method"],cal)
    g = before.recal_g
    np.testing.assert_array_equal(after.recal_g[:2], (g-.1*signal[:,None]*g*(1-g))[:2])
    np.testing.assert_array_equal(after.recal_g[2:], g[2:])
    ratio = np.diff(after.recal_g,axis=1) / np.diff(g,axis=1)
    assert ratio.min() >= .9 and ratio.max() <= 1.1
    p0, p = [d.prob_above(np.zeros(5)) for d in (before,after)]
    assert p[0]>p0[0] and p[1]<p0[1]
    np.testing.assert_allclose(p,1.-after.cdf(np.zeros(5)),atol=1e-14,rtol=0.)
    for fun in ("crps", "nll", "prob_above"):
        a,b = [getattr(d,fun)(np.zeros(5)) for d in (before,after)]
        np.testing.assert_array_equal(a[2:], b[2:])
