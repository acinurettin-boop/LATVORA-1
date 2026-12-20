"""Independent direction fit, purges, neutral configuration and serving."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import api, ternary as T, trainer
from rmf.artifact import load_artifact
from rmf.config import config_hash, load_config
from test_api import ASOF, QS, WORLD_SHAPE, world  # noqa: F401
from test_latvora_v2 import WEIGHTS, _train_cfg


def data(n=1600):
    rng = np.random.default_rng(22)
    x = rng.normal(size=(n, 16, 9))
    x[:, :, 5] = 1
    batch = dict(tgt_x=x, tgt_mask=np.ones(x.shape[:2], bool), tgt_scale_state=rng.normal(size=n),
                 xs_stat=rng.normal(size=(n, 3)), xs_n=np.full(n, 12))
    dc = SimpleNamespace(xs_stat_names=("ret", "breadth", "f9"), xs_min_peers=10)
    return batch, dc


def fitted(seed=11):
    batch, dc = data()
    x = T.features(batch, dc, peers=True)
    f, own, ctx = x
    y = np.where(f[:, 5] > .4, 0., np.sign(own[:, 0] + ctx[:, 0] * 3.))
    t = np.arange(y.size)
    cell, report = T.fit_cell(x, y, t, t + 3, bar_ns=1, seed=seed)
    return batch, dc, x, y, cell, report


def test_sign_features_invert_only_direction_not_flat():
    batch, dc = data(14)
    f, o, p = T.features(batch, dc, peers=True)
    batch["tgt_x"][:, :, 0] *= -1
    batch["xs_stat"][:, :2] *= -1
    g, v, q = T.features(batch, dc, peers=True)
    for old, new in [(f, g), (o, -v), (p, -q)]:
        np.testing.assert_array_equal(old, new)
    s = np.array([[1., -1., 1., -1., 1.]])
    assert T._transition(s, np.ones_like(s, bool))[0] == pytest.approx(-1 / 3)


def test_missing_and_stressed_inputs():
    batch, dc = data(4)
    batch["tgt_mask"][:, 1] = False
    batch["xs_n"][:2] = 2
    batch["xs_stat"][2, 0] = np.inf
    before = T.features(batch, dc, peers=True)
    batch["tgt_x"][:, 1] = np.nan
    after = T.features(batch, dc, peers=True)
    for a, b in zip(before, after):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)
    assert not after[-1][:3].any()
    assert after[-1][3].any()
    batch["xs_stat"][3, -1] = 40
    assert np.linalg.norm(T.features(batch, dc, peers=True)[-1][3]) < np.linalg.norm(before[-1][3])


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("seconds", [60, 300])
def test_purged_peer_cannot_reweight_direction_audits(monkeypatch, seed, seconds):
    bar = seconds * 10**9
    t = np.repeat(np.arange(240), 4) * bar
    batch, dc = data(len(t))
    f, own, peer = T.features(batch, dc, peers=True)
    y = np.where(f[:, 5] > .4, 0., np.sign(own[:, 0] + 3 * peer[:, 0]))
    # The extra peer at bar 178 matures exactly at the next split.
    # It is eligible for the final fit, but for none of the three inner audits.
    extra = 178 * 4
    captured = []
    audit = T._audit

    def record(*args):
        audit(*args)
        captured.append(args[0][-1])

    monkeypatch.setattr(T, "_audit", record)
    def run(index, exits):
        captured.clear()
        x = tuple(a[index] for a in (f, own, peer))
        _, stats = T.fit_cell(x, y[index], t[index], exits, bar_ns=bar, seed=seed)
        assert stats["n"] == len(index) and len(captured) == 9
        return np.array(captured)

    baseline = run(np.arange(len(t)), t + bar)
    index = np.insert(np.arange(len(t)), extra, extra)
    delayed = run(index, np.insert(t + bar, extra, 180 * bar))
    np.testing.assert_allclose(delayed, baseline, rtol=0, atol=1.e-14)


def test_block_folds_embargo_prior_and_next_control():
    t = np.arange(800)
    exits = t + 21
    tests = list(T._folds(t, exits, t // 5))
    assert len(tests) == 3
    for j, (fit, check) in enumerate(tests):
        assert exits[fit].max() < t[check].min()
        if j:
            assert exits[tests[j - 1][1]].max() < t[check].min()
        assert not set(t[fit] // 5) & set(t[check] // 5)


def test_well_identified_sign_and_flat_skill():
    batch, dc, x, y, cell, report = fitted()
    p = T.predict_cell(x, cell)
    np.testing.assert_allclose(p.sum(1), 1., atol=1.e-15, rtol=0.)
    assert report["folds"] == 3 and report["alpha"] > .4 and report["flat_alpha"] > .5
    assert np.mean(p.argmax(1) == 1 + np.sign(y)) > .75
    t = np.arange(len(y))
    cell2, _ = T.fit_cell(x, y * 1000, t, t + 3, bar_ns=1, seed=11)
    assert cell2 == cell
    assert cell != fitted(seed=23)[4]
    # Direction response cannot backpropagate to the flat logit or vice versa.
    other, _ = T.fit_cell(x, -y, t, t + 3, bar_ns=1, seed=11)
    np.testing.assert_allclose(T.predict_cell(x, other)[:, ::-1], p, atol=1e-12)
    assert other["coeff"][0] == cell["coeff"][0]


def test_sparse_cell_and_all_ties():
    _, _, x, y, _, _ = fitted()
    t = np.arange(len(y))
    assert T.fit_cell(x, y, t, t + 1, bar_ns=200, seed=11)[0] is None
    flat, _ = T.fit_cell(x, y * 0, t, t + 1, bar_ns=1, seed=11)
    p = T.predict_cell(x, flat)
    assert np.min(p[:, 1]) > .99
    np.testing.assert_array_equal(p[:, 0], p[:, 2])
    assert T._shrink([(0.003, 0.002, .01)] * 3) < T._shrink([(0.003, 0.002, 0.)] * 3)
    assert T._shrink([(-.1, .002, 0.)] * 3) == 0.


def test_equal_time_weights_ensemble_and_fallback():
    t = np.repeat(np.arange(3), [1, 7, 20])
    w = T._weights(t, 1, 11, True)
    assert np.allclose(np.bincount(t, w), len(t) / 3)
    batch, dc, x, y, a, report = fitted()
    assert report['trust'] > 0
    b = fitted(seed=47)[4]
    specs = [dict(version=1, peers=True, cells={"0,1": cell}) for cell in (a, b)]
    pred = T.ensemble(specs, batch, dc, [0, 1], [1, 1])
    assert list(pred) == [0]
    np.testing.assert_array_equal(pred[0], .5 * (T.predict_cell(x, a) + T.predict_cell(x, b)))
    assert not T.ensemble([specs[0], None], batch, dc, [0], [1])
    one = T.ensemble(specs, {k: v[:1] for k, v in batch.items()}, dc, [0], [1])
    np.testing.assert_array_equal(one[0], pred[0][:1])
    batch["xs_n"][:] = 0
    missing = T.ensemble(specs, batch, dc, [0], [1])[0]
    assert not np.array_equal(pred[0], missing)
    self_x = (x[0], x[1], np.zeros_like(x[2]))
    times = np.arange(len(y))
    independent = []
    for seed in (11, 47):
        head, _ = T.fit_cell(self_x, y, times, times + 3, bar_ns=1, seed=seed)
        independent.append(T.predict_cell(self_x, head))
    np.testing.assert_array_equal(missing, np.mean(independent, axis=0))


@pytest.mark.parametrize("bad", [True, np.nan, float("inf"), "0.1", 1.01, -1., [0.]])
def test_bad_artifact_rejected(bad):
    cell = dict(coeff=[[0.] * n for n in (7, 9, 3)], prior=.01, alpha=bad, flat_alpha=.8, trust=.5)
    with pytest.raises(ValueError):
        T.validate_spec(dict(version=1, peers=True, cells={"0,1": cell}))


@pytest.mark.parametrize("dic_sign", [False, True])
def test_training_isolation_and_old_member(world, tmp_path, dic_sign):
    _, store, truth, arts = world
    cfg = _train_cfg(epochs=1, shape=WORLD_SHAPE)
    cfg["train"]["ternary_direction"] = "immediate"
    cfg["train"]["dic_sign"] = dic_sign
    rep = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    assert rep["ternary_direction"]["0,1"]["n"] > 0
    assert ("dic_sign" in rep["ternary_direction"]["0,1"]) == dic_sign
    path = tmp_path / "model.rmf"
    old, new = map(load_artifact, [arts["rel11"], path])
    for name, arr in old.tensors.items():
        np.testing.assert_array_equal(arr, new.tensors[name])
    assert old.calibration == new.calibration
    assert new.model_id != old.model_id
    assert new.configs["ternary"]["law_order"] == old.model_id
    def issue(models):
        return api.predict(models, store, [truth["sids"][0]], None, asof=ASOF, queries=QS, device="cpu")
    a, b = issue(arts["rel11"]), issue(path)
    assert [p.numbers for p in a] == [p.numbers for p in b]
    assert all(p.learned_direction_probabilities is None for p in a + b[1:])
    assert issue([path, arts["rel23"]])[0].learned_direction_probabilities is None
    assert "learned_direction_probabilities" not in b[0].to_dict()
    p = b[0].to_dict(include_learned_direction=True)["learned_direction_probabilities"]
    assert set(p) == {"p_up", "p_strict_down", "p_flat"}
    assert sum(p.values()) == pytest.approx(1.)
    from rmf import latvora
    args = dict(asof=ASOF, device="cpu")
    targets = [truth["sids"][0]]
    plain = latvora.predict(path, store, targets, queries=QS, include_learned_direction=True, **args)
    assert plain["rows"][0]["learned_direction_probabilities"] == p
    single = api.predict_pool([(path, store)], targets, horizon_seconds=[86400.], **args)[0]
    assert single.learned_direction_probabilities == p
    assert "learned_direction_probabilities" not in single.to_dict()
    assert single.to_dict(include_learned_direction=True)["learned_direction_probabilities"] == p
    single.fields["event_alignment"] = "UNVERIFIED"
    assert single.learned_direction_probabilities is None
    spec = deepcopy(new.configs["ternary"])
    spec["peers"] = False
    spec["cells"]["0,1"]["coeff"][2][0] = 1.
    with pytest.raises(ValueError):
        T.validate_spec(spec)


def test_config_is_hash_neutral_and_policy_pin():
    assert config_hash(load_config()) == config_hash(load_config(overrides=["train.ternary_direction=off"]))
    assert config_hash(load_config()) != config_hash(load_config(overrides=["train.ternary_direction=grid"]))
    assert not T._uses_peers(SimpleNamespace(rel_policy={}))
    assert not T._uses_peers(SimpleNamespace(allow_peers=False))


def test_fresh_rel_fit_with_eligible_peer_columns(world, tmp_path):
    _, store, truth, _ = world
    cfg = _train_cfg(mode="relational", epochs=1, train__ternary_direction="grid", train__rel_stage="joint",
                     net__rel_stats=["ret", "breadth", "f9"], net__rel_min_peers=1)
    trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    path = tmp_path / "model.rmf"
    spec = load_artifact(path).configs["ternary"]
    assert spec["peers"] and set(spec["cells"]) == {"0,1", "1,1", "0,3"}
    rows = api.predict(path, store, [truth["sids"][0]], None, asof=ASOF, queries=QS, device="cpu")
    for row in rows:
        assert row.status == "OK"
        assert sum(row.learned_direction_probabilities.values()) == pytest.approx(1.)


def test_nonmaturing_targets_cannot_become_flat(monkeypatch):
    batch, dc = data(4)
    batch.update(asof=np.array([10, 20, 30, 40]), target_sid=["a"]*4, y=np.zeros((4, 1)),
                 y_valid=np.array([[True], [False], [True], [True]]))
    r = SimpleNamespace(train_items0=[("a", i, t) for i,t in enumerate(batch["asof"])], explicit_items=True,
                        allow_peers=False, dcfg=dc, eval_seed=11, prep=None, panel=None, lcfg=None,
                        train_start=1, train_end=50, placebo=False)
    monkeypatch.setattr(trainer, "build_batch", lambda *args, **kwargs: batch)
    monkeypatch.setattr("rmf.calibration.stack_label_available", lambda *args: np.array([11, 21, 30, 50]))
    rows = T.training_rows(r, [(0,1)])
    assert rows[4].ravel().tolist() == [True, False, False, False]


def test_true_label_fit_is_unavailable_to_null_and_placebo(world, tmp_path):
    _, store, _, _ = world
    for i, extra in enumerate(({"train__null_direction_flip": True}, {"mode": "placebo"})):
        cfg = _train_cfg(epochs=1, shape=WORLD_SHAPE, train__ternary_direction="immediate", **extra)
        report = trainer.train(cfg, tmp_path / str(i), device="cpu", weights=WEIGHTS, store=store)
        assert report["ternary_direction"]["status"] == "disabled_for_control"
        configs = load_artifact(tmp_path / str(i) / "model.rmf").configs
        assert "ternary" not in configs
        T.validate_order(configs["ternary_order"])


def test_pool_uses_distribution_order_even_if_public_ids_swap():
    from rmf.evaluate import ensemble_model_id
    def member(identity, order=None):
        conf = {} if not order else {"ternary_order": order}
        return SimpleNamespace(art=SimpleNamespace(model_id=identity, configs=conf))
    old = [member("a" * 64), member("b" * 64)]
    new = [member("f" * 64, "a" * 64), member("e" * 64, "b" * 64)]
    assert api._pool_law_order(new) == ensemble_model_id(old) != ensemble_model_id(new)
    pred = SimpleNamespace(forecast=SimpleNamespace(forecast_key="", selection_hash="", data_version=""))
    a, b = [api.PoolGroupRow(i, m.art.model_id, 60, 1, "s", 0, 1, "OK", prediction=pred)
            for i, m in enumerate(new)]
    a._law_order, b._law_order = (api._pool_law_order([m]) for m in new)
    assert sorted([b, a], key=api._pool_member_order) == [a, b]


def test_close_position_missing_ties_and_mirror():
    from rmf.features import close_position
    high = [3., 3., 3., 2., np.nan, 3.]
    low = [1., 1., 1., 2., 0., 1.]
    p = close_position(high, low, [1., 2., 3., 2., 1., 3.], [1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(p, [-1., 0., 1., 0., 0., 0.])
    batch, dc = data(6)
    batch["tgt_x"][:, -1, 6] = 1
    batch["close_position"] = p
    x = T.features(batch, dc, peers=True, close_position=True)
    batch["close_position"] = -p
    reflected = T.features(batch, dc, peers=True, close_position=True)
    np.testing.assert_array_equal(x[1][:, 9:13], -reflected[1][:, 9:13])
    np.testing.assert_array_equal(x[1][:, 13], reflected[1][:, 13])
    batch["tgt_mask"][0, -1] = False
    batch["tgt_x"][2, -1, 6] = 0.
    assert not T.features(batch, dc, peers=True, close_position=True)[1][:, 9:13].any()


def test_reversal_support_uses_only_observed_transitions_and_suppresses_unstable_tilts():
    z = np.array([[1, -1] * 32, [1, 1] * 32, [0, 0] * 32, [1, 0, -1, 0] * 16], dtype=float)
    valid = np.ones_like(z, dtype=bool)
    g = T.reversal_support(z, valid)
    assert g[0] == pytest.approx(1 - 1.645 / np.sqrt(63))
    assert g[1] == g[2] == 0.
    assert g[3] == pytest.approx(1 - 1.645 / np.sqrt(31))
    valid[3, 1::2] = False
    valid[0, -1] = False
    assert not T.reversal_support(z, valid).any()
    batch, dc = data(4)
    x = T.features(batch, dc, peers=True)
    cell = dict(coeff=[[0.] * k for k in (7, 9, 3)], prior=.1, alpha=1., trust=1., flat_alpha=0.)
    expanded = x[0], np.column_stack((x[1], np.ones((4, 4)), g)), x[2]
    raw = T.predict_cell(x, cell)
    adjusted = T.predict_cell(expanded, dict(cell, close_coeff=[-1., 0., 0., 0.]))
    np.testing.assert_array_equal(raw[g == 0], adjusted[g == 0])
    np.testing.assert_array_equal(raw[:, 1], adjusted[:, 1])
    assert (adjusted[g > 0, 0] > raw[g > 0, 0]).all()


def test_regime_uses_observed_gaps_and_exact_tie_fraction():
    batch, dc = data(4)
    batch["close_position"] = np.array([1., -1., 0., 0.])
    x = batch["tgt_x"]
    x[:, :, 6] = 1.
    x[:, ::2, 0] = 0.
    x[:, :, 3] = -.25
    x[:, 2, 3] = np.nan
    x[:, 4, 3] = 30.
    x[:, 4, 6] = 0.
    f, own, ctx = T.features(batch, dc, peers=True, price_regime=True)
    basis = T._regime_basis((f, own, ctx))
    assert basis.shape == (4, 11)
    np.testing.assert_allclose(own[:, 14], np.tanh(.25))
    np.testing.assert_allclose(basis[:, 0], batch["close_position"] * .25)
    np.testing.assert_allclose(basis[:, 1], batch["close_position"] * np.tanh(.25)**2)
    np.testing.assert_allclose(basis[:, 2:5], ctx)
    np.testing.assert_allclose(basis[:, 5:8], ctx * np.tanh(.25))
    np.testing.assert_allclose(basis[:, 8:], ctx * .5)
    x[:, :, 0] *= -1
    x[:, :, 3] *= -1
    batch["xs_stat"][:, :2] *= -1
    batch["close_position"] *= -1
    rev = T.features(batch, dc, peers=True, price_regime=True)
    np.testing.assert_allclose(T._regime_basis(rev), -basis)


def test_regime_residual_neutral_when_unsupported_and_rejects_corruption():
    batch, dc, _, y, cell, _ = fitted()
    batch["close_position"] = np.tanh(batch["tgt_x"][:, -1, 0])
    x = T.features(batch, dc, peers=True, price_regime=True)
    cell["close_coeff"] = [-.1, 0., 0., .1]
    before = T.predict_cell(x, cell)
    w = np.ones(len(y))
    for target, folds in ((y, 1), (np.zeros_like(y), 3)):
        b = T._fit_regime(x, target, w, cell, folds)
        assert not b.any()
        np.testing.assert_array_equal(before, T.predict_cell(x, dict(cell, regime_coeff=b.tolist())))
    new = dict(cell, regime_coeff=T._fit_regime(x, y, w, cell, 3).tolist())
    after = T.predict_cell(x, new)
    from scipy.special import expit
    local = expit(x[0][:, 1])
    expected = local + cell["flat_alpha"] * (expit(x[0] @ cell["coeff"][0]) - local)
    np.testing.assert_allclose(after[:, 1], expected)
    short = x[0], x[1].copy(), x[2]
    short[1][:, 15] = 15
    np.testing.assert_array_equal(T.predict_cell(short, new)[:, 1], before[:, 1])
    no_evidence = T.predict_cell(x, dict(new, flat_alpha=0.))
    assert (no_evidence[:, 1] == cell["prior"]).all()
    np.testing.assert_allclose(after[:, 2] / (1 - after[:, 1]),
                               T.predict_cell(short, new)[:, 2] / (1 - before[:, 1]))
    np.testing.assert_allclose(after.sum(1), 1.)
    assert np.isfinite(after).all() and not np.array_equal(before[:, 0], after[:, 0])
    spec = dict(version=3, peers=True, cells={"0,1": new})
    prev = dict(version=2, peers=True, cells={"0,1": cell})
    np.testing.assert_allclose(T.ensemble([prev, spec], batch, dc, [0], [1])[0], (before + after) / 2)
    for invalid in (dict(spec, version=2), dict(spec, peers=False), dict(spec, cells={"0,2": new})):
        with pytest.raises(ValueError):
            T.validate_spec(invalid)
    for bad in ([0.] * 10, [0.] * 10 + [np.nan], [0.] * 10 + [True]):
        with pytest.raises(ValueError):
            T.validate_spec(dict(spec, cells={"0,1": dict(new, regime_coeff=bad)}))


@pytest.mark.parametrize(("mode", "version"), [("close_position", 2), ("price_regime", 3)])
def test_close_position_artifact_and_streaming_equivalence(world, tmp_path, mode, version):
    from rmf import bartable
    from rmf.features import FeatureConfig, prepare
    from rmf.state import FeatureState
    _, store, truth, _ = world
    extra = dict(mode="relational", epochs=1, train__rel_stage="joint", net__rel_stats=["ret", "breadth", "f9"],
                 net__rel_min_peers=1)
    def run(mode):
        cfg = _train_cfg(**extra, train__ternary_direction=mode)
        trainer.train(cfg, tmp_path / mode, device="cpu", weights=WEIGHTS, store=store)
        path = tmp_path / mode / "model.rmf"
        return cfg, path, load_artifact(path)
    _, old_path, old = run("immediate")
    cfg, path, art = run(mode)
    spec = art.configs["ternary"]
    assert spec["version"] == version
    assert spec["law_order"] == old.configs["ternary"]["law_order"]
    assert art.calibration == old.calibration
    assert all(np.array_equal(old.tensors[k], v) for k, v in art.tensors.items())
    cell = spec["cells"]["0,1"]
    assert len(cell["close_coeff"]) == 4
    assert ("regime_coeff" in cell) == (version == 3)
    assert {k:v for k,v in cell.items() if k not in ("close_coeff", "regime_coeff")} == old.configs["ternary"]["cells"]["0,1"]
    fcfg = FeatureConfig.from_config(cfg)
    full = prepare(store, fcfg)
    mapped = bartable.prepare_streaming(store, fcfg, out_dir=tmp_path / "table", block_rows=64)
    state = FeatureState.from_store(store, fcfg, tail_bars=512)
    warm = FeatureState.load(state.save(tmp_path / "saved.npz"))
    snapshot = warm.snapshot()
    for sid, stream in full.streams.items():
        for prep in (mapped, snapshot):
            np.testing.assert_array_equal(prep.streams[sid].close_position, stream.close_position)
    args = dict(targets=truth["sids"][:1], context=None, asof=ASOF, queries=QS, device="cpu")
    preds = api.predict(path, store, **args)
    baseline = api.predict(old_path, store, **args)
    live = api.predict(path, None, state=warm, **args)
    assert preds[0].numbers == baseline[0].numbers
    assert preds[0].learned_direction_probabilities == live[0].learned_direction_probabilities
    if version == 2:
        assert preds[0].learned_direction_probabilities["p_flat"] == baseline[0].learned_direction_probabilities["p_flat"]
    else:
        from rmf.evaluate import EvaluationError, _validate_ternary, load_member
        member = load_member(path, "cpu")
        member.art.configs["train"]["ternary_direction"] = "close_position"
        with pytest.raises(EvaluationError):
            _validate_ternary(member.art, member.net.cfg)
    assert preds[1].learned_direction_probabilities is None
    bad = deepcopy(spec)
    bad["cells"]["0,1"]["close_coeff"].pop()
    with pytest.raises(ValueError):
        T.validate_spec(bad)


@pytest.mark.parametrize("basis", ["self_lags", "self_gap"])
def test_compact_direction_formula_reflection_and_missing(basis):
    batch, dc = data()
    batch["tgt_x"][0, :, 3] = np.nan
    batch["tgt_mask"][1] = False
    batch["tgt_x"][::3, -1, 0] = 0.
    gap = basis == "self_gap"
    x = T.features(batch, dc, peers=False, self_gap=gap)
    f, o, _ = x
    y = np.sign(o[:, 0])
    t = np.arange(len(y))
    cell, _ = T.fit_cell(x, y, t, t + 1, bar_ns=1, seed=11, self_basis=basis)
    spec = {"version": 4, "peers": False, "cells": {"0,1": cell}}
    T.validate_spec(spec)
    p = T.ensemble([spec], batch, dc, [0, 1], [1, 1])
    assert set(p) == {0}
    assert np.isfinite(p[0]).all()
    np.testing.assert_allclose(p[0].sum(1), 1.)
    assert p[0][1, 0] == p[0][1, 2]
    assert p[0][y > 0, 2].mean() > p[0][y > 0, 0].mean()
    if gap:
        assert o[0, -2] == 0
    flat = T.expit(f[:, 1])
    np.testing.assert_allclose(p[0][:, 1], flat + cell["flat_alpha"] * (T.expit(f @ cell["flat"]) - flat))
    batch["tgt_x"][:, :, [0, 3]] *= -1
    mirror = T.ensemble([spec], batch, dc, [0], [1])[0]
    np.testing.assert_allclose(p[0], mirror[:, ::-1], atol=1.e-15)
    for bad in [dict(spec, peers=True), dict(spec, cells={"0,2": cell}), dict(spec, version=3),
                dict(spec, cells={"0,1": dict(cell, move=[np.nan] * len(cell["move"]))}),
                dict(spec, cells={"0,1": dict(cell, move=cell["move"][:-1])})]:
        with pytest.raises(ValueError):
            T.validate_spec(bad)


@pytest.mark.parametrize("basis", ["self_lags", "self_gap"])
def test_compact_self_only_reloads_preserving_law_and_serving(world, tmp_path, basis):
    from rmf.evaluate import EvaluationError, _validate_ternary, load_member
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState
    _, store, truth, _ = world
    wrong = _train_cfg(mode="relational", train__ternary_direction=basis)
    with pytest.raises(trainer.TrainingError, match="requires SELF"):
        trainer._open_config(wrong, "cpu")
    cfg = _train_cfg(mode="self", epochs=1)
    def run(mode):
        cfg["train"]["ternary_direction"] = mode
        trainer.train(cfg, tmp_path / mode, device="cpu", weights=WEIGHTS, store=store)
        path = tmp_path / mode / "model.rmf"
        return path, load_artifact(path)
    ref_path, ref = run("off")
    from rmf import relational
    with pytest.raises(relational.RelationalError, match="requires SELF"):
        relational._check_request(ref, wrong, relational.rel_net_config(ref, wrong))
    path, art = run(basis)
    assert art.configs["ternary"]["law_order"] == ref.model_id
    assert art.calibration == ref.calibration
    assert all(np.array_equal(ref.tensors[k], v) for k, v in art.tensors.items())
    args = dict(targets=truth["sids"][:1], context=None, asof=ASOF, queries=QS, device="cpu")
    pred = api.predict(path, store, **args)
    assert [p.numbers for p in pred] == [p.numbers for p in api.predict(ref_path, store, **args)]
    state = FeatureState.from_store(store, FeatureConfig.from_config(cfg), tail_bars=512)
    live = api.predict(path, None, state=state, **args)
    from dataclasses import replace
    p = pred[0].learned_direction_probabilities
    assert p is not None
    assert pred[0].learned_up_given_move == pytest.approx(p["p_up"] / (p["p_up"] + p["p_strict_down"]))
    assert replace(pred[0], _learned_direction=(0., 1., 0.)).learned_up_given_move is None
    assert replace(pred[0], _learned_direction=(.1, .6, .3)).learned_up_given_move == pytest.approx(.75)
    assert pred[1].learned_up_given_move is None
    assert pred[0].learned_direction_probabilities == live[0].learned_direction_probabilities
    assert all(p.learned_direction_probabilities is None for p in pred[1:])
    member = load_member(path, "cpu")
    member.art.configs["train"]["ternary_direction"] = "self_gap" if basis == "self_lags" else "self_lags"
    with pytest.raises(EvaluationError):
        _validate_ternary(member.art, member.net.cfg)


@pytest.mark.parametrize("variant", ["SELF", "REL"])
@pytest.mark.parametrize("bar", [60, 120, 300, 900, 1800, 3600, 14400, 86400, 604800])
def test_full_hybrid_next_close_default_and_opt_out(variant, bar):
    from rmf import latvora, profiles
    from test_trainer_options import SPLIT

    opts = latvora.profile(variant, bar)["overrides"]
    specialized = {"SELF": {60: "self_gap", 300: "self_lags"}, "REL": {60: "price_regime"}}
    expected = specialized[variant].get(bar, "immediate")
    assert opts["train.ternary_direction"] == expected
    assert opts["train.dic_sign"] is True
    assert opts["data.eval_dh"].count([0, 1]) == 1
    if bar in (120, 1800):
        assert all(cell in opts["data.eval_dh"] for cell in profiles.grid_keys(bar)["data.eval_dh"])
    args = dict(panels=[dict(name="P", path="x", bar_seconds=bar, target_streams=["A"],
                             context_streams=["B"])], split=SPLIT)
    cfg = profiles.profile_config(variant, bar, **args, extra=opts)
    assert cfg["train"]["ternary_direction"] == expected
    assert cfg["train"]["dic_sign"] is True
    legacy = profiles.profile_config(variant, bar, **args, extra={**opts, "train.dic_sign": False})
    assert not legacy["train"]["dic_sign"] and legacy["train"]["ternary_direction"] == expected
    off = profiles.profile_config(variant, bar, **args, extra={**opts, "train.ternary_direction": "off"})
    assert off["train"]["ternary_direction"] == "off"
    assert profiles.preset_overrides("core", variant, bar).get("train.ternary_direction", "off") == "off"


def test_replay_maturity_cutoff(monkeypatch):
    batch, dc = data(4)
    batch.update(asof=np.array([10, 20, 30, 40]), target_sid=["a"]*4, y=np.zeros((4, 1)),
                 y_valid=np.ones((4, 1), bool))
    r = SimpleNamespace(train_items0=[("a", i, t) for i, t in enumerate(batch["asof"])], explicit_items=True,
                        allow_peers=False, dcfg=dc, eval_seed=11, prep=None, panel=None, lcfg=None,
                        train_start=40, train_end=50, placebo=False,
                        lin={"scope": {"update": {"spans": {"replay": [10, 30]}}}})
    monkeypatch.setattr(trainer, "build_batch", lambda *args, **kwargs: batch)
    monkeypatch.setattr("rmf.calibration.stack_label_available", lambda *args: np.array([11, 30, 31, 41]))
    assert T.training_rows(r, [(0, 1)])[4].ravel().tolist() == [True, False, False, True]


def test_no_trust_from_one_peer_event_per_fold():
    _, _, x, y, _, _ = fitted()
    sparse = np.zeros_like(x[2])
    sparse[::400] = x[2][::400]
    t = np.arange(len(y))
    spec, stats = T.fit_cell((x[0], x[1], sparse), y, t, t+1, bar_ns=1, seed=23)
    assert spec["trust"] == 0 and stats["peer_folds"] == 0


def test_hash_and_scope_checks_on_reloaded_models(world, tmp_path):
    from rmf.evaluate import EvaluationError, _validate_ternary, load_member
    _, store, _, _ = world
    cfg = _train_cfg(epochs=1, shape=WORLD_SHAPE, train__ternary_direction="grid")
    trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    member = load_member(tmp_path / "model.rmf", "cpu")
    member.art.configs["train"]["ternary_direction"] = "immediate"
    with pytest.raises(EvaluationError):
        _validate_ternary(member.art, member.net.cfg)
    member.art.configs["train"]["ternary_direction"] = "grid"
    member.art.configs["ternary"]["law_order"] = "not a valid digest"
    with pytest.raises(EvaluationError):
        api.load_members([member], "cpu")


def test_horizon_base_keeps_supported_skew_and_drops_a_few_horizons_of_drift():
    t = np.repeat(np.arange(4000), 4)
    y = np.where(np.arange(t.size) % 20 < 9, 1., -1.)   # 45% up given a move
    strong = T.horizon_base(y, t, bar_ns=1, h=1)
    assert strong == pytest.approx(np.log(.45 / .55), abs=.01)
    assert 0 > T.horizon_base(y, t, bar_ns=1, h=12) > strong
    assert T.horizon_base(y[:400], t[:400], bar_ns=1, h=50) == 0.
    assert T.horizon_base(-y, t, bar_ns=1, h=1) == pytest.approx(-strong)
    assert T.horizon_base(np.where(np.arange(t.size) % 2, 1., -1.), t, bar_ns=1, h=1) == 0.


def _transported(h=4):
    batch, dc, x, y, cell, _ = fitted()
    t = np.arange(len(y))
    moved, stats = T.fit_horizon_cell(x[0], y, t, t + h, bar_ns=1, seed=11, h=h)
    spec = dict(version=1, peers=True, cells={"0,1": cell}, horizons={"cells": {f"0,{h}": moved}})
    return batch, dc, x, y, spec, stats


def test_horizon_cell_transports_the_next_close_log_odds():
    from scipy.special import logit
    batch, dc, x, y, spec, stats = _transported()
    T.validate_spec(spec)
    assert stats["transport"] == "0,1" and stats["n"] == len(y)
    src = T.predict_cell(x, spec["cells"]["0,1"])
    p = T.predict_horizon(x, spec, "0,4")
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-15, rtol=0)
    q1, q4 = src[:, 2] / (src[:, 0] + src[:, 2]), p[:, 2] / (p[:, 0] + p[:, 2])
    base = spec["horizons"]["cells"]["0,4"]["base"]
    np.testing.assert_allclose(logit(q4), base + logit(q1) / 2., atol=1e-9)
    # No direction slope is fitted: the tie head is the only fitted part of the cell.
    flat, alpha, prior = T._fit_flat(x[0], y, np.arange(len(y)), np.arange(len(y)) + 4, bar_ns=1, seed=11)
    assert spec["horizons"]["cells"]["0,4"]["flat"] == flat.tolist() and alpha > .5
    got = T.ensemble([spec, spec], batch, dc, [0, 0, 1], [1, 4, 4])
    assert sorted(got) == [0, 1]
    np.testing.assert_allclose(got[1], p, atol=1e-15)
    # Members without the cell keep the whole cell unsupported, never a partial pool.
    plain = dict(version=1, peers=True, cells=spec["cells"])
    assert sorted(T.ensemble([spec, plain], batch, dc, [0, 0], [1, 4])) == [0]


@pytest.mark.parametrize("change", [
    lambda s: s["horizons"].update(extra=1), lambda s: s["horizons"].update(cells={}),
    lambda s: s["horizons"]["cells"].update({"1,4": s["horizons"]["cells"]["0,4"]}),
    lambda s: s["horizons"]["cells"].update({"0,1": s["horizons"]["cells"]["0,4"]}),
    lambda s: s["horizons"]["cells"].update({"0,04": s["horizons"]["cells"]["0,4"]}),
    lambda s: s["horizons"]["cells"]["0,4"].update(base=11.), lambda s: s["horizons"]["cells"]["0,4"].update(base=True),
    lambda s: s["horizons"]["cells"]["0,4"].update(prior=1.5), lambda s: s["horizons"]["cells"]["0,4"].update(extra=0.),
    lambda s: s["horizons"]["cells"]["0,4"]["flat"].pop(), lambda s: s["cells"].update({"0,2": s["cells"].pop("0,1")}),
])
def test_bad_horizon_cells_rejected(change):
    spec = deepcopy(_transported()[4])
    change(spec)
    with pytest.raises(ValueError):
        T.validate_spec(spec)


def test_horizon_option_is_hash_neutral_and_reloads(world, tmp_path):
    from rmf.evaluate import EvaluationError, _validate_ternary, load_member
    assert config_hash(load_config()) == config_hash(load_config(overrides=["train.ternary_horizons=false"]))
    assert config_hash(load_config()) != config_hash(load_config(overrides=["train.ternary_horizons=true"]))
    _, store, truth, arts = world
    cfg = _train_cfg(epochs=1, shape=WORLD_SHAPE, train__ternary_direction="immediate", train__ternary_horizons=True)
    rep = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    assert rep["ternary_direction"]["0,3"]["transport"] == "0,1"
    path = tmp_path / "model.rmf"
    art = load_artifact(path)
    assert set(art.configs["ternary"]["cells"]) == {"0,1"} and set(art.configs["ternary"]["horizons"]["cells"]) == {"0,3"}
    assert art.configs["ternary"]["law_order"] == load_artifact(arts["rel11"]).model_id
    rows = api.predict(path, store, [truth["sids"][0]], None, asof=ASOF, queries=QS, device="cpu")
    assert [r.learned_direction_probabilities is not None for r in rows] == [True, False, True]
    assert sum(rows[2].learned_direction_probabilities.values()) == pytest.approx(1.)
    old = api.predict(arts["rel11"], store, [truth["sids"][0]], None, asof=ASOF, queries=QS, device="cpu")
    assert [p.numbers for p in old] == [p.numbers for p in rows]
    member = load_member(path, "cpu")
    member.art.configs["train"]["ternary_horizons"] = False
    with pytest.raises(EvaluationError):
        _validate_ternary(member.art, member.net.cfg)


@pytest.mark.parametrize("variant", ["SELF", "REL"])
@pytest.mark.parametrize("bar", [60, 300, 900, 3600, 14400, 86400])
def test_full_hybrid_transports_intraday_next_close(variant, bar):
    from rmf import latvora
    opts = latvora.profile(variant, bar)["overrides"]
    assert opts.get("train.ternary_horizons", False) == (bar < 86400)


@pytest.mark.parametrize("peers", [False, True])
def test_dic_export_preserves_odd_sign_and_flat_mass(peers):
    import torch
    from rmf.direction_intelligence import DICNet
    batch, dc = data(64)
    x = T.features(batch, dc, peers=peers)
    odd, even = T._dic_inputs(x, peers)
    net = DICNet(odd.shape[1], even.shape[1], hidden=8, asym=False, sign_bias=False)
    with torch.no_grad():
        net.out.weight.fill_(.13)
        net.cell_b.fill_(.1)
        expected = torch.sigmoid(net(torch.Tensor(odd), torch.Tensor(even), torch.zeros(64, dtype=torch.long))[0])
    head = T._export_dic(net)
    np.testing.assert_allclose(T._dic_probability(head, odd, even), expected.numpy(), atol=2.e-7)
    _, _, _, _, cell, _ = fitted()
    if not peers:
        cell["coeff"][2] = [0.] * 3
    spec = dict(version=1, peers=peers, cells={"0,1": cell}, dic_sign=head)
    actual = T.ensemble([spec], batch, dc, [0], [1])[0]
    base = T.predict_cell(x, cell)
    np.testing.assert_array_equal(actual[:, 1], base[:, 1])
    np.testing.assert_allclose(actual.sum(1), 1.)
    assert np.any(actual[:, 2] != base[:, 2])
    head["out"][0] = float("nan")
    with pytest.raises(ValueError, match="DIC"):
        T.validate_spec(spec)


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_dic_disjoint_gate_and_negative_control(seed):
    batch, dc = data(2000)
    x = T.features(batch, dc, peers=False)
    y = np.sign(x[1][:, 0])
    times = np.arange(len(y))
    exits = times + 2
    cell = dict(coeff=[[0.] * n for n in (7, 9, 3)], prior=.0, alpha=1., flat_alpha=0., trust=0.)

    def parent(mask):
        assert exits[mask].max() < 1200
        return cell

    def run(target):
        return T._fit_dic(x, target, times, exits, bar_ns=1, seed=seed, peers=False, fit_parent=parent)

    head, stats = run(y)
    assert head and stats["status"] == "accepted" and stats["rows"] == 400
    reversed_gate = y.copy()
    reversed_gate[1600:] *= -1
    rejected, failure = run(reversed_gate)
    assert rejected is None and failure["status"] == "rejected"
    assert failure["best_epoch"] == stats["best_epoch"]
    assert run(y * 0)[1]["status"] == "insufficient_support"


@pytest.mark.parametrize("split,first,last", [("train", 0, 60), ("select", 60, 80), ("audit", 80, 100)])
def test_dic_needs_issuance_bars_after_tie_filter(split, first, last):
    times = np.repeat(np.arange(100), 40)
    target = np.tile([-1., 1.], len(times) // 2)
    target[(times > first) & (times < last)] = 0.
    head, stats = T._fit_dic(None, target, times, times + 1, bar_ns=1, seed=11,
                             peers=False, fit_parent=lambda _: pytest.fail("unsupported fit"))
    assert head is None and stats["status"] == "insufficient_support"
    assert stats["split"] == split and stats["move_bars"][split] == 1


def test_accepted_dic_round_trip_in_full_prediction(world, tmp_path, monkeypatch):
    from rmf.evaluate import EvaluationError, _validate_ternary, load_member
    _, store, truth, _ = world
    batch, dc = data(2000)
    x = T.features(batch, dc, peers=False)
    # The two-lag baseline cannot read this older, independent signal.
    y = np.sign(x[1][:, 3:4])
    times = np.arange(len(y)) * 86_400_000_000_000
    rows = (*x, y, np.ones_like(y, dtype=bool), times, times[:, None] + 86_400_000_000_000)
    monkeypatch.setattr(T, "training_rows", lambda *args, **kwargs: rows)
    cfg = _train_cfg(mode="self", epochs=1, train__ternary_direction="self_lags", train__dic_sign=True)
    rep = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    assert rep["ternary_direction"]["0,1"]["dic_sign"]["status"] == "accepted"
    path = tmp_path / "model.rmf"
    member = load_member(path, "cpu")
    assert member.art.configs["ternary"]["dic_sign"]["version"] == 1
    preds = api.predict(path, store, truth["sids"][:1], None, asof=ASOF, queries=QS, device="cpu")
    assert sum(preds[0].learned_direction_probabilities.values()) == pytest.approx(1.)
    member.art.configs["train"]["dic_sign"] = False
    with pytest.raises(EvaluationError):
        _validate_ternary(member.art, member.net.cfg)
