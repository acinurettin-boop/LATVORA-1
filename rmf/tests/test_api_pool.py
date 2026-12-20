"""Multi-resolution pool (rmf/api.py ``predict_pool``, rmf/scripts/predict.py
``pool``).  Two synthetic async panels with the same instrument ids at two bar sizes (1 day, 12 hours); CPU; tiny nets.

Venue A streams (ASY00, ASY02) close at 00:00 at both bar sizes; venue B streams (ASY01, ASY03) close at 12:00 (daily) and at
06:00 / 18:00 (12-hour), so at a midnight as-of venue B's two groups forecast returns that start at different closes.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import api, trainer
from rmf import dist as D
from rmf.api import ApiError, Query, predict, predict_pool
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_latvora_v2 import DAY, PILOT_V2, SPLIT, WEIGHTS, _train_cfg

HALF = DAY / 2
ASOF = "2015-11-20T00:00:00+00:00"
ISSUED = "2016-01-01T00:00:00+00:00"        # explicit (retrospective) issue time: identical in pool and predict rows
HALF_PANEL = "P-HALF"
HALF_DH = [[0, 1], [0, 2], [0, 6], [2, 2]]  # in 12-hour bars: 12 h, 1 day, 3 days, 1 day starting 1 day later
HALF_WEIGHTS = ProtocolWeights({(HALF_PANEL, d, h): 1.0 for d, h in HALF_DH})
PRED_KEYS = ("forecast_id", "model_id", "data_version", "target_stream", "asof", "issued_at", "issued_mode",
             "last_target_event_time", "reference_price", "reference_time", "currency", "return_start", "d", "h",
             "horizon_nominal_seconds", "clock", "status", "n_context_pooled", "n_context_attended", "selection_method",
             "selection_hash", "context_contract", "warnings", "expected_return_pct", "expected_return_bps",
             "median_return_bps", "p_up", "p_down", "p_above_threshold", "threshold_bps", "interval", "return_std_bps")
NUM_KEYS = ("expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
            "interval", "return_std_bps", "reference_price")


# The pool / bundle world (also used by test_bundle and test_state_serving) is a REL bundle of the pilot network of
# test_latvora_v2 (relational through the context arrays, cross channel): asked for explicitly.  Re-basing it onto the
# release REL (SELF trainer.train + relational.train_relational per member) is open work (purge phase 2 report).
POOL_SHAPE = PILOT_V2


def _half_cfg():
    """The pilot network of test_latvora_v2 (``POOL_SHAPE``) on the half-day panel."""
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 6,
                 "eval_dh": HALF_DH, "batch": 32, "horizons_per_step": 2, "delays": [0, 2],
                 "fresh_pairs": True, "anchor_mode": "event", "event_anchor_max": 1,
                 "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
        "feature": {"vol_estimator": "yang_zhang", "extra_scale_features": True},
        "net": {"family": "D", "mode": "relational", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 3,
                "cross_channel": True, "scale_pool_stats": ["mean", "p90", "max"], "scale_har_skip": True,
                "pair_min_obs": 8, "dropout": 0.0},
        "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": HALF_PANEL, "path": "<memory>", "bar_seconds": HALF}],
        "split": SPLIT,
    }
    return load_config(exp, command="train")


def _store(n, bar, seed, name, *, scale_after=None, drop=None):
    bars, inst = make_async_bars(4, n, bar, seed)
    if scale_after is not None:                                   # rewrite every price known only after this time
        late = bars["available_at"] > scale_after
        bars.loc[late, ["open", "high", "low", "close"]] *= 1.37
    if drop is not None:                                          # (instrument, last close kept)
        bars = bars[~((bars["instrument_id"] == drop[0]) & (bars["bar_close"] > drop[1]))].reset_index(drop=True)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name=name)


def _day_store(**kw):
    return _store(340, DAY, 7, "pool-day", **kw)


def _half_store(**kw):
    return _store(680, HALF, 5, "pool-half", **kw)


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    root = tmp_path_factory.mktemp("pool")
    day, half = _day_store(), _half_store()
    day.save(root / "day")
    half.save(root / "half")
    for name, kw in (("d11", {}), ("d23", {"train__seed": 23})):
        trainer.train(_train_cfg(epochs=1, shape=POOL_SHAPE, **kw), root / name, device="cpu", weights=WEIGHTS, store=day)
    trainer.train(_half_cfg(), root / "h11", device="cpu", weights=HALF_WEIGHTS, store=half)
    d_arts = [root / "d11" / "model.rmf", root / "d23" / "model.rmf"]
    h_art = root / "h11" / "model.rmf"
    return SimpleNamespace(root=root, day=day, half=half, d_arts=d_arts, h_art=h_art,
                           groups=[(d_arts, day), (h_art, half)])


def _pool(w, **kw):
    args = dict(groups=w.groups, targets=["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")
    args.update(kw)
    return predict_pool(args.pop("groups"), args.pop("targets"), **args)


def test_future_information_cut_refused_even_if_all_groups_skip(w, monkeypatch):
    now = iso_to_ns(ASOF)
    monkeypatch.setattr(api.time, "time_ns", lambda: now)
    with pytest.raises(ApiError, match="before asof"):
        _pool(w, asof=now + 1, horizon_seconds=[0.0])


@pytest.mark.parametrize("bad_delay", [None, "bad", 10**400])
def test_unrepresentable_delay_returns_a_blank_query(w, bad_delay):
    row = _pool(w, delay_seconds=bad_delay)[0]
    _assert_pool_blank(row, "UNSUPPORTED_QUERY")
    assert row.to_dict()["forecast_id"] is None


@pytest.mark.parametrize("field,value", [
    ("economic_id", "another-asset"),
    ("asset_class", "another-class"),
    ("venue", "another-venue"),
    ("calendar_id", "another-calendar"),
    ("price_adjustment", "another-adjustment"),
])
def test_pool_refuses_incompatible_target_contract(w, field, value):
    """Matching reference times and currency still require a shared target contract."""
    from rmf.artifact import load_artifact
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState

    records = w.day.meta.to_records()
    current = next(r for r in records if r["instrument_id"] == "ASY00")
    streams = {sid: w.day.data(sid) for sid in w.day.streams}
    if field == "economic_id":
        current[field] = value  # economic identity is immutable within each Store
    else:
        records.append({**current, field: value, "available_at_ns": iso_to_ns(ASOF) + 1, "revision_id": 1})
        future = Store("future-meta", MetaTable.from_records(records, vocab=w.day.meta.vocab), streams)
        both = _pool(w, groups=[(w.d_arts, future), (w.h_art, w.half)])[0]
        assert len(both.contributors) == 2
        records[-1]["available_at_ns"] = iso_to_ns(ASOF)
    revised = Store("revised-meta", MetaTable.from_records(records, vocab=w.day.meta.vocab), streams)
    cold = _pool(w, groups=[(w.d_arts, revised), (w.h_art, w.half)], issued_at=ISSUED)[0]
    state = FeatureState.from_store(revised, FeatureConfig(**load_artifact(w.d_arts[0]).configs["feature"]))
    warm = _pool(w, groups=[(w.d_arts, None), (w.h_art, w.half)], state={DAY: state}, issued_at=ISSUED)[0]
    for row in (cold, warm):
        assert row.status == "UNSUPPORTED_SCOPE" and row.numbers is None and row.pit_pool is None
        assert row.fields["reason"] == "target_contract"
        assert row.fields["forecast_key"] is None
        assert not row.contributors and all(g.skip == "target_contract" for g in row.groups)
        assert "distribution" not in row.to_dict(include_distribution=True)
    assert cold.fields == warm.fields
    if field == "economic_id":
        current[field] = "unknown"
        unknown = Store("unknown-meta", MetaTable.from_records(records, vocab=w.day.meta.vocab), streams)
        bridged = _pool(w, groups=[(w.d_arts, unknown), (w.h_art, w.half), (w.d_arts, revised)])[0]
        assert bridged.status == "UNSUPPORTED_SCOPE" and bridged.fields["reason"] == "target_contract"


def _same(a: dict, b: dict) -> bool:
    """Exact equality of two output records (repr-exact floats; NaN equals NaN)."""
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _assert_pool_blank(p, status):
    assert p.status == status and p.numbers is None and p.weights is None and p.loc is None and p.scale is None
    d = p.to_dict(include_distribution=True)
    for k in NUM_KEYS:
        assert d[k] is None, k
    assert "distribution" not in d and d["pool_model_ids"] == []
    for g in d["pool_groups"]:
        assert not g["contributed"] and g["reference_price"] is None and "distribution" not in g
    json.dumps(d)


# ----------------------------------------------------------------------------------------------------- one group
def test_one_group_pool_equals_predict(w):
    sids = [f"ASY0{i}@86400.0" for i in range(4)] + ["NOPE@86400.0"]
    cases = [(0.0, [DAY, 3 * DAY, 2 * DAY], [Query(0, 1, 50.0, confidence=0.5), Query(0, 3, 50.0, confidence=0.5),
                                              Query(0, 2, 50.0, confidence=0.5)]),
             (DAY, [DAY], [Query(1, 1, 50.0, confidence=0.5)])]
    n_ok = 0
    for delay, hs, qs in cases:
        ref = predict(w.d_arts, w.day, sids, None, asof=ASOF, queries=qs, device="cpu", issued_at=ISSUED)
        got = predict_pool([(w.d_arts, w.day)], sids, asof=ASOF, horizon_seconds=hs, delay_seconds=delay,
                           threshold_bps=50.0, confidence=0.5, device="cpu", issued_at=ISSUED)
        assert len(got) == len(ref) == len(sids) * len(hs)
        for p, r in zip(got, ref):
            a, b = p.to_dict(include_distribution=True), r.to_dict(include_distribution=True)
            assert _same({k: a[k] for k in b}, b)                 # every predict field, bit-identical
            assert set(a) - set(b) == {"target", "delay_seconds", "horizon_seconds", "pooling_rule", "pool_model_ids",
                                       "pool_groups"}
            assert a["pooling_rule"] == api.POOL_RULE == "equal_weight_union_v1" and len(a["pool_groups"]) == 1
            g = a["pool_groups"][0]
            assert g["model_id"] == r.forecast.model_id and g["n_members"] == 2 and g["bar_seconds"] == DAY
            if r.status == "OK":
                assert p.numbers == r.numbers and p.weights == r.forecast.weights and p.loc == r.forecast.loc
                assert p.scale == r.forecast.scale and g["contributed"] and a["pool_model_ids"] == [r.forecast.model_id]
                n_ok += 1
            else:
                _assert_pool_blank(p, r.status)
    assert n_ok == 4 * 3                                            # 4 targets x (0,1), (0,3), (1,1)
    statuses = {p.status for p in got}
    assert statuses == {"OK", "UNKNOWN_TARGET"}


# ----------------------------------------------------------------------------------------------------- two groups
def _numbers_by_hand(wt, loc, scl, conf, thr):
    a = (np.log(wt)[None, :], loc[None, :], scl[None, :])
    lo, hi = (1 - conf) / 2, 1 - (1 - conf) / 2
    q = [float(np.asarray(D.gmm_quantile_np(*a, p)).reshape(-1)[0]) for p in (lo, 0.5, hi)]
    p_up = float(np.asarray(D.gmm_prob_above_np(*a, np.zeros(1))).reshape(-1)[0])
    return {"expected_return_bps": 1e4 * float(D.gmm_arith_mean_np(*a)[0]), "median_return_bps": 1e4 * np.expm1(q[1]),
            "lower_bps": 1e4 * np.expm1(q[0]), "upper_bps": 1e4 * np.expm1(q[2]), "p_up": p_up,
            "p_above": float(np.asarray(D.gmm_prob_above_np(*a, np.full(1, np.log1p(thr / 1e4)))).reshape(-1)[0]),
            "std_bps": 1e4 * float(np.sqrt(D.gmm_arith_var_np(*a)[0]))}


@pytest.mark.parametrize("delay,hsec,dq,hq", [(0.0, DAY, (0, 1), (0, 2)), (0.0, 3 * DAY, (0, 3), (0, 6)),
                                              (DAY, DAY, (1, 1), (2, 2))])
def test_two_groups_pool_is_the_equal_weight_union_and_every_field_follows_from_it(w, delay, hsec, dq, hq):
    for sid in ("ASY00", "ASY02"):                                    # venue A: both groups' last bars close at the as-of
        pd_ = predict(w.d_arts, w.day, [sid + "@86400.0"], None, asof=ASOF, queries=[Query(*dq, 50.0)], device="cpu")[0]
        ph = predict(w.h_art, w.half, [sid + "@43200.0"], None, asof=ASOF, queries=[Query(*hq, 50.0)], device="cpu")[0]
        assert pd_.status == ph.status == "OK"
        assert pd_.forecast.reference_time == ph.forecast.reference_time == iso_to_ns(ASOF)
        p = _pool(w, targets=[sid], horizon_seconds=[hsec], delay_seconds=delay, threshold_bps=50.0)[0]
        assert p.status == "OK"
        # the hand-computed union: each group's (seed-unioned) mixture with weight 1/2
        wt = np.concatenate([np.asarray(ph.forecast.weights) / 2, np.asarray(pd_.forecast.weights) / 2])
        loc = np.concatenate([ph.forecast.loc, pd_.forecast.loc])
        scl = np.concatenate([ph.forecast.scale, pd_.forecast.scale])
        np.testing.assert_array_equal(p.weights, wt)
        np.testing.assert_array_equal(p.loc, loc)
        np.testing.assert_array_equal(p.scale, scl)
        assert len(p.weights) == 3 * 2 + 3 and sum(p.weights) == pytest.approx(1.0, abs=1e-12)
        # ... the daily group is itself the union of its two seeds (each seed's components carry 1/4 here)
        first = min(api.load_members(w.d_arts, api.resolve_device("cpu")), key=lambda m: m.art.model_id)
        s11 = predict(first, w.day, [sid + "@86400.0"], None, asof=ASOF, queries=[Query(*dq)], device="cpu")[0]
        np.testing.assert_allclose(p.weights[3:6], np.asarray(s11.forecast.weights) / 4, rtol=1e-9)
        np.testing.assert_allclose(p.loc[3:6], s11.forecast.loc, rtol=1e-12)
        # every number follows from the union (independent closed forms) ...
        n, hand = p.numbers, _numbers_by_hand(wt, loc, scl, 0.8, 50.0)
        assert n["expected_return_bps"] == pytest.approx(hand["expected_return_bps"], rel=1e-12, abs=1e-12)
        assert n["expected_return_pct"] == pytest.approx(hand["expected_return_bps"] / 100, rel=1e-12, abs=1e-14)
        assert n["median_return_bps"] == pytest.approx(hand["median_return_bps"], rel=1e-12, abs=1e-12)
        assert n["p_up"] == pytest.approx(hand["p_up"], rel=1e-12) and n["p_down"] == pytest.approx(1 - hand["p_up"], rel=1e-12)
        assert n["p_above_threshold"] == pytest.approx(hand["p_above"], rel=1e-12) and n["threshold_bps"] == 50.0
        assert n["interval"]["lower_bps"] == pytest.approx(hand["lower_bps"], rel=1e-12)
        assert n["interval"]["upper_bps"] == pytest.approx(hand["upper_bps"], rel=1e-12)
        assert n["interval"]["confidence"] == 0.8 and n["return_std_bps"] == pytest.approx(hand["std_bps"], rel=1e-12)
        # ... and equal weighting means: probabilities and the mean are the averages of the two groups'
        assert n["p_up"] == pytest.approx((pd_.numbers["p_up"] + ph.numbers["p_up"]) / 2, rel=1e-12)
        assert n["p_above_threshold"] == pytest.approx(
            (pd_.numbers["p_above_threshold"] + ph.numbers["p_above_threshold"]) / 2, rel=1e-12)
        assert n["expected_return_bps"] == pytest.approx(
            (pd_.numbers["expected_return_bps"] + ph.numbers["expected_return_bps"]) / 2, rel=1e-10, abs=1e-10)
        lo, hi = sorted([pd_.numbers["median_return_bps"], ph.numbers["median_return_bps"]])
        assert lo <= n["median_return_bps"] <= hi
        # Monte Carlo from the union (independent of rmf.dist)
        rng = np.random.default_rng(0)
        comp = rng.choice(len(loc), size=400_000, p=wt / wt.sum())
        r = loc[comp] + scl[comp] * rng.standard_normal(400_000)
        assert n["p_up"] == pytest.approx((r > 0).mean(), abs=5e-3)
        assert n["expected_return_bps"] == pytest.approx(1e4 * np.expm1(r).mean(), abs=3.0)
        # identity and provenance
        d = p.to_dict(include_distribution=True)
        assert d["model_id"].startswith("pool:") and d["model_id"] == api.pool_model_id([pd_.forecast.model_id,
                                                                                        ph.forecast.model_id])
        assert d["pool_model_ids"] == [ph.forecast.model_id, pd_.forecast.model_id]
        assert [g["contributed"] for g in d["pool_groups"]] == [True, True]
        assert [(g["d"], g["h"], g["bar_seconds"]) for g in d["pool_groups"]] == [(*dq, DAY), (*hq, HALF)]
        assert d["pool_groups"][0]["distribution"]["weights"] == pd_.forecast.weights
        assert d["d"] is None and d["h"] is None and d["target_stream"] is None and d["horizon_nominal_seconds"] == hsec
        assert d["reference_time"] == ASOF and d["reference_price"] == ph.forecast.reference_price and d["asof"] == ASOF
        assert d["distribution"]["weights"] == p.weights and d["status"] == "OK" and d["target"] == sid
        assert d["return_start"] == ("close of bar k" if delay == 0 else "close of bar k + 86400 s")
        # warnings: the groups' own + the two synthetic panels have different prices at the same close
        assert "UNVALIDATED_COMBINATION" in d["warnings"] and api.POOL_REFERENCE_MISMATCH in d["warnings"]
        assert api.POOL_GROUP_SKIPPED not in d["warnings"]
        json.dumps(d)
    # group order changes the component order only
    a = _pool(w, horizon_seconds=[DAY], threshold_bps=50.0)[0]
    b = _pool(w, groups=w.groups[::-1], horizon_seconds=[DAY], threshold_bps=50.0)[0]
    assert a.model_id == b.model_id and a.fields["forecast_id"] == b.fields["forecast_id"]
    for k in ("expected_return_bps", "median_return_bps", "p_up", "p_above_threshold", "return_std_bps"):
        assert a.numbers[k] == pytest.approx(b.numbers[k], rel=1e-9, abs=1e-9)


# ----------------------------------------------------------------------------------------------------- skips / statuses
def test_incompatible_horizon_skips_the_group_with_a_warning(w):
    # 12 hours: half a daily bar -> the daily group is skipped; the 12-hour group answers (0, 1) alone
    p = _pool(w, horizon_seconds=[HALF], issued_at=ISSUED)[0]
    ref = predict(w.h_art, w.half, ["ASY00@43200.0"], None, asof=ASOF, queries=[Query(0, 1)], device="cpu",
                  issued_at=ISSUED)[0]
    assert p.status == "OK" and p.numbers == ref.numbers and p.weights == ref.forecast.weights
    d, r = p.to_dict(), ref.to_dict()
    assert _same({k: d[k] for k in r if k != "warnings"}, {k: v for k, v in r.items() if k != "warnings"})
    assert d["warnings"] == r["warnings"] + [api.POOL_GROUP_SKIPPED] and d["model_id"] == ref.forecast.model_id
    g0, g1 = d["pool_groups"]
    assert (g0["contributed"], g0["skip"], g0["status"], g0["d"], g0["h"]) == (
        False, api.SKIP_HORIZON, "UNSUPPORTED_SCOPE", None, None)
    assert (g1["contributed"], g1["skip"], g1["d"], g1["h"]) == (True, None, 0, 1)
    assert d["pool_model_ids"] == [ref.forecast.model_id]
    # a 12-hour delay cannot be expressed in daily bars either
    q = _pool(w, horizon_seconds=[DAY], delay_seconds=HALF)[0]
    assert q.groups[0].skip == api.SKIP_DELAY
    # a 2-day horizon: an integer in both bar sizes, but in neither group's served cells -> each group's own scope status
    s = _pool(w, horizon_seconds=[2 * DAY])[0]
    _assert_pool_blank(s, "UNSUPPORTED_SCOPE")
    assert [g.skip for g in s.groups] == [api.SKIP_STATUS, api.SKIP_STATUS] and s.fields["reason"] == "dh"
    assert [(g.d, g.h) for g in s.groups] == [(0, 2), (0, 4)]


def test_no_group_can_answer_gives_a_non_ok_row_without_numbers(w):
    # 1.5 days: not a daily multiple, and (0, 3) half-day bars is not served
    p = _pool(w, horizon_seconds=[1.5 * DAY])[0]
    _assert_pool_blank(p, "UNSUPPORTED_SCOPE")
    assert [g.skip for g in p.groups] == [api.SKIP_HORIZON, api.SKIP_STATUS] and p.groups[1].reason == "dh"
    assert p.fields["reason"] == "dh"                    # the group that predict was asked decides
    assert p.model_id == api.pool_model_id([g.model_id for g in p.groups])
    _assert_pool_blank(_pool(w, targets=["NOPE"])[0], "UNKNOWN_TARGET")
    # an unknown target stays unknown although the daily group could not even be asked for 12 hours
    u = _pool(w, targets=["NOPE"], horizon_seconds=[HALF])[0]
    _assert_pool_blank(u, "UNKNOWN_TARGET")
    assert [g.skip for g in u.groups] == [api.SKIP_HORIZON, api.SKIP_STATUS]
    # the furthest status of the asked groups: TARGET_NOT_CURRENT (daily) beats UNKNOWN_TARGET (12-hour store without it)
    no_half = _half_store(drop=("ASY00", 0))
    day_gap = _day_store(drop=("ASY00", iso_to_ns("2015-11-10T00:00:00+00:00")))
    _assert_pool_blank(_pool(w, groups=[(w.h_art, no_half), (w.d_arts, day_gap)])[0], "TARGET_NOT_CURRENT")
    for kw in ({"horizon_seconds": [0.0]}, {"horizon_seconds": [-DAY]}, {"horizon_seconds": [float("nan")]},
               {"delay_seconds": -1.0}, {"confidence": 1.0}, {"threshold_bps": float("inf")}):
        q = _pool(w, **kw)[0]
        _assert_pool_blank(q, "UNSUPPORTED_QUERY")
        assert all(g.prediction is None and g.skip == api.SKIP_QUERY for g in q.groups)
    # both stores are older than their staleness limits at this as-of
    late = max(int(st.data(s).available[-1]) for st in (w.day, w.half) for s in st.streams) + 3 * int(DAY * 1e9) + 1
    s = _pool(w, asof=late)[0]
    _assert_pool_blank(s, "STALE_DATA")
    # mixed request keeps the good rows
    mixed = _pool(w, targets=["ASY00", "NOPE"], horizon_seconds=[DAY, 1.5 * DAY])
    assert [m.status for m in mixed] == ["OK", "UNSUPPORTED_SCOPE", "UNKNOWN_TARGET", "UNKNOWN_TARGET"]


def test_request_errors_are_raised(w):
    for kw in ({"groups": []}, {"groups": "x.rmf"}, {"groups": [(w.h_art,)]}, {"targets": "ASY00"}, {"targets": []},
               {"horizon_seconds": []}, {"issued_at": "2015-11-19T00:00:00+00:00"}, {"asof": 1.5},
               {"groups": [([w.d_arts[0], w.h_art], w.day)]}):                  # members of different bar sizes
        with pytest.raises(ApiError):
            _pool(w, **kw)


# ----------------------------------------------------------------------------------------------------- as-of / freshness
def test_asof_is_shared_and_only_complete_bars_of_each_group_are_used(w):
    # The native comparison uses a single target and horizon, so use batch-stable CPU inference.
    p = _pool(w, targets=["ASY00", "ASY01"], horizon_seconds=[DAY, HALF], stable_cpu=True)
    for row in p:
        for g in row.groups:
            if g.prediction is not None:
                assert g.prediction.forecast.asof == iso_to_ns(ASOF)
                assert g.prediction.forecast.last_target_event_time <= iso_to_ns(ASOF)
    # future data changes nothing (both stores rewritten after the as-of)
    cut = iso_to_ns(ASOF)
    fut = _pool(w, groups=[(w.d_arts, _day_store(scale_after=cut)), (w.h_art, _half_store(scale_after=cut))],
                targets=["ASY00", "ASY01"], horizon_seconds=[DAY, HALF], stable_cpu=True)
    for x, y in zip(p, fut):
        assert x.status == y.status and x.weights == y.weights and x.loc == y.loc and x.numbers == y.numbers
    # venue B at midnight: the daily bar closed at 12:00, the 12-hour bar at 18:00 -> different return intervals; the pool
    # keeps the freshest (12-hour) group and skips the other with a warning
    b = p[2]
    assert b.target == "ASY01" and b.status == "OK"
    assert [g.skip for g in b.groups] == [api.SKIP_REFERENCE, None]
    assert b.groups[0].status == "OK" and api.POOL_GROUP_SKIPPED in b.warnings
    one = predict(w.h_art, w.half, ["ASY01@43200.0"], None, asof=ASOF, queries=[Query(0, 2)],
                  device="cpu", stable_cpu=True)[0]
    assert b.numbers == one.numbers and b.fields["reference_time"] == "2015-11-19T18:00:00+00:00"
    # one nanosecond before the midnight close neither midnight bar is available: daily ends at 00:00 the day before, the
    # 12-hour group at 12:00 the day before -> again only the 12-hour group's interval
    e = _pool(w, asof=iso_to_ns(ASOF) - 1)[0]
    assert e.status == "OK" and [g.skip for g in e.groups] == [api.SKIP_REFERENCE, None]
    assert e.fields["reference_time"] == "2015-11-19T12:00:00+00:00"
    # midday: the daily bar of 00:00 is still current (half a bar old), the 12-hour bar of 12:00 is fresher
    m = _pool(w, asof="2015-11-20T12:00:00+00:00")[0]
    assert [g.status for g in m.groups] == ["OK", "OK"] and [g.skip for g in m.groups] == [api.SKIP_REFERENCE, None]


def test_a_group_whose_target_is_not_current_is_skipped(w):
    half_gap = _half_store(drop=("ASY00", iso_to_ns("2015-11-10T00:00:00+00:00")))
    groups = [(w.d_arts, w.day), (w.h_art, half_gap)]
    p = predict_pool(groups, ["ASY00", "ASY02"], asof=ASOF, horizon_seconds=[DAY],
                     device="cpu", issued_at=ISSUED, stable_cpu=True)
    a, c = p
    assert [g.status for g in a.groups] == ["OK", "TARGET_NOT_CURRENT"] and a.groups[1].skip == api.SKIP_STATUS
    ref = predict(w.d_arts, w.day, ["ASY00@86400.0"], None, asof=ASOF, queries=[Query(0, 1)], device="cpu",
                  issued_at=ISSUED, stable_cpu=True)[0]
    da, dr = a.to_dict(include_distribution=True), ref.to_dict(include_distribution=True)
    assert a.status == "OK" and da["warnings"] == dr["warnings"] + [api.POOL_GROUP_SKIPPED]
    assert _same({k: da[k] for k in dr if k != "warnings"}, {k: v for k, v in dr.items() if k != "warnings"})
    assert c.status == "OK" and [g.contributed for g in c.groups] == [True, True]       # the other target is still pooled
    # the whole pool is not current when no group is
    day_gap = _day_store(drop=("ASY00", iso_to_ns("2015-11-10T00:00:00+00:00")))
    n = predict_pool([(w.d_arts, day_gap), (w.h_art, half_gap)], ["ASY00"], asof=ASOF, horizon_seconds=[DAY],
                     device="cpu")[0]
    _assert_pool_blank(n, "TARGET_NOT_CURRENT")


# ----------------------------------------------------------------------------------------------------- CLI
def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "predict.py"
    spec = importlib.util.spec_from_file_location("rmf_predict_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_pool(w, tmp_path, capsys):
    from rmf.cli import _latest_asof

    mod = _script()
    out = tmp_path / "pool.json"
    base = ["pool", "--group", *map(str, w.d_arts), "--store", str(w.root / "day"), "--group", str(w.h_art), "--store",
            str(w.root / "half"), "--targets", "ASY00", "ASY01@86400.0", "NOPE", "--horizon-seconds", "86400", "43200",
            "--threshold-bps", "50", "--device", "cpu"]
    rc = mod.run(base + ["--asof", ASOF, "--json", str(out), "--include-distribution"])
    text = capsys.readouterr().out
    assert rc == 0 and "E[ret]" in text and "skip(horizon_not_bar_multiple)" in text and "UNKNOWN_TARGET" in text
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [(r["target"], r["horizon_seconds"], r["status"]) for r in rows] == [
        ("ASY00", DAY, "OK"), ("ASY00", HALF, "OK"), ("ASY01", DAY, "OK"), ("ASY01", HALF, "OK"),
        ("NOPE", DAY, "UNKNOWN_TARGET"), ("NOPE", HALF, "UNKNOWN_TARGET")]
    api_rows = _pool(w, groups=[(w.d_arts, w.root / "day"), (w.h_art, w.root / "half")], targets=["ASY00"],
                     horizon_seconds=[DAY], threshold_bps=50.0)
    assert rows[0]["p_up"] == pytest.approx(api_rows[0].numbers["p_up"], rel=1e-6)          # batch of 3 targets vs 1
    np.testing.assert_allclose(rows[0]["distribution"]["loc"], api_rows[0].loc, rtol=1e-5, atol=1e-9)
    assert rows[0]["pooling_rule"] == "equal_weight_union_v1" and len(rows[0]["pool_model_ids"]) == 2
    # latest = the newest as-of every store covers
    assert mod.run(base + ["--asof", "latest"]) == 0
    capsys.readouterr()
    rc = mod.run(base + ["--asof", "latest", "--json", str(tmp_path / "latest.json")])
    rows = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert rc == 0 and iso_to_ns(rows[0]["asof"]) == min(_latest_asof(w.root / "day"), _latest_asof(w.root / "half"))
    # request errors
    assert mod.run(base + ["--asof", ASOF, "--json", str(out)]) == 2                         # never overwritten
    assert mod.run(["pool", "--group", str(w.h_art), "--group", str(w.h_art), "--store", str(w.root / "half"),
                    "--targets", "ASY00", "--asof", ASOF, "--horizon-seconds", "43200", "--device", "cpu"]) == 2
    # the other commands still go to rmf.cli
    capsys.readouterr()
    assert mod.run(["inspect", "--artifact", str(w.h_art)]) == 0
    assert json.loads(capsys.readouterr().out)["supported"][0]["target_bar_seconds"] == HALF
