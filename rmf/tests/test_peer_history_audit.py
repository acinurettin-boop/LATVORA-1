"""REL must see the same historical inputs regardless of the calling interface."""
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import api, directed_rel
from rmf.features import FeatureConfig
from rmf.ids import InstrumentMeta, MetaTable
from rmf.state import FeatureState
from rmf.store import Store
from test_api_pool import w  # noqa: F401
from test_state import world, models, _cut, NAMES, H_NS, QS  # noqa: F401


def test_scale_free_lead_is_invariant_to_batch_extent():
    meta = MetaTable([InstrumentMeta(i, i, "x", "A", "E", "c", "b", "f", None, 0, None, 0, 0) for i in "XY"])
    times = np.arange(96, dtype=np.int64) * 60_000_000_000
    rng = np.random.default_rng(5)
    x = rng.normal(size=96)
    x[-33:] = 1 + 3e-7 * rng.normal(size=33)
    y = np.roll(x, -1)
    y[-1] = 1.
    def stream(v):
        return SimpleNamespace(available=times, close_time=times, bar_seconds=60., obs=np.ones(96, bool),
                               X=v.astype(np.float32)[:, None])
    p = SimpleNamespace(meta=meta, streams={"X@60.0": stream(x), "Y@60.0": stream(y)})
    def calc(ids):
        return directed_rel.directed_columns(
            p, [("X@60.0", k, times[k]) for k in ids], peer_sids=["Y@60.0"],
            stats=["lead1_sf", "lead1_sf_strength", "lead1_sf_coverage"], counts=np.ones(len(ids), int),
            min_peers=1)[-1]
    ref = calc([95])
    assert ref[2] == 1.
    np.testing.assert_array_equal(ref, calc([32, 95]))


def test_target_gap_does_not_truncate_peer_history(world, models, monkeypatch):
    art = models["encoder"]
    cfg = FeatureConfig(**api.load_members(art, api.resolve_device("cpu"))[0].art.configs["feature"])
    asof = world["tmax"] - 3 * H_NS
    frame = _cut(world["dfh"], -1, asof)
    hole = frame.instrument_id.eq(NAMES[0]) & frame.bar_close.between(asof-12*H_NS, asof-5*H_NS)
    cold = Store.build(frame.loc[~hole], world["meta"], name="gap")
    targets = [f"{NAMES[0]}@3600.0"]
    kw = dict(asof=asof, queries=QS, device="cpu", issued_at=asof)
    seen = []
    build = api.build_batch
    def watch(*args, **kwargs):
        batch = build(*args, **kwargs)
        seen.append((batch["pair_obs"].copy(), batch["pair_z"].copy()))
        return batch
    monkeypatch.setattr(api, "build_batch", watch)
    a = api.predict(art, cold, targets, None, **kw)
    long = FeatureState.from_store(cold, cfg, tail_bars=48)
    b = api.predict(art, None, targets, None, state=long, **kw)
    assert a[0].status == b[0].status == "OK"
    np.testing.assert_array_equal(seen[0][0], seen[1][0])
    np.testing.assert_allclose(seen[0][1], seen[1][1], atol=1e-6)
    assert a[0].forecast.forecast_key == b[0].forecast.forecast_key
    short = FeatureState.from_store(cold, cfg, tail_bars=34)
    with pytest.raises(api.ApiError, match="tail_bars"):
        api.predict(art, None, targets, None, state=short, **kw)


def test_stale_target_does_not_extend_other_targets_history(world, models):
    art = models["encoder"]
    cfg = FeatureConfig(**api.load_members(art, api.resolve_device("cpu"))[0].art.configs["feature"])
    asof = world["tmax"] - 3 * H_NS
    frame = _cut(world["dfh"], -1, asof)
    stale = frame.instrument_id.eq(NAMES[0]) & (frame.bar_close > asof - 96*H_NS)
    cut = Store.build(frame.loc[~stale], world["meta"], name="gap")
    targets = [f"{n}@3600.0" for n in NAMES[:2]]
    kw = dict(asof=asof, queries=QS[:1], device="cpu", issued_at=asof)
    state = FeatureState.from_store(cut, cfg, tail_bars=48)
    a = api.predict(art, cut, targets, None, **kw)
    b = api.predict(art, None, targets, None, state=state, **kw)
    assert [p.status for p in a] == [p.status for p in b] == ["TARGET_NOT_CURRENT", "OK"]
    assert a[1].forecast.forecast_key == b[1].forecast.forecast_key


def test_excluded_self_copies_cannot_demand_extra_peer_history():
    meta = MetaTable([InstrumentMeta(i, econ, "x", "A", "E", "c", "b", "f", None, 0, None, 0, 0)
                      for i, econ in (("X", "a"), ("Z", "a"), ("Y", "b"))])
    def stream(t, seconds=60.):
        return SimpleNamespace(available=np.arange(t, t+5), close_time=np.arange(t, t+5), bar_seconds=seconds)
    streams = {"X@60.0": stream(0), "Y@60.0": stream(20), "Z@1.0": stream(30, 1.)}
    bounds = api._peer_time_bounds(streams, ["X@60.0"], 4, True, meta)
    assert bounds("Z@1.0") == (None, None)
    bounds = api._peer_time_bounds(streams, ["X@60.0", "Y@60.0"], 4, True, meta)
    assert bounds("Z@1.0") == (20, None)
    assert bounds("Y@60.0") == (0, 0)


def test_external_streams_cannot_share_a_filename_silently(tmp_path):
    from rmf.external_signals import ExternalFeed
    path = tmp_path / "perp" / "a_b.csv"
    path.parent.mkdir()
    path.write_text("available_ts,funding\n1,.012\n")
    with pytest.raises(ValueError, match="ambiguous external"):
        ExternalFeed(tmp_path, ["perp"]).features(["a/b", "a:b"], [1, 1])
    for sid in ("a/b", "a:b"):
        feed = ExternalFeed(tmp_path, ["perp"])
        feed.bind_universe(["a/b", "a:b"])
        with pytest.raises(ValueError, match="ambiguous external"):
            feed.features([sid], [1])


@pytest.mark.parametrize("mapped", [False, True, "even"])
@pytest.mark.parametrize("outer", [(.3, .7), (1., 45.)])
def test_weighted_pool_median_lies_between_separated_members(mapped, outer):
    from scipy.special import log_ndtr, logsumexp
    from scipy.optimize import brentq
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    centers = np.array([.00002, .0001])
    weights = np.array(outer)
    def member(m):
        mapping = (np.array([0., .25, .5, .75, 1.]), np.array([[0., .2, .5, .8, 1.]])) if mapped else ()
        if mapped == "even":
            from rmf.calibration import pit_probit_map
            u, g = pit_probit_map(np.array([.1, .9]), 40, 1., symmetric=True)
            mapping = (u, g[None, :])
        return CalibratedMixture(np.array([[.5, .5]]), np.array([[m-.01, m+.01]]),
                                 np.array([[.0005, .0005]]), *mapping)
    pool = PITPool([member(m) for m in centers], weights)
    def residual(q):
        right = logsumexp(np.log(weights) + log_ndtr((q-centers-.01)/.0005))
        left = logsumexp(np.log(weights) + log_ndtr((centers-.01-q)/.0005))
        return right - left
    ref = brentq(residual, *centers, xtol=1e-16)
    assert pool.quantiles_rows(np.array([[.5]])).item() == pytest.approx(ref, abs=1e-14)


def test_xs_only_dropout_covers_the_full_peer_universe_with_context_cap():
    from dataclasses import replace
    from rmf.sampler import DataConfig, build_batch
    from test_target_peers_only import _cfg
    from test_xs_stats import _world, item_at
    w = _world()
    items = [item_at(w, "N0", 12)] * 48
    def draw(cap, rate):
        return build_batch(w.prepared, items, w.panel, [0], [1],
                           replace(DataConfig.from_config(_cfg()), context_max=cap), exit_before_ns=None,
                           with_labels=False, rng=np.random.default_rng(47), xs_peer_dropout=rate)
    a, b, uncapped = draw(2, 0.), draw(2, .95), draw(0, .95)
    assert b["xs_n"].mean() < a["xs_n"].mean()/2
    np.testing.assert_array_equal(b["ctx_valid"], a["ctx_valid"])
    np.testing.assert_array_equal(b["xs_n"], uncapped["xs_n"])
    np.testing.assert_array_equal(b["xs_stat"], uncapped["xs_stat"])



def test_zero_weight_group_never_reads_extra_feeds(w, monkeypatch):
    from test_api_pool import DAY, HALF, _pool
    predict = api.predict
    seen = []
    def watch(members, store, *args, **kw):
        seen.append(store)
        return predict(members, store, *args, **kw)
    monkeypatch.setattr(api, "predict", watch)
    day, half = _pool(w, horizon_seconds=[DAY, HALF], member_weights=[1., 0.])
    assert seen == [w.day]
    assert day.status == "OK" and day.groups[1].skip == "zero_weight"
    assert half.status == "UNSUPPORTED_SCOPE" and half.numbers is None
