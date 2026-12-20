"""Intraday realised-variance state of a daily model (``feature.rv_store``).

Synthetic stores built here: one hourly path per instrument; the daily bars are aggregated from that path (so the expected
RV is computable by hand), the intraday store holds the hourly bars with a few gaps, a late-available bar and two days of
low coverage.  Contract under test: definition (reference sum, coverage rule, rescaling), as-of rule, causality across BOTH
stores, unmatched streams, hash neutrality at the default, the intraday ``data_version`` in the feature hash when on, the
query-scalar placement in a built batch, and end-to-end CPU training + ``rmf.api.predict``.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rmf import artifact as art
from rmf import config as C
from rmf import features as FT
from rmf import trainer
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.config import ConfigError, iso_to_ns, load_config
from rmf.features import S_HAR, S_QUERY, S_RV, FeatureConfig, prepare, prepared_feature_hash, realised_variance
from rmf.ids import MetaTable
from rmf.sampler import DataConfig, anchors_for, build_batch
from rmf.store import Store
from rmf.synthetic import T0_NS
from test_latvora_v2 import DAY, DAY_NS, SPLIT, WEIGHTS, _train_cfg

H = 3600.0
H_NS = int(H * 1e9)
PER_DAY = 24
NDAYS = 340
INTRA = ("AAA", "BBB", "DDD")          # DDD exists only intraday (ignored)
DAILY = ("AAA", "BBB", "CCC")          # CCC has no intraday stream (unmatched -> zeros)
LOW_DAY, HALF_DAY, LATE_DAY = 100, 120, 140   # daily bar indices k of the AAA special cases
LATE_DELAY_NS = 30 * 60 * 10**9
ASOF = "2015-11-20T00:00:00+00:00"      # a daily close (00:00 UTC) after validation_end


def _records(ids):
    return {"instruments": [
        {"instrument_id": i, "economic_id": i, "asset_class": "crypto", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for i in ids]}


def _paths(seed=5):
    """Hourly close path per instrument (close time of bar j = T0 + (j + 1) h); day-varying volatility."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, name in enumerate(sorted(set(INTRA) | set(DAILY))):
        d = np.arange(NDAYS)
        day_sig = 0.003 * np.exp(0.6 * np.sin(2 * np.pi * d / 45.0 + i) + 0.2 * rng.standard_normal(NDAYS))
        r = np.repeat(day_sig, PER_DAY) * rng.standard_normal(NDAYS * PER_DAY)
        out[name] = 50.0 * (i + 1) * np.exp(np.cumsum(r))
    return out


def _intraday_frame(name, c, rng):
    n = c.shape[0]
    o = np.concatenate([[c[0]], c[:-1]])
    close_t = T0_NS + (np.arange(n, dtype=np.int64) + 1) * H_NS
    avail = close_t.copy()
    keep = rng.random(n) >= 0.02
    if name == "AAA":
        for day in (LOW_DAY, HALF_DAY, LATE_DAY):                         # no random gaps around the special days
            keep[(day - 2) * PER_DAY:(day + 3) * PER_DAY] = True
        keep[LOW_DAY * PER_DAY + 10:(LOW_DAY + 1) * PER_DAY] = False     # 10 of 24 bars: coverage < 0.5 -> missing
        keep[HALF_DAY * PER_DAY + 14:(HALF_DAY + 1) * PER_DAY] = False   # 14 of 24 bars: rescaled by 24 / 14
        avail[(LATE_DAY + 1) * PER_DAY - 1] += LATE_DELAY_NS              # the bar closing AT close_k comes out late
    return pd.DataFrame({
        "instrument_id": name, "bar_seconds": H, "bar_open": close_t[keep] - H_NS, "bar_close": close_t[keep],
        "available_at": avail[keep], "received_at": avail[keep], "revision_id": 0,
        "open": o[keep], "high": np.maximum(o, c)[keep] * 1.0005, "low": np.minimum(o, c)[keep] * 0.9995,
        "close": c[keep], "volume": 1.0e3,
    })


def _daily_frame(name, c):
    blk = c.reshape(NDAYS, PER_DAY)
    o = np.concatenate([[c[0]], blk[:-1, -1]])
    close_t = T0_NS + (np.arange(NDAYS, dtype=np.int64) + 1) * DAY_NS
    return pd.DataFrame({
        "instrument_id": name, "bar_seconds": DAY, "bar_open": close_t - DAY_NS, "bar_close": close_t,
        "available_at": close_t, "received_at": close_t, "revision_id": 0,
        "open": o, "high": np.maximum(blk.max(1), o) * 1.0005, "low": np.minimum(blk.min(1), o) * 0.9995,
        "close": blk[:, -1], "volume": 1.0e5,
    })


def _frames(seed=5):
    paths = _paths(seed)
    rng = np.random.default_rng(seed + 1)
    intra = pd.concat([_intraday_frame(n, paths[n], rng) for n in INTRA], ignore_index=True)
    daily = pd.concat([_daily_frame(n, paths[n]) for n in DAILY], ignore_index=True)
    return daily, intra


def _store(df, ids, name):
    bars, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(_records(ids)), name=name)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rv")
    daily_df, intra_df = _frames()
    daily, intra = _store(daily_df, DAILY, "daily"), _store(intra_df, INTRA, "m60")
    intra.save(root / "intra")
    return {"root": root, "daily": daily, "intra": intra, "rv_path": str(root / "intra"), "daily_df": daily_df,
            "intra_df": intra_df}


def _fcfg(world=None, **kw) -> FeatureConfig:
    f = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    f = replace(f, vol_estimator="close", **kw)
    return replace(f, rv_store=world["rv_path"]) if world is not None else f


def _reference_rv(close_k, avail_k, isd):
    """Direct loop over the definition (exact-grid 'previous bar exists' rule)."""
    ct, av, c = isd.close_time, isd.available, isd.ohlcv[:, 3]
    bar_ns = int(isd.bar_seconds * 1e9)
    K = close_k.shape[0]
    rv, cov = np.full(K, np.nan), np.zeros(K)
    for k in range(1, K):
        s, n = 0.0, 0
        for j in np.flatnonzero((ct > close_k[k - 1]) & (ct <= close_k[k]) & (av <= avail_k[k])):
            if j >= 1 and ct[j - 1] == ct[j] - bar_ns:
                s += np.log(c[j] / c[j - 1]) ** 2
                n += 1
        cov[k] = n * isd.bar_seconds / ((close_k[k] - close_k[k - 1]) * 1e-9)
        if cov[k] >= 0.5:
            rv[k] = s / cov[k]
    return rv, cov


# ----------------------------------------------------------------------------------------------------- definition
def test_rv_equals_the_reference_sum_with_the_coverage_rule_and_rescaling(world):
    daily, intra = world["daily"], world["intra"]
    for name in ("AAA", "BBB"):
        sd, isd = daily.data(f"{name}@{DAY}"), intra.data(f"{name}@{H}")
        rv, cov = realised_variance(sd.close_time, sd.available, isd)
        ref, rcov = _reference_rv(sd.close_time, sd.available, isd)
        np.testing.assert_allclose(cov, rcov, rtol=0, atol=1e-12)
        assert np.array_equal(np.isfinite(rv), np.isfinite(ref)) and np.isnan(rv[0])
        np.testing.assert_allclose(rv[np.isfinite(rv)], ref[np.isfinite(ref)], rtol=1e-9, atol=0)
        assert (cov[1:] > 0.9).mean() > 0.9                         # ~2 % random gaps
    sd, isd = daily.data(f"AAA@{DAY}"), intra.data(f"AAA@{H}")
    rv, cov = realised_variance(sd.close_time, sd.available, isd)
    c = isd.ohlcv[:, 3]

    def full(k):        # squared returns of the interval's (gap-free) bars, from the previous daily close on
        sel = (isd.close_time >= sd.close_time[k - 1]) & (isd.close_time <= sd.close_time[k])
        return np.sum(np.diff(np.log(c[sel])) ** 2)
    # 10 of 24 returns -> coverage 10/24 < 0.5 -> missing
    assert cov[LOW_DAY] == pytest.approx(10 / 24) and np.isnan(rv[LOW_DAY])
    # 14 of 24 returns -> present, rescaled by 24 / 14
    assert cov[HALF_DAY] == pytest.approx(14 / 24)
    assert rv[HALF_DAY] == pytest.approx(full(HALF_DAY) * 24 / 14, rel=1e-9)
    # the next day's first return has no previous bar -> skipped: 23 of 24
    assert cov[HALF_DAY + 1] == pytest.approx(23 / 24)
    # a complete day: exactly the sum of its 24 squared returns (the first one uses the previous day's last close)
    k = LATE_DAY - 1
    assert cov[k] == pytest.approx(1.0) and rv[k] == pytest.approx(full(k), rel=1e-9)


def test_an_intraday_bar_available_after_the_daily_bar_is_excluded(world):
    daily, intra = world["daily"], world["intra"]
    sd, isd = daily.data(f"AAA@{DAY}"), intra.data(f"AAA@{H}")
    j = int(np.flatnonzero(isd.close_time == sd.close_time[LATE_DAY])[0])
    assert isd.available[j] > sd.available[LATE_DAY] and isd.close_time[j] == sd.close_time[LATE_DAY]
    rv, cov = realised_variance(sd.close_time, sd.available, isd)
    c = np.log(isd.ohlcv[:, 3])
    want = np.sum(np.diff(c[j - 24:j]) ** 2)                       # the 23 returns available by close_k
    assert cov[LATE_DAY] == pytest.approx(23 / 24) and rv[LATE_DAY] == pytest.approx(want * 24 / 23, rel=1e-9)
    # the late bar is in no interval as of its own daily bar; the next day's first return uses its close (24 of 24)
    assert cov[LATE_DAY + 1] == pytest.approx(1.0)
    # the same bar available on time would be counted at k
    on_time = copy.copy(isd)
    on_time.available = isd.available.copy()
    on_time.available[j] = isd.close_time[j]
    rv2, cov2 = realised_variance(sd.close_time, sd.available, on_time)
    assert cov2[LATE_DAY] == pytest.approx(1.0) and rv2[LATE_DAY] == pytest.approx(np.sum(np.diff(c[j - 24:j + 1]) ** 2), rel=1e-9)


def test_rv_state_definition_and_zero_rows(world):
    daily = world["daily"]
    fc = _fcfg(world)
    p = prepare(daily, fc)
    assert p.rv_state and p.n_q == S_QUERY + S_RV and S_RV == 4 and fc.n_q == S_QUERY + S_RV
    sid = f"AAA@{DAY}"
    sd, ps = daily.data(sid), p.streams[sid]
    assert ps.rv_state.shape == (sd.n_rows, S_RV) and ps.rv_state.dtype == np.float32
    rv, _ = realised_variance(sd.close_time, sd.available, world["intra"].data(f"AAA@{H}"))
    r = np.full(sd.n_rows, np.nan)
    r[1:] = np.diff(np.log(sd.ohlcv[:, 3]))
    vol = FT._vol_series(r, fc.vol_halflife_bars, fc.vol_floor)
    for k in (np.flatnonzero(ps.obs)[0], np.flatnonzero(ps.obs)[40], LOW_DAY, HALF_DAY, LATE_DAY, sd.n_rows - 1):
        assert ps.obs[k]
        for j, hl in enumerate(fc.rv_halflife_bars):
            dec = 0.5 ** (1.0 / hl)
            idx = np.flatnonzero(np.isfinite(rv[:k + 1]))
            wts = dec ** (k - idx)
            e = np.sum(wts * rv[idx]) / np.sum(wts)
            want = np.clip(np.log(max(e, fc.vol_floor ** 2)) - 2 * np.log(vol[k]), -fc.clip_vr, fc.clip_vr)
            assert abs(float(ps.rv_state[k, j]) - want) < 1e-5
        assert ps.rv_state[k, 3] == float(np.isfinite(rv[k]))
    assert ps.rv_state[LOW_DAY, 3] == 0 and ps.rv_state[LOW_DAY, 0] != 0      # missing RV: EWMA of earlier bars, presence 0
    assert (ps.rv_state[~ps.obs] == 0).all() and np.isfinite(ps.rv_state).all()


def test_unmatched_streams_get_zeros_and_the_per_bar_matrices_do_not_change(world):
    daily = world["daily"]
    p0, p1 = prepare(daily, _fcfg()), prepare(daily, _fcfg(world))
    assert FT.rv_matches(daily, world["intra"]) == {f"AAA@{DAY}": f"AAA@{H}", f"BBB@{DAY}": f"BBB@{H}"}
    assert (p1.streams[f"CCC@{DAY}"].rv_state == 0).all()
    assert np.abs(p1.streams[f"BBB@{DAY}"].rv_state).sum() > 0
    for sid, ps in p1.streams.items():
        q = p0.streams[sid]
        assert q.rv_state is None
        for a in ("X", "vol", "obs", "scale_state"):
            np.testing.assert_array_equal(getattr(ps, a), getattr(q, a))


def test_rv_state_is_causal_when_later_bars_of_both_stores_change(world, tmp_path):
    daily_df, intra_df = world["daily_df"], world["intra_df"]
    fc = _fcfg(world)
    p = prepare(world["daily"], fc)
    k = LATE_DAY
    avail_k = int(world["daily"].data(f"AAA@{DAY}").available[k])
    rng = np.random.default_rng(3)

    def perturb(df):
        df = df.copy()
        later = df["available_at"].to_numpy() > avail_k
        f = np.exp(0.05 * rng.standard_normal(int(later.sum())))
        for col in ("open", "high", "low", "close"):
            df.loc[later, col] = df.loc[later, col].to_numpy() * f
        return df

    d2, i2 = _store(perturb(daily_df), DAILY, "daily"), _store(perturb(intra_df), INTRA, "m60")
    i2.save(tmp_path / "intra2")
    p2 = prepare(d2, replace(fc, rv_store=str(tmp_path / "intra2")))
    assert i2.data_version != world["intra"].data_version
    for sid, ps in p.streams.items():
        n = int(np.searchsorted(ps.available, avail_k, side="right"))
        np.testing.assert_array_equal(p2.streams[sid].rv_state[:n], ps.rv_state[:n])
        assert n < ps.rv_state.shape[0]
    assert not np.array_equal(p2.streams[f"AAA@{DAY}"].rv_state, p.streams[f"AAA@{DAY}"].rv_state)   # later rows do move
    # truncation keeps the prefix (copied)
    tp = trainer.truncate_prepared(p, avail_k + 1)
    assert tp.rv_state and tp.rv_data_version == p.rv_data_version
    for sid, ps in tp.streams.items():
        np.testing.assert_array_equal(ps.rv_state, p.streams[sid].rv_state[:ps.X.shape[0]])
        assert not np.shares_memory(ps.rv_state, p.streams[sid].rv_state)


# ----------------------------------------------------------------------------------------------------- hashes / config
def test_off_by_default_and_hash_neutral(world):
    base = load_config(overrides=["label.span_slack_seconds=0"])
    assert base["feature"]["rv_store"] == "" and base["feature"]["rv_halflife_bars"] == [1.0, 5.0, 22.0]
    f0 = FeatureConfig.from_config(base)
    assert f0.n_q == S_QUERY and "rv_store" not in f0.to_dict() and "rv_halflife_bars" not in f0.to_dict()
    legacy = {k: v for k, v in base["feature"].items() if k not in ("rv_store", "rv_halflife_bars")}
    assert FeatureConfig(**legacy).hash() == f0.hash()                       # neutral at the default ...
    assert FeatureConfig.from_config({"feature": legacy}) == f0               # ... and older artifacts still load
    assert FeatureConfig(**f0.to_dict()) == f0
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.rv_store")
    C._del_path(stripped, "feature.rv_halflife_bars")
    on = load_config({"feature": {"rv_store": world["rv_path"]}}, overrides=["label.span_slack_seconds=0"])
    assert C.config_hash(base) == C.config_hash(stripped) != C.config_hash(on)
    p0 = prepare(world["daily"], f0)
    assert p0.feature_hash == f0.hash() == prepared_feature_hash(f0, "") and p0.rv_data_version == "" and not p0.rv_state
    assert all(ps.rv_state is None for ps in p0.streams.values())
    # the L24 key composes: both on -> 5 + 3 + 4
    f2 = replace(f0, calendar_har=True, rv_store=world["rv_path"])
    assert f2.n_q == S_QUERY + S_HAR + S_RV and f2.to_dict()["rv_halflife_bars"] == [1.0, 5.0, 22.0]


def test_the_intraday_data_version_enters_the_feature_hash_when_on(world, tmp_path, monkeypatch):
    f0 = _fcfg()
    f1 = _fcfg(world)
    p1 = prepare(world["daily"], f1)
    assert f1.hash() != f0.hash()
    assert p1.rv_data_version == world["intra"].data_version
    assert p1.feature_hash == prepared_feature_hash(f1, world["intra"].data_version) != f1.hash()
    # a relative path is resolved against the repository root; the SAME config (same relative path) on other intraday
    # data (one bar changed) gives another feature hash, while the daily data_version is unchanged
    df = world["intra_df"].copy()
    df.loc[5, ["open", "high", "low", "close"]] = df.loc[5, ["open", "high", "low", "close"]].to_numpy() * 1.01
    _store(df, INTRA, "m60").save(tmp_path / "b" / "intra")
    rel = replace(f1, rv_store="intra")
    monkeypatch.setattr(FT, "REPO_ROOT", world["root"])
    assert FT.resolve_rv_store("intra") == world["root"] / "intra"
    pa = prepare(world["daily"], rel)
    assert pa.rv_data_version == p1.rv_data_version
    monkeypatch.setattr(FT, "REPO_ROOT", tmp_path / "b")
    pb = prepare(world["daily"], rel)
    assert pb.data_version == pa.data_version and pb.rv_data_version != pa.rv_data_version
    assert pb.feature_hash != pa.feature_hash
    assert pb.feature_hash == prepared_feature_hash(rel, pb.rv_data_version)
    monkeypatch.undo()
    # a missing store is refused clearly (absolute, and relative to the real repository root)
    with pytest.raises(FileNotFoundError, match="feature.rv_store"):
        prepare(world["daily"], replace(f1, rv_store=str(tmp_path / "missing")))
    with pytest.raises(FileNotFoundError, match="feature.rv_store"):
        FT.resolve_rv_store("no-such-intraday-store")


@pytest.mark.parametrize("bad", ["feature.rv_halflife_bars=[1, 5]", "feature.rv_halflife_bars=[1, 0, 5]",
                                 "feature.rv_store=3"])
def test_schema_rejects_bad_rv_values(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=[bad])


def test_feature_config_rejects_bad_half_lives():
    with pytest.raises(ValueError):
        replace(_fcfg(), rv_halflife_bars=(1.0, -2.0, 3.0))


# ----------------------------------------------------------------------------------------------------- model input
def test_rv_state_is_appended_after_l24_to_target_and_context_queries(world):
    rvp = world["rv_path"]
    cfg = _train_cfg(epochs=1, feature__rv_store=rvp, feature__calendar_har=True)
    cfg0 = _train_cfg(epochs=1, feature__calendar_har=True)
    prep, prep0 = prepare(world["daily"], FeatureConfig.from_config(cfg)), prepare(world["daily"], FeatureConfig.from_config(cfg0))
    assert prep.n_q == S_QUERY + S_HAR + S_RV == 12 and prep0.n_q == 8
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    lo = T0_NS + 150 * DAY_NS
    items = anchors_for(prep, panel, lo, lo + 20 * DAY_NS, dcfg)
    b = build_batch(prep, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    b0 = build_batch(prep0, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    assert b["tgt_q"].shape[1] == 12 and b["ctx_q"].shape[2] == 12
    np.testing.assert_array_equal(b["tgt_q"][:, :8], b0["tgt_q"])                     # earlier scalars untouched
    np.testing.assert_array_equal(b["ctx_q"][:, :, :8], b0["ctx_q"])
    ctx = sorted(panel.context_streams)
    for i, sid in enumerate(b["target_sid"]):
        ps = prep.streams[sid]
        k = int(np.searchsorted(ps.available, int(b["asof"][i]), side="right")) - 1
        np.testing.assert_array_equal(b["tgt_q"][i, 8:], ps.rv_state[k] if ps.obs[k] else np.zeros(4, np.float32))
        for j, cs in enumerate(ctx):
            pc = prep.streams[cs]
            kc = int(np.searchsorted(pc.available, int(b["asof"][i]), side="right")) - 1
            want = pc.rv_state[kc] if (b["ctx_valid"][i, j] and pc.obs[kc]) else np.zeros(4, np.float32)
            np.testing.assert_array_equal(b["ctx_q"][i, j, 8:], want)
    assert (b["ctx_q"][~b["ctx_valid"]] == 0).all()
    assert np.abs(b["tgt_q"][:, 8:]).sum() > 0 and np.abs(b["ctx_q"][:, :, 8:][b["ctx_valid"]]).sum() > 0
    assert ("fresh_z" in b) is ("fresh_z" in b0)                                 # fresh pairs exist in the pilot network only
    for key in ("tgt_x", "ctx_x", "pair_z", "tgt_mask", "ctx_mask") + (("fresh_z",) if "fresh_z" in b0 else ()):
        np.testing.assert_array_equal(b[key], b0[key])


def test_trains_end_to_end_and_predicts_through_the_api(world, tmp_path):
    rvp = world["rv_path"]
    cfg = _train_cfg(epochs=1, feature__rv_store=rvp)
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=world["daily"])
    assert np.isfinite(rep["selection"]["raw_score"])
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["n_q"] == S_QUERY + S_RV
    assert a.configs["feature"]["rv_store"] == rvp and a.configs["feature"]["rv_halflife_bars"] == [1.0, 5.0, 22.0]
    fcfg = FeatureConfig(**a.configs["feature"])
    assert a.scope["versions"]["feature"] == prepared_feature_hash(fcfg, world["intra"].data_version)
    preds = predict(tmp_path / "r" / "model.rmf", world["daily"], [f"AAA@{DAY}", f"CCC@{DAY}"], None, asof=ASOF,
                    queries=[Query(0, 1), Query(1, 1)], device="cpu")
    assert len(preds) == 4 and all(p.status == "OK" for p in preds)
    assert all(np.isfinite(p.numbers["return_std_bps"]) and p.numbers["return_std_bps"] > 0 for p in preds)
    # the same forecast from a prepared object (the api's other data path)
    prep = prepare(world["daily"], fcfg)
    again = predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{DAY}"], None, asof=ASOF, queries=[Query(0, 1)],
                    device="cpu", prepared=prep)
    np.testing.assert_allclose(again[0].forecast.scale, preds[0].forecast.scale, rtol=1e-6)
    # a prepared object without the intraday data is refused (other feature config)
    with pytest.raises(Exception, match="feature config"):
        predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{DAY}"], None, asof=ASOF, queries=[Query(0, 1)],
                device="cpu", prepared=prepare(world["daily"], replace(fcfg, rv_store="")))
    assert iso_to_ns(SPLIT["validation_end"]) < iso_to_ns(ASOF)

def test_rv_preserves_quiet_returns_following_a_large_move(world):
    # One jump in a preceding interval must not consume the precision of this interval.
    isd = copy.copy(world["intra"].data(f"AAA@{H}"))
    time = (np.arange(9, dtype=np.int64) + 1) * H_NS
    logs = np.array([0.0, 0.75, 0.75, 0.75, 0.75, 0.75 + 1e-9, 0.75 - 1e-9, 0.75 + 1e-9, 0.75])
    price = np.exp(logs)
    isd.close_time = time
    isd.available = time
    isd.ohlcv = np.repeat(price[:, None], 5, axis=1)
    coarse = time[[0, 4, 8]]
    for delay in (0, H_NS):
        avail = time.copy()
        avail[-1] += delay
        isd.available = avail
        rv, cov = realised_variance(coarse, coarse, isd)
        r = np.diff(np.log(price[4:]))
        if delay:
            r = r[:-1]
        assert cov[2] == r.size / 4
        assert rv[2] == pytest.approx(np.sum(r ** 2) / cov[2], rel=1e-12, abs=0)
