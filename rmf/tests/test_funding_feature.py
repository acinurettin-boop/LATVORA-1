"""Realised funding-rate state (``feature.funding_table``; ``net.loc_funding``).

Synthetic data built here: the daily store of ``test_rv_store`` (AAA, BBB, CCC) and a funding table written to a tmp
parquet file -- AAA: 8 h events, then 4 h, then 1 h (one rate beyond the clip), a 40-day gap (stale: presence 0), 8 h
again; BBB: 8 h events from day 50; CCC: none (unmatched); ZZZ: events but no stream.  Contract under test: definition
(8h normalisation for 8 / 4 / 1 h intervals, clip, event-weighted calendar EWMAs, presence), the as-of rule (an event with
``available_at`` > as-of is excluded; perturbing later events leaves rows <= k unchanged), unmatched / pre-event zeros, hash
neutrality at the default and the table's content hash in the feature hash when on, the query-scalar placement (LAST, after
L24), the zero-initialised ``loc_funding`` network equals the network without it, the sign of the location shift follows
the funding sign for a positive coefficient, and end-to-end CPU training + ``rmf.api.predict``.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import features as FT
from rmf import trainer
from rmf.api import Query, predict
from rmf.config import ConfigError, load_config
from rmf.features import (FUNDING_CLIP_BPS, FUNDING_HALFLIFE_DAYS, FUNDING_PRESENCE_INTERVALS, S_FUND, S_HAR, S_QUERY,
                          FeatureConfig, FundingEvents, funding_event_states, funding_state_series, prepare,
                          prepared_feature_hash)
from rmf.models.loc_signals import FUNDING_U_SCALE_BPS, N_FUND_RATES, FundingSignals, funding_signals
from rmf.models.net import Net
from rmf.sampler import DataConfig, anchors_for, build_batch
from rmf.synthetic import T0_NS
from rmf.trainer import batch_to_torch
from test_latvora_v2 import PILOT_V2, DAY, DAY_NS, SPLIT, WEIGHTS, _train_cfg
from test_rv_store import DAILY, _daily_frame, _paths, _store

H_NS = 3600 * 10**9
LAT_NS = 60 * 10**9
ASOF = "2015-11-20T00:00:00+00:00"
OUT_KEYS = ("logits", "mu", "sigma", "scale_mult")
D_Q = np.array([0, 0, 1, 1], dtype=np.int64)
H_Q = np.array([1, 3, 1, 3], dtype=np.int64)
SEGMENTS = {"AAA": [(10, 150, 8), (150, 200, 4), (200, 220, 1), (260, 340, 8)],
            "BBB": [(50, 340, 8)],
            "ZZZ": [(0, 340, 8)]}
OUTLIER_DAY = 210                                   # an AAA 1 h event with rate 0.03 (8h-equivalent 2400 bps -> clip)


def _events_frame(seed=7, scale=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for inst, segs in SEGMENTS.items():
        for lo, hi, ih in segs:
            nom = T0_NS + lo * DAY_NS + np.arange(0, (hi - lo) * 24 // ih, dtype=np.int64) * ih * H_NS
            ft = nom + rng.integers(0, 20, nom.shape[0]) * 10**6
            day = (nom - T0_NS) / DAY_NS
            rate = 1e-4 * (0.5 + 3.0 * np.sin(2 * np.pi * day / 40.0 + len(inst))) * ih / 8.0 \
                + 5e-5 * rng.standard_normal(nom.shape[0])
            if inst == "AAA" and ih == 1:
                rate[np.argmin(np.abs(day - OUTLIER_DAY))] = 0.03
            rows.append(pd.DataFrame({"instrument_id": inst, "perp_symbol": inst + "USDT", "funding_time": ft,
                                      "funding_time_nominal": nom, "available_at": ft + LAT_NS,
                                      "received_at": ft + LAT_NS, "revision_id": np.int32(0),
                                      "funding_interval_hours": np.int32(ih), "funding_rate": rate * scale}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("fund")
    paths = _paths(5)
    daily_df = pd.concat([_daily_frame(n, paths[n]) for n in DAILY], ignore_index=True)
    daily = _store(daily_df, DAILY, "daily")
    ev = _events_frame()
    ev.to_parquet(root / "funding.parquet", index=False)
    return {"root": root, "daily": daily, "daily_df": daily_df, "events": ev, "path": str(root / "funding.parquet")}


def _fcfg(world=None, **kw) -> FeatureConfig:
    f = replace(FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"])), vol_estimator="close",
                **kw)
    return replace(f, funding_table=world["path"]) if world is not None else f


def _reference(avail_k, ev: pd.DataFrame):
    """Direct loops over the definition (module docstring of features.py)."""
    ev = ev.sort_values("funding_time")
    t = ev["funding_time"].to_numpy(np.int64)
    av = ev["available_at"].to_numpy(np.int64)
    ih = ev["funding_interval_hours"].to_numpy(np.float64)
    x = np.clip(ev["funding_rate"].to_numpy() * 8.0 / ih * 1e4, -FUNDING_CLIP_BPS, FUNDING_CLIP_BPS)
    out = np.zeros((len(avail_k), 4))
    for k, a in enumerate(avail_k):
        known = np.flatnonzero(av <= a)
        if known.size == 0:
            continue
        j = known[-1]
        out[k, 0] = x[j]
        for c, hl in enumerate(FUNDING_HALFLIFE_DAYS, start=1):
            w = 0.5 ** ((t[j] - t[: j + 1]) / (hl * DAY_NS))
            out[k, c] = np.sum(w * x[: j + 1]) / np.sum(w)
        out[k, 3] = float(a - t[j] <= FUNDING_PRESENCE_INTERVALS * ih[j] * 3.6e12)
        if out[k, 3] == 0.0:                       # A13 strict "no forward fill": a stale event contributes nothing
            out[k, :3] = 0.0
    return out


# ----------------------------------------------------------------------------------------------------- definition
def test_normalisation_to_8h_equivalent_bps_and_clip_for_8_4_1_hour_intervals():
    t = T0_NS + np.arange(4, dtype=np.int64) * H_NS
    st = funding_event_states(t, np.array([1e-4, 1e-4, 1e-4, 0.03]), np.array([8.0, 4.0, 1.0, 1.0]))
    np.testing.assert_allclose(st[:, 0], [1.0, 2.0, 8.0, FUNDING_CLIP_BPS], rtol=1e-12)
    st = funding_event_states(t[:2], np.array([-0.03, -5e-4]), np.array([8.0, 4.0]))
    np.testing.assert_allclose(st[:, 0], [-FUNDING_CLIP_BPS, -10.0], rtol=1e-12)


def test_parquet_snapshot_and_hash_are_from_the_same_bytes(tmp_path, monkeypatch):
    original = _events_frame().iloc[:1].copy()
    changed = original.assign(funding_rate=original["funding_rate"] + .003)
    path = tmp_path / "funding.parquet"
    original.to_parquet(path, index=False)
    old_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    read = pd.read_parquet

    def replace_during_parse(source, *args, **kwargs):
        changed.to_parquet(path, index=False)
        return read(source, *args, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(pd, "read_parquet", replace_during_parse)
        first = FT.load_funding_table(path)
    assert first.version == old_hash
    wanted = funding_event_states(original["funding_time"], original["funding_rate"], original["funding_interval_hours"])
    np.testing.assert_array_equal(first.events["AAA"].state, wanted)
    second = FT.load_funding_table(path)
    assert second.version == hashlib.sha256(path.read_bytes()).hexdigest() != first.version
    assert second.events["AAA"].state[0, 0] != first.events["AAA"].state[0, 0]


def test_funding_requires_a_finite_interval():
    frame = _events_frame().iloc[:1].copy()
    frame["funding_interval_hours"] = np.inf
    with pytest.raises(ValueError, match="non-finite .*interval"):
        FT.funding_table_from_frame(frame)


def test_funding_does_not_carry_stale_events_across_very_long_gaps():
    frame = _events_frame().iloc[:2].copy()
    t0, t1 = -8_000_000_000_000_000_000, 8_000_000_000_000_000_000
    frame["instrument_id"] = "X"
    frame["funding_time"] = [t0, t1]
    frame["available_at"] = [t0 + LAT_NS, t1 + LAT_NS]
    frame["funding_interval_hours"] = 8.0
    frame["funding_rate"] = [0.0001, 0.0002]
    events = FT.funding_table_from_frame(frame).events["X"]
    np.testing.assert_array_equal(events.state, [[1, 1, 1], [2, 2, 2]])
    series = funding_state_series(np.asarray([t0 + LAT_NS, t1, t1 + LAT_NS], dtype=np.int64), events)
    np.testing.assert_array_equal(series, [[1, 1, 1, 1], [0, 0, 0, 0], [2, 2, 2, 1]])


def test_event_weighted_calendar_ewma_by_hand():
    t = np.array([0, 3 * DAY_NS, 3 * DAY_NS + 8 * H_NS], dtype=np.int64) + T0_NS
    st = funding_event_states(t, np.array([2e-4, 4e-4, 1e-4]), np.full(3, 8.0))
    x = np.array([2.0, 4.0, 1.0])
    assert st[0, 1] == pytest.approx(2.0) and st[0, 2] == pytest.approx(2.0)          # first event: its own value
    # 3 days later, half-life 3 d: weights (0.5, 1)
    assert st[1, 1] == pytest.approx((0.5 * 2.0 + 4.0) / 1.5, rel=1e-12)
    w30 = 0.5 ** (3.0 / 30.0)
    assert st[1, 2] == pytest.approx((w30 * 2.0 + 4.0) / (w30 + 1.0), rel=1e-12)
    w = 0.5 ** ((t[2] - t) / (3.0 * DAY_NS))
    assert st[2, 1] == pytest.approx(np.sum(w * x) / np.sum(w), rel=1e-12)


def test_presence_is_three_intervals_and_rows_before_the_first_event_are_zero():
    t = T0_NS + np.array([0, 30 * H_NS], dtype=np.int64)
    ev = FundingEvents(time=t, available=t + LAT_NS, interval_hours=np.array([8.0, 1.0]),
                       state=funding_event_states(t, np.array([1e-4, 2e-4]), np.array([8.0, 1.0])))
    a = np.array([t[0] - 1, t[0] + LAT_NS - 1, t[0] + LAT_NS, t[0] + 24 * H_NS, t[0] + 24 * H_NS + 1,
                  t[1] + LAT_NS, t[1] + 3 * H_NS, t[1] + 3 * H_NS + 1], dtype=np.int64)
    s = funding_state_series(a, ev)
    assert s.shape == (8, S_FUND) and s.dtype == np.float32
    assert (s[:2] == 0).all()                                                          # before the first KNOWN event
    np.testing.assert_allclose(s[2:4, 0], 1.0)
    assert s[2, 3] == 1 and s[3, 3] == 1 and s[4, 3] == 0                              # 3 x 8 h after the 8 h event
    # the 1 h event (8h-equivalent 16 bps): presence ends 3 hours after its funding time
    np.testing.assert_allclose(s[5:7, 0], 16.0)
    assert s[5, 3] == 1 and s[6, 3] == 1 and s[7, 3] == 0
    assert (s[4] == 0).all() and (s[7] == 0).all()                                     # stale event: every column 0


def test_funding_state_equals_the_reference_on_a_store(world):
    p = prepare(world["daily"], _fcfg(world))
    assert p.funding_state and p.n_q == S_QUERY + S_FUND and _fcfg(world).n_q == S_QUERY + S_FUND
    for name in ("AAA", "BBB"):
        ps = p.streams[f"{name}@{DAY}"]
        ref = _reference(ps.available, world["events"][world["events"]["instrument_id"] == name])
        assert ps.funding_state.shape == (ps.available.shape[0], S_FUND) and ps.funding_state.dtype == np.float32
        np.testing.assert_allclose(ps.funding_state, ref, rtol=1e-5, atol=1e-5)
    s = p.streams[f"AAA@{DAY}"].funding_state
    # bar k closes at T0 + (k + 1) d; the first event (day 10 00:00) is available 60 s after the close of bar 9
    assert (s[:10] == 0).all() and s[10, 3] == 1
    # the last 1 h event (day 219 23:00) is 1 h old at bar 219, 25 h at bar 220; events resume at day 260 00:00 (bar 260)
    assert s[219, 3] == 1 and (s[220:260, 3] == 0).all() and s[260, 3] == 1
    assert (s[220:260] == 0).all()                                                     # stale: every column 0 (A13)
    st = FT.load_funding_table(world["path"]).events["AAA"].state
    assert st[:, 0].max() == FUNDING_CLIP_BPS                                          # the 0.03 1 h event is clipped
    assert np.isfinite(s).all() and (np.abs(s[:, :3]) <= FUNDING_CLIP_BPS).all()


# ----------------------------------------------------------------------------------------------------- as-of / causality
def test_an_event_available_after_the_bar_is_excluded(world):
    p = prepare(world["daily"], _fcfg(world))
    ps = p.streams[f"BBB@{DAY}"]
    ev = world["events"][world["events"]["instrument_id"] == "BBB"].sort_values("funding_time")
    k = 120
    close_k = int(ps.close_time[k])
    # the 00:00 event at the bar's own close is available 60 s later -> the bar shows the previous (16:00) event
    at_close = ev[(ev["funding_time"] >= close_k) & (ev["funding_time"] < close_k + H_NS)]
    assert len(at_close) == 1 and int(at_close["available_at"].iloc[0]) > int(ps.available[k])
    prev = ev[ev["available_at"] <= int(ps.available[k])].iloc[-1]
    assert int(prev["funding_time"]) < close_k - 7 * H_NS
    assert ps.funding_state[k, 0] == pytest.approx(prev["funding_rate"] * 1e4, rel=1e-5)
    # an as-of 61 s after the close sees it (the table's available_at = funding_time + 60 s)
    tab = FT.funding_table_from_frame(world["events"])
    s2 = funding_state_series(ps.available + 61 * 10**9, tab.events["BBB"])
    assert s2[k, 0] == pytest.approx(at_close["funding_rate"].iloc[0] * 1e4, rel=1e-5)
    np.testing.assert_array_equal(funding_state_series(ps.available, tab.events["BBB"]), ps.funding_state)


def test_perturbing_later_events_leaves_rows_up_to_k_unchanged(world, tmp_path):
    fc = _fcfg(world)
    p = prepare(world["daily"], fc)
    rng = np.random.default_rng(3)
    for k in (60, 180, 300):
        avail_k = int(world["daily"].data(f"AAA@{DAY}").available[k])
        ev = world["events"].copy()
        later = ev["available_at"].to_numpy() > avail_k
        ev.loc[later, "funding_rate"] = ev.loc[later, "funding_rate"].to_numpy() * np.exp(rng.standard_normal(int(later.sum())))
        extra = ev[later].head(3).copy()                     # and a few NEW later events (shifted by 30 minutes)
        extra["funding_time"] += 30 * 60 * 10**9
        extra["available_at"] += 30 * 60 * 10**9
        ev = pd.concat([ev, extra], ignore_index=True)
        path = tmp_path / f"f{k}.parquet"
        ev.to_parquet(path, index=False)
        p2 = prepare(world["daily"], replace(fc, funding_table=str(path)))
        assert p2.funding_data_version != p.funding_data_version and p2.feature_hash != p.feature_hash
        for sid, ps in p.streams.items():
            n = int(np.searchsorted(ps.available, avail_k, side="right"))
            np.testing.assert_array_equal(p2.streams[sid].funding_state[:n], ps.funding_state[:n])
        assert not np.array_equal(p2.streams[f"AAA@{DAY}"].funding_state, p.streams[f"AAA@{DAY}"].funding_state)
    # truncation keeps the prefix (copied) and the version
    avail_k = int(world["daily"].data(f"AAA@{DAY}").available[200])
    tp = trainer.truncate_prepared(p, avail_k + 1)
    assert tp.funding_state and tp.funding_data_version == p.funding_data_version and tp.feature_hash == p.feature_hash
    for sid, ps in tp.streams.items():
        np.testing.assert_array_equal(ps.funding_state, p.streams[sid].funding_state[:ps.X.shape[0]])
        assert not np.shares_memory(ps.funding_state, p.streams[sid].funding_state)


def test_unmatched_streams_get_zeros_and_the_per_bar_matrices_do_not_change(world):
    p0, p1 = prepare(world["daily"], _fcfg()), prepare(world["daily"], _fcfg(world))
    tab = FT.load_funding_table(world["path"])
    assert FT.funding_matches(world["daily"], tab) == {f"AAA@{DAY}": "AAA", f"BBB@{DAY}": "BBB"}
    assert set(tab.events) == {"AAA", "BBB", "ZZZ"}
    assert (p1.streams[f"CCC@{DAY}"].funding_state == 0).all()
    assert np.abs(p1.streams[f"BBB@{DAY}"].funding_state).sum() > 0
    for sid, ps in p1.streams.items():
        q = p0.streams[sid]
        assert q.funding_state is None
        for a in ("X", "vol", "obs", "scale_state"):
            np.testing.assert_array_equal(getattr(ps, a), getattr(q, a))


@pytest.mark.parametrize("bad", ["dup", "late", "column"])     # revisions: first-release vintage since 1.36.0
def test_bad_tables_are_refused(world, bad):
    ev = world["events"].copy()
    if bad == "dup":
        ev = pd.concat([ev, ev.iloc[[5]]], ignore_index=True)
    elif bad == "late":
        ev.loc[3, "available_at"] = ev.loc[3, "funding_time"]
    elif bad == "revision":
        ev.loc[3, "revision_id"] = 1
    else:
        ev = ev.drop(columns=["funding_interval_hours"])
    with pytest.raises((ValueError, NotImplementedError), match="feature.funding_table"):
        FT.funding_table_from_frame(ev)


# ----------------------------------------------------------------------------------------------------- hashes / config
def test_off_by_default_and_hash_neutral(world, tmp_path):
    base = load_config(overrides=["label.span_slack_seconds=0"])
    assert base["feature"]["funding_table"] == "" and base["net"]["loc_funding"] is False
    f0 = FeatureConfig.from_config(base)
    assert f0.n_q == S_QUERY and "funding_table" not in f0.to_dict()
    legacy = {k: v for k, v in base["feature"].items() if k != "funding_table"}
    assert FeatureConfig(**legacy).hash() == f0.hash()
    assert FeatureConfig.from_config({"feature": legacy}) == f0
    assert FeatureConfig(**f0.to_dict()) == f0
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.funding_table")
    C._del_path(stripped, "net.loc_funding")
    on = load_config({"feature": {"funding_table": world["path"]}}, overrides=["label.span_slack_seconds=0"])
    assert C.config_hash(base) == C.config_hash(stripped) != C.config_hash(on)
    p0 = prepare(world["daily"], f0)
    assert p0.feature_hash == f0.hash() == prepared_feature_hash(f0) and not p0.funding_state
    assert p0.funding_data_version == "" and all(ps.funding_state is None for ps in p0.streams.values())
    # rv_store alone keeps its earlier (L26) feature hash: the funding entry is absent
    fr = replace(f0, rv_store="x")
    assert prepared_feature_hash(fr, "v") == prepared_feature_hash(fr, "v", "ignored-when-off")
    # on: the table's content hash (sha256 of the file) enters the feature hash; another table, another hash
    f1 = _fcfg(world)
    p1 = prepare(world["daily"], f1)
    import hashlib
    assert p1.funding_data_version == hashlib.sha256(open(world["path"], "rb").read()).hexdigest()
    assert p1.feature_hash == prepared_feature_hash(f1, "", p1.funding_data_version) != f1.hash() != f0.hash()
    _events_frame(scale=1.01).to_parquet(tmp_path / "b.parquet", index=False)
    pb = prepare(world["daily"], replace(f1, funding_table=str(tmp_path / "b.parquet")))
    assert pb.data_version == p1.data_version and pb.feature_hash != p1.feature_hash
    # composes with L24: 5 + 3 + 4; a missing table is refused clearly
    assert replace(f1, calendar_har=True).n_q == S_QUERY + S_HAR + S_FUND
    with pytest.raises(FileNotFoundError, match="feature.funding_table"):
        prepare(world["daily"], replace(f1, funding_table=str(tmp_path / "missing.parquet")))
    with pytest.raises(FileNotFoundError, match="feature.funding_table"):
        FT.resolve_funding_table("no-such-funding-table.parquet")


def test_config_rules():
    with pytest.raises(ConfigError):
        load_config(overrides=["feature.funding_table=3"])
    with pytest.raises(ConfigError):                       # needs the structured location
        load_config(overrides=["net.family=D", "net.loc_funding=true", "feature.funding_table=x.parquet"])
    with pytest.raises(ConfigError):                       # needs the funding columns
        load_config(overrides=["net.family=D", "net.loc_mode=structured", "net.loc_funding=true"])
    on = load_config(overrides=["net.family=D", "net.loc_mode=structured", "net.loc_funding=true",
                                "feature.funding_table=x.parquet"])
    off = load_config(overrides=["net.family=D", "net.loc_mode=structured", "feature.funding_table=x.parquet"])
    assert C.config_hash(on) != C.config_hash(off)
    with pytest.raises(ValueError, match="loc_funding"):
        trainer.net_config_from(on["net"], _meta(), n_q=S_QUERY, funding_state=False)


def _meta():
    from rmf.ids import MetaTable
    from test_rv_store import _records
    return MetaTable.from_dict(_records(DAILY))


# ----------------------------------------------------------------------------------------------------- model input
def _batch(world, cfg, lo_day=150, n_days=20):
    prep = prepare(world["daily"], FeatureConfig.from_config(cfg))
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    lo = T0_NS + lo_day * DAY_NS
    items = anchors_for(prep, panel, lo, lo + n_days * DAY_NS, dcfg)
    return prep, panel, build_batch(prep, items, panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)


def test_funding_state_is_appended_last_after_l24_to_target_and_context_queries(world):
    cfg = _train_cfg(epochs=1, shape=PILOT_V2, feature__funding_table=world["path"], feature__calendar_har=True)
    cfg0 = _train_cfg(epochs=1, shape=PILOT_V2, feature__calendar_har=True)
    prep, panel, b = _batch(world, cfg)
    prep0, _, b0 = _batch(world, cfg0)
    assert prep.n_q == S_QUERY + S_HAR + S_FUND == 12 and prep0.n_q == 8
    assert b["tgt_q"].shape[1] == 12 and b["ctx_q"].shape[2] == 12
    np.testing.assert_array_equal(b["tgt_q"][:, :8], b0["tgt_q"])                     # earlier scalars untouched
    np.testing.assert_array_equal(b["ctx_q"][:, :, :8], b0["ctx_q"])
    ctx = sorted(panel.context_streams)
    for i, sid in enumerate(b["target_sid"]):
        ps = prep.streams[sid]
        k = int(np.searchsorted(ps.available, int(b["asof"][i]), side="right")) - 1
        np.testing.assert_array_equal(b["tgt_q"][i, 8:], ps.funding_state[k] if ps.obs[k] else np.zeros(4, np.float32))
        for j, cs in enumerate(ctx):
            pc = prep.streams[cs]
            kc = int(np.searchsorted(pc.available, int(b["asof"][i]), side="right")) - 1
            want = pc.funding_state[kc] if (b["ctx_valid"][i, j] and pc.obs[kc]) else np.zeros(4, np.float32)
            np.testing.assert_array_equal(b["ctx_q"][i, j, 8:], want)
    assert (b["ctx_q"][~b["ctx_valid"]] == 0).all()
    assert np.abs(b["tgt_q"][:, 8:]).sum() > 0 and np.abs(b["ctx_q"][:, :, 8:][b["ctx_valid"]]).sum() > 0
    for key in ("tgt_x", "ctx_x", "pair_z", "fresh_z", "tgt_mask", "ctx_mask"):
        np.testing.assert_array_equal(b[key], b0[key])


SU = dict(loc_mode="structured", head_scale="unit")


def _nets(world, prep, mode, shape, seed=0, **kw):
    cfg = _train_cfg(epochs=1, mode=mode, shape=PILOT_V2, feature__funding_table=world["path"])
    dl = int(cfg["data"]["lookback"])
    out = []
    for extra in ({}, {"loc_funding": True}):
        net_d = {**cfg["net"], "mode": mode, "head_shape": shape, **SU, **kw, **extra}
        if shape == "pooled":
            net_d["cross_channel"] = False
            net_d["scale_pool_stats"] = ["mean"]
        ncfg = trainer.net_config_from(net_d, prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                       funding_state=prep.funding_state)
        torch.manual_seed(seed)
        out.append(Net(ncfg, lookback=dl).eval())
    return out


@pytest.mark.parametrize("mode,shape", [("self", "conditional"), ("relational", "conditional"), ("self", "pooled"),
                                        ("relational", "pooled")])
def test_zero_initialised_element_is_exactly_the_network_without_it(world, mode, shape):
    cfg = _train_cfg(epochs=1, mode=mode, shape=PILOT_V2, feature__funding_table=world["path"])
    prep, _, b = _batch(world, cfg)
    tb = batch_to_torch(b, torch.device("cpu"))
    a, b_ = _nets(world, prep, mode, shape)
    missing = b_.load_state_dict(a.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"loc_funding.fund_weight"} and not missing.unexpected_keys
    assert b_.n_params() == a.n_params() + N_FUND_RATES * b_.loc_funding.fund_weight.shape[1]
    assert (b_.loc_funding.fund_weight == 0).all()
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
    for key in OUT_KEYS:
        assert torch.equal(oa[key], ob[key]), key


def test_funding_signals_read_the_last_columns_standardised_and_times_presence(world):
    cfg = _train_cfg(epochs=1, feature__funding_table=world["path"], feature__calendar_har=True)
    _, _, b = _batch(world, cfg, lo_day=200, n_days=60)       # covers the stale gap of AAA (presence 0)
    tb = batch_to_torch(b, torch.device("cpu"))
    u = funding_signals(tb).numpy()
    q = b["tgt_q"]
    np.testing.assert_allclose(u, q[:, -4:-1] / FUNDING_U_SCALE_BPS * q[:, -1:], rtol=1e-6)
    stale = q[:, -1] == 0
    assert stale.any() and (u[stale] == 0).all() and (q[stale][:, -4:] == 0).all()     # stale rows carry nothing


@pytest.mark.parametrize("shape", ["conditional", "pooled"])
def test_sign_of_the_shift_follows_the_funding_sign_and_the_matrix_gets_gradient(world, shape):
    cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2, feature__funding_table=world["path"])
    prep, _, b = _batch(world, cfg, lo_day=60, n_days=120)
    tb = batch_to_torch(b, torch.device("cpu"))
    base, net = _nets(world, prep, "self", shape, drift_mode="zero")
    net.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        net.loc_funding.fund_weight.zero_()
        net.loc_funding.fund_weight[0, -1] = 0.05      # latest rate, constant column of the Fourier basis (+ const)
        ob0 = base(tb)
        m0 = (torch.softmax(ob0["logits"], -1) * ob0["mu"]).sum(-1)
        out = net(tb)
        m1 = (torch.softmax(out["logits"], -1) * out["mu"]).sum(-1)
    u = funding_signals(tb)
    d = (m1 - m0)[:, 0]
    sel = u[:, 0].abs() > 0.05
    assert sel.sum() >= 5 and (u[sel, 0] > 0).any() and (u[sel, 0] < 0).any()       # both signs present
    assert (torch.sign(d[sel]) == torch.sign(u[sel, 0])).all()
    assert (d[u[:, 0] == 0].abs() < 1e-6).all()        # no present funding event -> exactly no shift
    net.train()
    out = net(tb)
    (out["mu"].sum() + out["logits"].sum()).backward()
    g = net.loc_funding.fund_weight.grad
    assert g is not None and g.abs().sum() > 0
    assert isinstance(FundingSignals, type)


# ----------------------------------------------------------------------------------------------------- end to end
def test_trains_end_to_end_and_predicts_through_the_api(world, tmp_path):
    fp = world["path"]
    cfg = _train_cfg(epochs=1, feature__funding_table=fp, net__loc_mode="structured", net__loc_funding=True)
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=world["daily"])
    assert np.isfinite(rep["selection"]["raw_score"])
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["n_q"] == S_QUERY + S_FUND and a.configs["net"]["loc_funding"] is True
    assert "loc_funding.fund_weight" in a.tensors
    assert a.configs["feature"]["funding_table"] == fp
    fcfg = FeatureConfig(**a.configs["feature"])
    version = FT.load_funding_table(fp).version
    assert a.scope["versions"]["feature"] == prepared_feature_hash(fcfg, "", version)
    preds = predict(tmp_path / "r" / "model.rmf", world["daily"], [f"AAA@{DAY}", f"CCC@{DAY}"], None, asof=ASOF,
                    queries=[Query(0, 1), Query(1, 1)], device="cpu")
    assert len(preds) == 4 and all(p.status == "OK" for p in preds)
    assert all(np.isfinite(p.numbers["return_std_bps"]) and p.numbers["return_std_bps"] > 0 for p in preds)
    prep = prepare(world["daily"], fcfg)
    again = predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{DAY}"], None, asof=ASOF, queries=[Query(0, 1)],
                    device="cpu", prepared=prep)
    np.testing.assert_allclose(again[0].forecast.scale, preds[0].forecast.scale, rtol=1e-6)
    with pytest.raises(Exception, match="feature config"):
        predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{DAY}"], None, asof=ASOF, queries=[Query(0, 1)],
                device="cpu", prepared=prepare(world["daily"], replace(fcfg, funding_table="")))
    assert C.iso_to_ns(SPLIT["validation_end"]) < C.iso_to_ns(ASOF)
