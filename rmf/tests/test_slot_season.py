"""Intraday volatility periodicity factor (``feature.slot_season``).

Synthetic hourly streams with a planted hour-of-day volatility pattern (returns of the bars closing in 12:00-17:00 UTC have
3 x the standard deviation of the others), a few missing bars, and a daily store (inactive layout).  Contract under test:
definition against a direct loop (slot of the close time, per-slot bias-corrected EWMA of |f0| in the slot's own
occurrences, normalisation, horizon factor), recovery of the planted ratio, inactivity for daily bars, causality, horizon
averaging (h = 1 is the next bar's slot; a whole week is exactly 1), the batch key, zero-initialised equality of the
network in every mode, the gradient of the new weights, hash neutrality at the default, and end-to-end CPU training ->
artifact -> ``rmf.api.predict``.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import release_shape as RS
from rmf import artifact as art
from rmf import config as C
from rmf import features as FT
from rmf import trainer
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, iso_to_ns, load_config
from rmf.features import SLOT_KEY, FeatureConfig, prepare, prepare_stream
from rmf.ids import MetaTable
from rmf.models.fourier import termstruct_basis
from rmf.models.net import SELF_NEED, Net, NetConfig, batch_need
from rmf.sampler import BATCH_KEYS, DataConfig, anchors_for, build_batch
from rmf.store import Store
from rmf.synthetic import T0_NS
from rmf.trainer import TORCH_BATCH_KEYS, batch_to_torch

H = 3600.0
H_NS = int(H * 1e9)
DAY = 86400.0
DAY_NS = int(DAY * 1e9)
NDAYS = 100
NAMES = ("AAA", "BBB", "CCC")
HIGH_HOURS = range(12, 18)          # UTC hours of the CLOSE time with the high volatility
RATIO = 3.0
PANEL = "P-SLOT"
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-03-01T00:00:00+00:00",
         "validation_start": "2015-03-01T00:00:00+00:00", "validation_end": "2015-03-25T00:00:00+00:00"}
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 4): 1.0, (PANEL, 1, 1): 1.0})
ASOF = "2015-04-05T00:00:00+00:00"


def _records(ids):
    return {"instruments": [
        {"instrument_id": i, "economic_id": i, "asset_class": "crypto", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for i in ids]}


def _frame(name, i, bar_s, n, rng, gaps=False):
    bar_ns = int(bar_s * 1e9)
    close_t = T0_NS + (np.arange(n, dtype=np.int64) + 1) * bar_ns
    hour = (close_t % DAY_NS) // H_NS
    sig = 0.002 * np.where(np.isin(hour, list(HIGH_HOURS)), RATIO, 1.0)
    c = 50.0 * (i + 1) * np.exp(np.cumsum(sig * rng.standard_normal(n)))
    o = np.concatenate([[c[0]], c[:-1]])
    keep = np.ones(n, dtype=bool)
    if gaps:
        keep[rng.choice(np.arange(50, n), size=n // 50, replace=False)] = False
    return pd.DataFrame({
        "instrument_id": name, "bar_seconds": bar_s, "bar_open": close_t[keep] - bar_ns, "bar_close": close_t[keep],
        "available_at": close_t[keep], "received_at": close_t[keep], "revision_id": 0,
        "open": o[keep], "high": np.maximum(o, c)[keep] * 1.0002, "low": np.minimum(o, c)[keep] * 0.9998,
        "close": c[keep], "volume": 1.0e3,
    })


def _store(df, name):
    bars, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(_records(NAMES)), name=name)


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(29)
    hourly = pd.concat([_frame(n, i, H, NDAYS * 24, rng, gaps=(n == "AAA")) for i, n in enumerate(NAMES)],
                       ignore_index=True)
    daily = pd.concat([_frame(n, i, DAY, 300, rng) for i, n in enumerate(NAMES)], ignore_index=True)
    return {"hourly": _store(hourly, "h1"), "daily": _store(daily, "d1"), "hourly_df": hourly}


def _fcfg(**kw) -> FeatureConfig:
    f = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    return replace(f, **{"slot_season": True, **kw})


# ----------------------------------------------------------------------------------------------------- reference loop
def _ref_slot(t_ns, bar_s):
    ts = pd.to_datetime(np.asarray(t_ns), utc=True)
    if bar_s >= 3600.0:
        return np.asarray(ts.day_of_week * 24 + ts.hour, dtype=np.int64)      # Monday 00 = 0
    return np.asarray((ts.hour * 3600 + ts.minute * 60 + ts.second) // int(bar_s), dtype=np.int64)


def _ref_levels(ps, hl_days, k):
    """{slot: m_s(k)} by a direct loop over the definition."""
    bar_s = ps.bar_seconds
    hl = max(1.0, hl_days / 7.0) if bar_s >= 3600.0 else max(1.0, hl_days)
    dec = 0.5 ** (1.0 / hl)
    slot = _ref_slot(ps.close_time, bar_s)
    out = {}
    for s in np.unique(slot[:k + 1]):
        idx = [j for j in range(1, k + 1) if slot[j] == s and ps.obs[j]
               and ps.close_time[j] - ps.close_time[j - 1] == int(bar_s * 1e9)]
        if idx:
            a = np.abs(ps.X[idx, 0].astype(np.float64))
            w = dec ** np.arange(len(idx) - 1, -1, -1, dtype=np.float64)
            out[int(s)] = float(np.sum(w * a) / np.sum(w))
    return out


def _ref_log_g(ps, hl_days, k, d, h):
    m = _ref_levels(ps, hl_days, k)
    if not m:
        return 0.0
    rms = np.sqrt(np.mean(np.square(list(m.values()))))
    bar_ns = int(ps.bar_seconds * 1e9)
    sl = _ref_slot(ps.close_time[k] + np.arange(d + 1, d + h + 1, dtype=np.int64) * bar_ns, ps.bar_seconds)
    g2 = [(m[int(s)] / rms) ** 2 if int(s) in m else 1.0 for s in sl]
    return 0.5 * np.log(np.mean(g2))


# ----------------------------------------------------------------------------------------------------- definition
def test_slot_layouts_and_slot_of_the_close_time():
    assert FT.slot_layout(3600.0) == ("hour_of_week", 168) and FT.slot_layout(7200.0) == ("hour_of_week", 168)
    assert FT.slot_layout(900.0) == ("time_of_day", 96) and FT.slot_layout(300.0) == ("time_of_day", 288)
    assert FT.slot_layout(86400.0) is None and FT.slot_layout(7 * 86400.0) is None
    t = T0_NS + np.arange(0, 400, dtype=np.int64) * 900 * 10**9 + 900 * 10**9
    np.testing.assert_array_equal(FT.slot_of(t, 900.0), _ref_slot(t, 900.0))
    t = T0_NS + np.arange(0, 400, dtype=np.int64) * H_NS
    np.testing.assert_array_equal(FT.slot_of(t, 3600.0), _ref_slot(t, 3600.0))
    assert (FT.slot_of(t, 86400.0) == -1).all()
    assert FT.slot_halflife_occurrences(3600.0, 28.0) == 4.0 and FT.slot_halflife_occurrences(900.0, 28.0) == 28.0
    assert FT.slot_halflife_occurrences(3600.0, 3.0) == 1.0                                 # floor 1


@pytest.mark.parametrize("hl_days", [28.0, 3.0])
def test_state_and_horizon_factor_equal_the_direct_loop(world, hl_days):
    p = prepare(world["hourly"], _fcfg(slot_halflife_days=hl_days))
    assert p.slot_season
    ps = p.streams[f"AAA@{H}"]                                     # the stream with missing bars
    assert ps.slot_state.shape == (ps.X.shape[0], 2) and ps.slot_state.dtype == np.float64
    gaps = np.flatnonzero(np.diff(ps.close_time) != H_NS) + 1
    assert gaps.size > 10 and np.isnan(ps.slot_state[gaps, 0]).all()          # a return over a gap does not contribute
    for k in (60, 400, 1301, ps.X.shape[0] - 1):
        m = _ref_levels(ps, hl_days, k)
        slot_k = int(_ref_slot(ps.close_time[k:k + 1], H)[0])
        if not np.isnan(ps.slot_state[k, 0]):
            assert ps.slot_state[k, 0] == pytest.approx(m[slot_k], rel=1e-10)
        assert ps.slot_state[k, 1] == pytest.approx(np.mean(np.square(list(m.values()))), rel=1e-9)
        d = np.array([0, 0, 1, 0, 2, 0], dtype=np.int64)
        h = np.array([1, 4, 1, 24, 13, 500], dtype=np.int64)
        got = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, np.array([k]), d, h)[0]
        want = [_ref_log_g(ps, hl_days, k, int(a), int(b)) for a, b in zip(d, h)]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


def test_the_factor_recovers_the_planted_hour_of_day_ratio(world):
    # nearly flat per-slot weights (a very long half-life) and a slow standardiser: the levels estimate the planted sigmas
    p = prepare(world["hourly"], _fcfg(slot_halflife_days=10_000.0, vol_halflife_bars=2_000.0))
    for sid in (f"BBB@{H}", f"CCC@{H}"):
        ps = p.streams[sid]
        ks = np.arange(1500, ps.X.shape[0])
        lg = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, ks, np.array([0]), np.array([1]))[:, 0]
        nxt_hour = ((ps.close_time[ks] + H_NS) % DAY_NS) // H_NS
        hi = np.isin(nxt_hour, list(HIGH_HOURS))
        ratio = np.exp(lg[hi]).mean() / np.exp(lg[~hi]).mean()
        assert ratio == pytest.approx(RATIO, rel=0.15)                       # the planted ratio, up to sampling noise
        # at the last bar (nearly equal weights over all bars): the ratio of the stream's own mean |f0| of the two groups
        last = ps.X.shape[0] - 1
        lgl = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, np.array([last]), np.arange(168),
                                   np.ones(168, dtype=np.int64))[0]
        hh = np.isin(((ps.close_time[last] + (np.arange(168) + 1) * H_NS) % DAY_NS) // H_NS, list(HIGH_HOURS))
        bar_hi = np.isin((ps.close_time % DAY_NS) // H_NS, list(HIGH_HOURS))
        a = np.abs(ps.X[:, 0])
        emp = a[bar_hi & ps.obs].mean() / a[~bar_hi & ps.obs].mean()
        assert np.exp(lgl[hh]).mean() / np.exp(lgl[~hh]).mean() == pytest.approx(emp, rel=0.01)
        # RMS normalisation: the seasonal VARIANCE factors average to 1 over the slots ...
        assert np.mean(np.exp(2 * lgl)) == pytest.approx(1.0, rel=1e-12)
        # ... so a whole week of label bars has exactly G = 1
        week = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, ks[-50:], np.array([0, 3]), np.array([168, 336]))
        np.testing.assert_allclose(week, 0.0, atol=1e-12)


def test_horizon_averaging(world):
    p = prepare(world["hourly"], _fcfg())
    ps = p.streams[f"BBB@{H}"]
    ks = np.arange(800, 900)
    lg = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, ks, np.array([0, 1, 0, 0]), np.array([1, 1, 2, 2000]))
    # h = 1: the next bar's own factor g_{slot(k+1)}(k); d = 1, h = 1: the bar after it; h = 2: the mean of their squares
    g1 = np.exp(lg[:, 0])
    g2 = np.exp(lg[:, 1])
    np.testing.assert_allclose(np.exp(2 * lg[:, 2]), 0.5 * (g1 ** 2 + g2 ** 2), rtol=1e-10)
    # h = 1 is g of the next bar's slot from the state at k: m_{slot(k+1)}(k) / sqrt(m2_k)
    look = FT.SlotLookup([ps.close_time], [ps.slot_state], [H])
    for j, (step, col) in enumerate(((1, 0), (2, 1))):
        s = FT.slot_of(ps.close_time[ks] + step * H_NS, H)
        m = look.level(s, ks, 0)
        np.testing.assert_allclose(lg[:, col], np.log(m / np.sqrt(ps.slot_state[ks, 1])), rtol=0, atol=1e-12)
    assert np.abs(lg[:, 3]).max() < 0.02                                      # a long window averages toward 1
    assert np.abs(lg[:, 0]).max() > 0.3                                       # the planted pattern is visible at h = 1


def test_inactive_for_daily_bars(world):
    p = prepare(world["daily"], _fcfg())
    for ps in p.streams.values():
        assert np.isnan(ps.slot_state).all()
    ps = p.streams[f"AAA@{DAY}"]
    lg = FT.slot_season_log_g(ps.slot_state, ps.close_time, DAY, np.arange(30, 60), np.array([0, 1]), np.array([1, 5]))
    assert (lg == 0).all()
    cfg = _train_cfg(bar_seconds=DAY)
    panel = trainer.panel_from_config(cfg["panels"][0], p)
    dcfg = DataConfig.from_config(cfg)
    items = anchors_for(p, panel, T0_NS + 100 * DAY_NS, T0_NS + 120 * DAY_NS, dcfg)
    b = build_batch(p, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    assert (b[SLOT_KEY] == 0).all()


def test_the_state_is_causal(world):
    fc = _fcfg()
    sd = world["hourly"].data(f"AAA@{H}")
    ps = prepare_stream(f"AAA@{H}", sd, fc)
    k = 1700
    cut = SimpleNamespace(n_rows=k + 1, ohlcv=sd.ohlcv[:k + 1], ohlc_present=sd.ohlc_present[:k + 1],
                          close_time=sd.close_time[:k + 1], available=sd.available[:k + 1], bar_seconds=sd.bar_seconds)
    pc = prepare_stream(f"AAA@{H}", cut, fc)
    np.testing.assert_array_equal(pc.slot_state, ps.slot_state[:k + 1])
    # perturb every later bar: the state <= k and the factor of every query at k are bit-equal
    ohlcv = sd.ohlcv.copy()
    ohlcv[k + 1:] *= np.exp(0.2 * np.random.default_rng(1).standard_normal((sd.n_rows - k - 1, 1)))
    pert = SimpleNamespace(n_rows=sd.n_rows, ohlcv=ohlcv, ohlc_present=sd.ohlc_present, close_time=sd.close_time,
                           available=sd.available, bar_seconds=sd.bar_seconds)
    pp = prepare_stream(f"AAA@{H}", pert, fc)
    np.testing.assert_array_equal(pp.slot_state[:k + 1], ps.slot_state[:k + 1])
    assert not np.array_equal(pp.slot_state, ps.slot_state)
    d, h = np.array([0, 1, 0]), np.array([1, 1, 50])
    ks = np.arange(k - 30, k + 1)
    np.testing.assert_array_equal(FT.slot_season_log_g(pp.slot_state, sd.close_time, H, ks, d, h),
                                  FT.slot_season_log_g(ps.slot_state, sd.close_time, H, ks, d, h))
    np.testing.assert_array_equal(FT.slot_season_log_g(pc.slot_state, cut.close_time, H, ks, d, h),
                                  FT.slot_season_log_g(ps.slot_state, sd.close_time, H, ks, d, h))
    # the trainer's physical truncation keeps the per-stream state (copied)
    p = prepare(world["hourly"], fc)
    cut_ns = int(sd.available[k]) + 1
    tp = trainer.truncate_prepared(p, cut_ns)
    assert tp.slot_season
    for sid, q in tp.streams.items():
        np.testing.assert_array_equal(q.slot_state, p.streams[sid].slot_state[:q.X.shape[0]])
        assert not np.shares_memory(q.slot_state, p.streams[sid].slot_state)


# ----------------------------------------------------------------------------------------------------- batch key
def _train_cfg(*, bar_seconds=H, mode="self", epochs=1, **extra):
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 4,
                 "eval_dh": [[0, 1], [0, 4], [1, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1],
                 "row_stride": 6, "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
        "feature": {"slot_season": True},
        "net": {**RS.net_section(mode), "mixture_k": 3},           # the release network (purge phase 2 re-base)
        "train": {"max_epochs": epochs, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": bar_seconds}],
        "split": SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


@pytest.fixture(scope="module")
def hworld(world):
    cfg = _train_cfg()
    prep = prepare(world["hourly"], FeatureConfig.from_config(cfg))
    prep0 = prepare(world["hourly"], replace(FeatureConfig.from_config(cfg), slot_season=False))
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    items = anchors_for(prep, panel, T0_NS + 60 * DAY_NS, T0_NS + 62 * DAY_NS, dcfg)[:24]
    return SimpleNamespace(cfg=cfg, prep=prep, prep0=prep0, panel=panel, dcfg=dcfg, items=items,
                           lcfg=trainer.LabelConfig.from_config(cfg))


D_Q = np.array([0, 0, 1, 0], dtype=np.int64)
H_Q = np.array([1, 4, 1, 3], dtype=np.int64)


def _b(w, prep=None, **kw):
    return build_batch(prep or w.prep, w.items, w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, with_labels=True,
                       label_cfg=w.lcfg, **kw)


def test_the_batch_key_is_the_target_factor_and_nothing_else_changes(hworld):
    w = hworld
    b, b0 = _b(w), _b(w, w.prep0)
    assert list(b) == list(BATCH_KEYS) + [SLOT_KEY] and list(b0) == list(BATCH_KEYS)
    assert b[SLOT_KEY].shape == (len(w.items), D_Q.size) and b[SLOT_KEY].dtype == np.float32
    for key in BATCH_KEYS:
        if isinstance(b0[key], np.ndarray):
            np.testing.assert_array_equal(b[key], b0[key])
    for i, (sid, k, _) in enumerate(w.items):
        ps = w.prep.streams[sid]
        want = FT.slot_season_log_g(ps.slot_state, ps.close_time, H, np.array([k]), D_Q, H_Q)[0]
        np.testing.assert_array_equal(b[SLOT_KEY][i], want.astype(np.float32))
    assert np.abs(b[SLOT_KEY]).max() > 0.1
    # a reduced batch (self mode) carries the target key too, and batch_to_torch moves it
    red = _b(w, need=SELF_NEED)
    np.testing.assert_array_equal(red[SLOT_KEY], b[SLOT_KEY])
    assert SLOT_KEY in batch_to_torch(red, "cpu") and SLOT_KEY in batch_to_torch(b, "cpu")
    assert set(batch_to_torch(b0, "cpu")) == set(TORCH_BATCH_KEYS)


# ----------------------------------------------------------------------------------------------------- network
def _ncfg(w, **kw) -> NetConfig:
    base = dict(family="D", d_model=16, heads=2, layers=2, r_latent=4, mixture_k=3, dropout=0.0,
                cat_vocab_sizes=tuple(len(w.prep.meta.vocab[f]) + 1 for f in ("asset_class", "quote_currency",
                                                                               "calendar_id", "volume_kind",
                                                                               "price_adjustment")),
                n_features=w.prep.n_features, n_q=w.prep.n_q)
    base.update(kw)
    return NetConfig(**base).validate()


def _pair(w, **kw):
    torch.manual_seed(5)
    a = Net(_ncfg(w, **kw)).eval()
    torch.manual_seed(5)
    b = Net(_ncfg(w, slot_season=True, **kw)).eval()
    return a, b


VARIANTS = [dict(mode="self"), dict(mode="relational"), dict(mode="pooled"),
            dict(mode="self", scale_skip="termstruct", scale_mlp=False),
            dict(mode="self", loc_mode="structured", head_scale="unit", head_shape="pooled", query_basis="termstruct",
                 scale_skip="termstruct_q")]


@pytest.mark.parametrize("kw", VARIANTS)
def test_zero_initialised_network_equals_the_network_without_the_element(hworld, kw):
    a, b = _pair(hworld, **kw)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"scale_branch.slot_w"} and (sb["scale_branch.slot_w"] == 0).all()
    for key in sa:
        assert torch.equal(sa[key], sb[key]), key
    tb = batch_to_torch(_b(hworld), "cpu")
    with torch.no_grad():
        oa, ob = a(tb), b(tb)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(oa[key], ob[key]), key
    assert b.n_params() == a.n_params() + 5
    with pytest.raises(KeyError):
        b({k: v for k, v in tb.items() if k != SLOT_KEY})


@pytest.mark.parametrize("kw", [dict(mode="self"), dict(mode="self", scale_skip="termstruct", scale_mlp=False)])
def test_the_gradient_reaches_the_new_weights_and_the_term_is_as_defined(hworld, kw):
    _, net = _pair(hworld, **kw)
    tb = batch_to_torch(_b(hworld), "cpu")
    out = net(tb)
    torch.log(out["scale_mult"]).sum().backward()               # = sum f_sigma (inside the clamp at the start)
    psi = termstruct_basis(tb["queries"])
    want = torch.einsum("bqm,bq->m", psi, tb[SLOT_KEY])
    g = net.scale_branch.slot_w.grad
    assert g is not None and g.abs().sum() > 0
    torch.testing.assert_close(g, want, rtol=1e-5, atol=1e-6)
    # with a set weight the term is (w . psi) * log G, added before the clamp
    with torch.no_grad():
        net.scale_branch.slot_w.copy_(torch.tensor([0.4, -0.1, 0.2, 0.0, 0.3]))
        f1 = torch.log(net(tb)["scale_mult"])
        net.scale_branch.slot_w.zero_()
        f0 = torch.log(net(tb)["scale_mult"])
    term = torch.einsum("bqm,m->bq", psi, torch.tensor([0.4, -0.1, 0.2, 0.0, 0.3])) * tb[SLOT_KEY]
    clip = net.cfg.sigma_term_clip
    torch.testing.assert_close(f1, torch.clamp(f0 + term, -clip, clip), rtol=1e-5, atol=1e-6)


def test_the_reduced_batch_gives_the_same_outputs(hworld):
    _, net = _pair(hworld, mode="self")
    with torch.no_grad():
        net.scale_branch.slot_w.copy_(torch.tensor([0.4, -0.1, 0.2, 0.0, 0.3]))
    assert batch_need(net.cfg) == SELF_NEED
    full, red = batch_to_torch(_b(hworld), "cpu"), batch_to_torch(_b(hworld, need=SELF_NEED), "cpu")
    with torch.no_grad():
        of, orr = net(full), net(red)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(of[key], orr[key])


# ----------------------------------------------------------------------------------------------------- hashes / config
def test_off_by_default_and_hash_neutral():
    base = load_config(overrides=["label.span_slack_seconds=0"])
    assert base["feature"]["slot_season"] is False and base["feature"]["slot_halflife_days"] == 28.0
    f0 = FeatureConfig.from_config(base)
    assert "slot_season" not in f0.to_dict() and "slot_halflife_days" not in f0.to_dict()
    legacy = {k: v for k, v in base["feature"].items() if k not in ("slot_season", "slot_halflife_days")}
    assert FeatureConfig(**legacy).hash() == f0.hash()                       # neutral at the default ...
    assert FeatureConfig.from_config({"feature": legacy}) == f0               # ... and older artifacts still load
    assert FeatureConfig(**f0.to_dict()) == f0
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.slot_season")
    C._del_path(stripped, "feature.slot_halflife_days")
    on = load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "feature.slot_season=true"])
    on_hl = load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "feature.slot_season=true",
                                   "feature.slot_halflife_days=10"])
    assert C.config_hash(base) == C.config_hash(stripped)
    assert len({C.config_hash(base), C.config_hash(on), C.config_hash(on_hl)}) == 3
    f1, f2 = FeatureConfig.from_config(on), FeatureConfig.from_config(on_hl)
    assert len({f0.hash(), f1.hash(), f2.hash()}) == 3 and f1.n_q == f0.n_q
    assert f1.to_dict()["slot_season"] is True and f1.to_dict()["slot_halflife_days"] == 28.0
    assert FeatureConfig(**f1.to_dict()) == f1
    # the network: the key is absent from the serialised default net config and the default network has no slot_w
    nd = NetConfig(family="D", cat_vocab_sizes=(2,) * 5)
    assert "slot_season" not in nd.to_dict() and "slot_season" in replace(nd, slot_season=True).to_dict()
    assert NetConfig.from_dict(replace(nd, slot_season=True).to_dict()).slot_season is True
    assert all("slot_w" not in k for k in Net(nd).state_dict())


@pytest.mark.parametrize("bad", ["feature.slot_halflife_days=0", "feature.slot_halflife_days=-3",
                                 "feature.slot_season=1"])
def test_schema_rejects_bad_values(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=["net.family=D", bad])


def test_other_families_are_refused():
    load_config(overrides=["net.family=D", "feature.slot_season=true"])
    with pytest.raises(ConfigError, match="slot_season"):
        load_config(overrides=["net.family=B", "feature.slot_season=true"])
    with pytest.raises(ValueError, match="slot_season"):
        NetConfig(family="B", cat_vocab_sizes=(2,) * 5, slot_season=True).validate()
    with pytest.raises(ValueError):
        replace(_fcfg(), slot_halflife_days=0.0)


# ----------------------------------------------------------------------------------------------------- end to end
def test_trains_end_to_end_and_predicts_through_the_api(world, tmp_path):
    from rmf import update as U

    cfg = _train_cfg(epochs=1)
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=world["hourly"])
    assert np.isfinite(rep["selection"]["raw_score"])
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["slot_season"] is True
    assert a.configs["feature"]["slot_season"] is True and a.configs["feature"]["slot_halflife_days"] == 28.0
    w = a.state_dict()["scale_branch.slot_w"]
    assert w.shape == (5,) and w.abs().sum() > 0                    # trained away from its zero start
    fcfg = FeatureConfig(**a.configs["feature"])
    assert a.scope["versions"]["feature"] == fcfg.hash()
    preds = predict(tmp_path / "r" / "model.rmf", world["hourly"], [f"AAA@{H}", f"BBB@{H}"], None, asof=ASOF,
                    queries=[Query(0, 1), Query(0, 4), Query(1, 1)], device="cpu")
    assert len(preds) == 6 and all(p.status == "OK" for p in preds)
    assert all(np.isfinite(p.numbers["return_std_bps"]) and p.numbers["return_std_bps"] > 0 for p in preds)
    # the same forecast from a prepared object; a prepared object without the slot state is refused
    prep = prepare(world["hourly"], fcfg)
    again = predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{H}"], None, asof=ASOF, queries=[Query(0, 1)],
                    device="cpu", prepared=prep)
    np.testing.assert_allclose(again[0].forecast.scale, preds[0].forecast.scale, rtol=1e-6)
    with pytest.raises(Exception, match="feature config"):
        predict(tmp_path / "r" / "model.rmf", None, [f"AAA@{H}"], None, asof=ASOF, queries=[Query(0, 1)],
                device="cpu", prepared=prepare(world["hourly"], replace(fcfg, slot_season=False)))
    # incremental update: the same config describes the parent's network
    ncfg = U._check_net(a, cfg, prep)
    assert ncfg.slot_season is True
    assert iso_to_ns(SPLIT["validation_end"]) < iso_to_ns(ASOF)
