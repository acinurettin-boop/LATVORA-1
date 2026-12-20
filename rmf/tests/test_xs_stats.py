"""Cross-sectional scale statistics of the relational block (``rmf/xs.py``).

Synthetic multi-market daily world: three calendars with different close times (XNYS 21:00, XIST 15:00, 24x7 00:00 UTC),
missing bars, a late publisher (bar available 3 h after its close), an economic alias pair, an instrument whose calendar
changes in time, a one-member market and an hourly stream of the same calendar (never a peer of a daily target).

Contract under test: reference loop == vectorised table (bit for bit, also off the grid and under peer dropout); the
definition against an independent direct computation; permutation invariance; variable N; causality (future bars, late
publisher, stale peers); economic-alias exclusion; group codes follow category VALUES under a reordered vocabulary;
refusal of a statistic without its source.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from conftest import DAY_S, HOUR_S, build_world, small_overrides
from rmf import config as C
from rmf import xs
from rmf.features import FeatureConfig, prepare
from rmf.ids import split_stream_id
from rmf.sampler import anchors, build_batch
from rmf.synthetic import T0_NS
from rmf.xs import XS_STATS, XsTable, xs_batch, xs_reference

DAY_NS = int(DAY_S * 1e9)
H_NS = int(HOUR_S * 1e9)
N_DAYS = 70
CLOSE_H = {"XNYS": 21, "XIST": 15, "24x7": 0, "XLON": 16}
SWITCH_DAY = 40                                   # instrument SW: XIST before this day's 00:00, XNYS from then on
T_SWITCH = T0_NS + SWITCH_DAY * DAY_NS
N3_GAP = (30, 31)                                 # N3 has no bar on these two consecutive days
FEATURE_ON = ["feature.extra_scale_features=true", "feature.calendar_har=true"]
MIN_PEERS = 2                                     # the synthetic markets are small


def sid(iid: str, bar_s: float = DAY_S) -> str:
    return f"{iid}@{float(bar_s)}"


def _frame(iid, close_h, rng, market, *, lag_h=0, drop=(), bar_s=DAY_S, n=N_DAYS) -> pd.DataFrame:
    bar_ns = int(bar_s * 1e9)
    close_t = T0_NS + (np.arange(n, dtype=np.int64) + 1) * bar_ns + (close_h * H_NS if bar_s == DAY_S else 0)
    c = 100.0 * np.exp(np.cumsum(0.01 * (0.7 * market[:n] + 0.7 * rng.standard_normal(n))))
    keep = np.ones(n, dtype=bool)
    keep[list(drop)] = False
    c, close_t = c[keep], close_t[keep]
    o = np.concatenate([[c[0]], c[:-1]])
    wig = np.abs(rng.standard_normal((2, c.size))) * 0.004
    return pd.DataFrame({
        "instrument_id": np.full(c.size, iid, dtype=object), "bar_seconds": np.full(c.size, float(bar_s)),
        "bar_open": close_t - bar_ns, "bar_close": close_t, "available_at": close_t + lag_h * H_NS,
        "received_at": close_t + lag_h * H_NS, "revision_id": np.zeros(c.size, dtype=np.int32),
        "open": o, "high": np.maximum(o, c) * np.exp(wig[0]), "low": np.minimum(o, c) * np.exp(-wig[1]), "close": c,
        "volume": np.full(c.size, np.nan)})


def _rec(iid, cal, econ=None, eff_from=T0_NS - DAY_NS, eff_to=None, rev=0):
    return {"instrument_id": iid, "economic_id": econ or iid, "asset_class": "equity", "quote_currency": "USD",
            "venue": "SYN", "calendar_id": cal, "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
            "effective_from_ns": int(eff_from), "effective_to_ns": eff_to, "available_at_ns": int(eff_from),
            "revision_id": rev}


def _world(extra=FEATURE_ON):
    rng = np.random.default_rng(20261112)
    mkt = {c: rng.standard_normal(N_DAYS) * (1.0 + (np.arange(N_DAYS) % 9 == 0) * 2.0) for c in CLOSE_H}
    frames, recs = [], []

    def add(iid, cal, **kw):
        frames.append(_frame(iid, CLOSE_H[cal], rng, mkt[cal], **{k: v for k, v in kw.items() if k != "econ"}))
        recs.append(_rec(iid, cal, econ=kw.get("econ")))

    for i in ("N0", "N1", "N2"):
        add(i, "XNYS")
    add("N3", "XNYS", drop=N3_GAP)
    add("N5", "XNYS", drop=(17, 44, 45, 46, 60))
    add("NA", "XNYS", econ="ECO")                       # economic alias pair
    add("NB", "XNYS", econ="ECO")
    add("NL", "XNYS", lag_h=3)                          # late publisher
    for i in ("I0", "I1", "I3", "I4"):
        add(i, "XIST")
    add("I2", "XIST", drop=(20, 21, 22, 50))
    for i in ("C0", "C1", "C2"):
        add(i, "24x7")
    add("UK", "XLON")                                   # a one-member market
    frames.append(_frame("SW", CLOSE_H["XNYS"], rng, mkt["XNYS"]))          # calendar changes in time
    recs.append(_rec("SW", "XIST", eff_to=int(T_SWITCH)))
    recs.append(_rec("SW", "XNYS", eff_from=T_SWITCH))
    frames.append(_frame("HN", 0, rng, np.zeros(24 * 20), bar_s=HOUR_S, n=24 * 20))   # hourly, same calendar
    recs.append(_rec("HN", "XNYS"))
    cfg = C.load_config(overrides=small_overrides() + list(extra))
    return build_world(pd.concat(frames, ignore_index=True), {"instruments": recs}, cfg, bar_seconds=DAY_S)


@pytest.fixture(scope="module")
def world():
    return _world()


def test_rotation_proxy_stats_are_causal_and_match_reference(world):
    """Sign transitions are observable peer momentum proxies, not identified money transfers."""
    stats = ("rotation_in", "rotation_out", "ret_accel", "lag1_coverage", "relative_strength")
    its = anchors(world.prepared, world.panel, T0_NS + 10 * DAY_NS,
                  T0_NS + 15 * DAY_NS, mode="event", event_max=2)
    assert its
    ref = xs_reference(world.prepared, its, stats=stats, rel_min_peers=MIN_PEERS)
    table = XsTable(world.prepared, DAY_S, np.unique([it[2] for it in its]), stats=stats)
    got = table.lookup(its, rel_min_peers=MIN_PEERS)
    assert_bits(ref, got)
    assert np.all((got[0][:, :2] >= 0.0) & (got[0][:, :2] <= 1.0))
    assert np.all(got[0][:, :2].sum(axis=1) <= 1.0 + 1e-6)
    assert np.isfinite(got[0]).all()
    assert np.any(got[0][:, 4] != 0.0)


@pytest.fixture(scope="module")
def items(world):
    """The sampler's own samples: every observed daily target bar at its availability time plus event-time as-ofs
    (other streams' availability times strictly inside the target's bar) -- asynchronous as-ofs inside one market."""
    it = anchors(world.prepared, world.panel, T0_NS, T0_NS + (N_DAYS + 5) * DAY_NS, mode="event", event_max=2)
    assert len(it) > 2000
    return it


def assert_bits(a, b):
    a, b = (x if isinstance(x, tuple) else (x,) for x in (a, b))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert x.tobytes() == y.tobytes()


def item_at(world, iid, day, extra_ns=0):
    """The sample of daily stream ``iid`` at the availability of its bar closing on ``day`` (+ ``extra_ns``)."""
    ps = world.prepared.streams[sid(iid)]
    ct = T0_NS + (day + 1) * DAY_NS + CLOSE_H[world.meta.as_of(iid, T0_NS).calendar_id] * H_NS
    k = int(np.flatnonzero(ps.close_time == ct)[0])
    asof = int(ps.available[k]) + int(extra_ns)
    assert k == np.searchsorted(ps.available, asof, side="right") - 1
    return (sid(iid), k, asof)


def bar_values(world, iid, day):
    ps = world.prepared.streams[sid(iid)]
    ct = T0_NS + (day + 1) * DAY_NS + CLOSE_H["XNYS"] * H_NS
    k = int(np.flatnonzero(ps.close_time == ct)[0])
    assert ps.obs[k]
    return np.array([float(ps.X[k, 0]) ** 2, float(ps.X[k, 11]), float(ps.X[k, 9]), float(ps.har_state[k, 0])])


def naive(prepared, items, *, values, ctx, fresh_bars=1.5, min_peers=MIN_PEERS, field="calendar_id"):
    """Independent direct computation: the peer set by its definition (group compared by VALUE), plain ``np.mean``."""
    meta = prepared.meta
    out = np.zeros((len(items), 4))
    n = np.zeros(len(items), dtype=np.int64)
    for b, (ts, _, asof) in enumerate(items):
        ps_i = prepared.streams[ts]
        inst_i = split_stream_id(ts)[0]
        m_i = meta.as_of(inst_i, asof)
        val = None if m_i is None else getattr(m_i, field)
        rows = []
        if val in values:
            for s in set(ctx):
                ps = prepared.streams[s]
                inst = split_stream_id(s)[0]
                m = meta.as_of(inst, asof)
                if (s == ts or ps.bar_seconds != ps_i.bar_seconds or meta.economic_id(inst) == meta.economic_id(inst_i)
                        or m is None or getattr(m, field) != val):
                    continue
                vis = np.flatnonzero(ps.available <= asof)
                if vis.size == 0 or not ps.obs[vis[-1]]:
                    continue
                if int(asof - ps.close_time[vis[-1]]) > int(round(fresh_bars * ps_i.bar_seconds * 1e9)):
                    continue
                j = vis[-1]
                rows.append([float(ps.X[j, 0]) ** 2, float(ps.X[j, 11]), float(ps.X[j, 9]), float(ps.har_state[j, 0])])
        n[b] = len(rows)
        if len(rows) >= min_peers:
            m = np.mean(np.array(rows), axis=0)
            out[b] = [np.log(np.clip(m[0], 1e-2, 1e2)), m[1], m[2], m[3]]
    return out, n


# --------------------------------------------------------------------------- reference == vectorised
def test_reference_equals_vectorised_bitwise(world, items):
    p = world.prepared
    ref = xs_reference(p, items, rel_min_peers=MIN_PEERS)
    stat, n = ref
    assert stat.dtype == np.float32 and stat.shape == (len(items), len(XS_STATS)) and n.dtype == np.int32
    assert_bits(ref, xs_batch(p, items, rel_min_peers=MIN_PEERS))
    asof = np.array([it[2] for it in items])
    full = XsTable(p, DAY_S, asof)
    assert_bits(ref, full.lookup(items, rel_min_peers=MIN_PEERS))
    assert full.n_offgrid == 0
    # a grid that holds only part of the as-of times: the other rows are aggregated on the fly, same bits
    part = XsTable(p, DAY_S, np.unique(asof)[::3])
    assert_bits(ref, part.lookup(items, rel_min_peers=MIN_PEERS))
    assert 0 < part.n_offgrid < len(items)
    assert_bits(ref, XsTable(p, DAY_S).lookup(items, rel_min_peers=MIN_PEERS))        # empty grid
    # the comparison is not vacuous: the gate is open and closed, N varies, values are not constant
    has = n >= MIN_PEERS
    assert has.sum() > 1000 and (~has).sum() > 50 and len(set(n.tolist())) >= 5
    assert (stat[~has] == 0).all() and np.isfinite(stat).all()
    assert all(np.unique(stat[has, s]).size > 100 for s in range(len(XS_STATS)))
    # asynchronous as-ofs exist inside one market (event anchors between the closes of the calendars)
    assert len({it[2] % DAY_NS for it in items if it[0] == sid("N0")}) >= 3


def test_reference_equals_vectorised_under_peer_dropout_and_subsets(world, items):
    p = world.prepared
    sub = items[::5]
    rng = np.random.default_rng(7)
    keep = rng.random((len(sub), len(xs.xs_universe(p)))) < 0.6
    ref = xs_reference(p, sub, rel_min_peers=MIN_PEERS, peer_keep=keep)
    assert_bits(ref, xs_batch(p, sub, rel_min_peers=MIN_PEERS, peer_keep=keep))
    base = xs_reference(p, sub, rel_min_peers=MIN_PEERS)
    assert (ref[1] <= base[1]).all() and (ref[1] < base[1]).any()
    assert_bits(base, xs_batch(p, sub, rel_min_peers=MIN_PEERS, peer_keep=np.ones_like(keep)))
    for stats in (("z2",), ("har1", "z2"), ("gk", "f9")):                              # any subset, any order
        r = xs_reference(p, sub, stats=stats, rel_min_peers=MIN_PEERS)
        assert_bits(r, xs_batch(p, sub, stats=stats, rel_min_peers=MIN_PEERS))
        cols = [XS_STATS.index(s) for s in stats]
        assert_bits(r[0], np.ascontiguousarray(base[0][:, cols]))
    for kw in (dict(rel_fresh_bars=0.5), dict(rel_fresh_bars=3.0, rel_min_peers=1), dict(rel_min_peers=6)):
        assert_bits(xs_reference(p, sub, **kw), xs_batch(p, sub, **kw))


def test_definition_against_independent_computation(world, items):
    p = world.prepared
    sub = items[::4]
    values = p.meta.vocab["calendar_id"]
    for fresh in (1.5, 0.5):
        stat, n = xs_batch(p, sub, rel_min_peers=MIN_PEERS, rel_fresh_bars=fresh)
        want, n_want = naive(p, sub, values=values, ctx=list(p.streams), fresh_bars=fresh)
        assert np.array_equal(n, n_want)
        np.testing.assert_allclose(stat, want, rtol=2e-6, atol=2e-6)
    assert (n_want >= MIN_PEERS).sum() > 100


# --------------------------------------------------------------------------- permutation / variable N
def test_context_permutation_and_duplicates_bit_equal(world, items):
    p = world.prepared
    sub = items[::7]
    ctx = sorted(p.streams)
    ref = xs_reference(p, sub, context_sids=ctx, rel_min_peers=MIN_PEERS)
    assert_bits(ref, xs_reference(p, sub, rel_min_peers=MIN_PEERS))                    # None = every prepared stream
    rng = np.random.default_rng(3)
    for _ in range(3):
        perm = [ctx[i] for i in rng.permutation(len(ctx))]
        assert_bits(ref, xs_reference(p, sub, context_sids=perm, rel_min_peers=MIN_PEERS))
        assert_bits(ref, xs_batch(p, sub, context_sids=perm + perm[:4], rel_min_peers=MIN_PEERS))
    # the order of the batch rows does not matter either (row-wise function)
    order = rng.permutation(len(sub))
    shuf = xs_batch(p, [sub[i] for i in order], rel_min_peers=MIN_PEERS)
    assert_bits((ref[0][order], ref[1][order]), shuf)


def test_peer_of_another_market_changes_nothing(world, items):
    p = world.prepared
    nyse = [sid(i) for i in ("N0", "N1", "N2", "N3", "N5", "NA", "NB", "NL")]
    other = [sid(i) for i in ("I0", "I1", "I2", "I3", "I4", "C0", "C1", "C2", "UK")] + [sid("HN", HOUR_S)]
    sub = [it for it in items if it[0] in nyse][::3]
    a = xs_batch(p, sub, context_sids=nyse, rel_min_peers=MIN_PEERS)
    assert_bits(a, xs_batch(p, sub, context_sids=nyse + other, rel_min_peers=MIN_PEERS))
    assert_bits(a, xs_reference(p, sub, context_sids=nyse + other, rel_min_peers=MIN_PEERS))
    assert (a[1] >= MIN_PEERS).sum() > 100


def test_same_market_peer_adds_its_own_bar(world):
    p = world.prepared
    base = [sid(i) for i in ("N0", "N1", "N2")]
    hits = z2_hits = 0
    for day in range(15, 60, 3):
        it = [item_at(world, "N0", day)]
        (s0, n0), (s1, n1) = (xs_batch(p, it, context_sids=c, rel_min_peers=1) for c in (base, base + [sid("N5")]))
        ps = p.streams[sid("N5")]
        has_bar = bool((ps.close_time == p.streams[sid("N0")].close_time[it[0][1]]).any())
        assert n0[0] == 2
        if not has_bar:                       # day 45: N5's last bar is two days old -> stale, nothing is added
            assert day == 45 and n1[0] == 2 and s1.tobytes() == s0.tobytes()
            continue
        assert n1[0] == 3
        hits += 1
        v = bar_values(world, "N5", day)                                   # the added peer's own bar, read directly
        lin0, lin1 = s0[0].astype(np.float64), s1[0].astype(np.float64)
        np.testing.assert_allclose(3 * lin1[1:] - 2 * lin0[1:], v[1:], rtol=0, atol=2e-5)
        m0, m1 = np.exp(lin0[0]), np.exp(lin1[0])                          # mean of f0^2 when inside the clip
        if 1.01e-2 < m0 < 0.99e2 and 1.01e-2 < m1 < 0.99e2:
            z2_hits += 1
            np.testing.assert_allclose(3 * m1 - 2 * m0, v[0], rtol=1e-4, atol=1e-4)
    assert hits >= 8 and z2_hits >= 8


def test_no_peers_and_below_min_peers_are_exact_zero(world, items):
    p = world.prepared
    sub = items[::9]
    stat, n = xs_batch(p, sub, context_sids=[], rel_min_peers=1)                       # context = []
    assert not stat.any() and not n.any()
    assert_bits((stat, n), xs_reference(p, sub, context_sids=[], rel_min_peers=1))
    # the target and its economic alias are not peers: N = 0
    it = [item_at(world, "NA", 30)]
    stat, n = xs_batch(p, it, context_sids=[sid("NA"), sid("NB")], rel_min_peers=1)
    assert n[0] == 0 and not stat.any()
    # a one-member market: N = 0 with the whole universe as context
    uk = [x for x in items if x[0] == sid("UK")]
    stat, n = xs_batch(p, uk, rel_min_peers=1)
    assert len(uk) > 20 and not n.any() and not stat.any()
    # N < min_peers: exactly 0, and the count is still reported
    s1, n1 = xs_batch(p, sub, rel_min_peers=1)
    s9, n9 = xs_batch(p, sub, rel_min_peers=100)
    assert np.array_equal(n1, n9) and n1.max() >= 5 and not s9.any()
    s4, n4 = xs_batch(p, sub, rel_min_peers=4)
    assert np.array_equal(n4, n1)
    assert not s4[n1 < 4].any() and s4[n1 >= 4].tobytes() == s1[n1 >= 4].tobytes() and (n1 >= 4).any() and (n1 < 4).any()
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="rel_min_peers"):
            xs_batch(p, sub, rel_min_peers=bad)


# --------------------------------------------------------------------------- causality
def _scramble_after(prepared, cut_ns, seed=5):
    """A copy of ``prepared`` whose bars with ``available > cut`` hold other values (features, states, observation)."""
    rng = np.random.default_rng(seed)
    streams = {}
    for s, ps in prepared.streams.items():
        fut = ps.available > cut_ns
        X, har, ss, obs = ps.X.copy(), ps.har_state.copy(), ps.scale_state.copy(), ps.obs.copy()
        X[fut] = rng.standard_normal((int(fut.sum()), X.shape[1])).astype(np.float32) * 3
        har[fut] = rng.standard_normal((int(fut.sum()), har.shape[1])).astype(np.float32)
        ss[fut] = rng.standard_normal(int(fut.sum())).astype(np.float32)
        obs[fut] = rng.random(int(fut.sum())) < 0.5
        streams[s] = dataclasses.replace(ps, X=X, har_state=har, scale_state=ss, obs=obs)
    return dataclasses.replace(prepared, streams=streams, _cache={})


def test_bars_available_after_asof_do_not_matter(world, items):
    p = world.prepared
    asof = np.array([it[2] for it in items])
    cut = int(np.sort(asof)[asof.size // 2])
    q = _scramble_after(p, cut)
    past = [it for it in items if it[2] <= cut][::3]
    fut = [it for it in items if it[2] > cut][::3]
    ref = xs_reference(p, past, rel_min_peers=MIN_PEERS)
    assert_bits(ref, xs_reference(q, past, rel_min_peers=MIN_PEERS))
    assert_bits(ref, xs_batch(q, past, rel_min_peers=MIN_PEERS))
    assert_bits(ref, XsTable(q, DAY_S, asof).lookup(past, rel_min_peers=MIN_PEERS))    # grid reaches beyond the cut
    # not vacuous: the scrambled bars do change the rows after the cut
    after_p, after_q = xs_batch(p, fut, rel_min_peers=1), xs_batch(q, fut, rel_min_peers=1)
    assert (after_p[0] != after_q[0]).any()
    # a row exactly at the cut whose peers publish at the cut reads them (available <= asof is inclusive)
    edge = [it for it in items if it[2] == cut]
    assert edge and xs_batch(p, edge, rel_min_peers=1)[1].max() >= 1


def test_late_publisher_is_absent_until_available(world):
    p = world.prepared
    ctx = [sid(i) for i in ("N0", "N1", "N2", "NL")]
    no_late = ctx[:3]
    day = 33
    at_close = [item_at(world, "N0", day)]                       # as-of = N0's close; NL's bar of the day comes 3 h later
    later = [item_at(world, "N0", day, extra_ns=3 * H_NS)]       # as-of = NL's availability; N0's last bar is the same
    assert later[0][1] == at_close[0][1]
    kw = dict(rel_min_peers=1, rel_fresh_bars=0.5)               # yesterday's bar is stale under this rule
    s_c, n_c = xs_batch(p, at_close, context_sids=ctx, **kw)
    assert n_c[0] == 2
    assert_bits((s_c, n_c), xs_batch(p, at_close, context_sids=no_late, **kw))         # NL: exactly absent
    one_ns_early = [item_at(world, "N0", day, extra_ns=3 * H_NS - 1)]
    assert xs_batch(p, one_ns_early, context_sids=ctx, **kw)[1][0] == 2
    s_l, n_l = xs_batch(p, later, context_sids=ctx, **kw)
    assert n_l[0] == 3
    s_2, n_2 = xs_batch(p, later, context_sids=no_late, **kw)
    assert n_2[0] == 2
    v = bar_values(world, "NL", day)
    np.testing.assert_allclose(3 * s_l[0, 1:].astype(np.float64) - 2 * s_2[0, 1:].astype(np.float64), v[1:], atol=2e-5)
    # default freshness (1.5 bars): at N0's close NL contributes YESTERDAY's bar, never today's
    s_d, n_d = xs_batch(p, at_close, context_sids=ctx, rel_min_peers=1)
    s_e, _ = xs_batch(p, at_close, context_sids=no_late, rel_min_peers=1)
    assert n_d[0] == 3
    vy = bar_values(world, "NL", day - 1)
    np.testing.assert_allclose(3 * s_d[0, 1:].astype(np.float64) - 2 * s_e[0, 1:].astype(np.float64), vy[1:], atol=2e-5)
    for a, b in ((at_close, ctx), (later, ctx)):
        assert_bits(xs_batch(p, a, context_sids=b, **kw), xs_reference(p, a, context_sids=b, **kw))


def test_stale_peers_are_excluded(world):
    p = world.prepared
    ctx = [sid(i) for i in ("N0", "N1", "N2", "N3")]             # N3 has no bar on days 30 and 31
    n_at = lambda day, fresh: int(xs_batch(p, [item_at(world, "N0", day)], context_sids=ctx, rel_min_peers=1,
                                           rel_fresh_bars=fresh)[1][0])
    assert n_at(29, 1.5) == 3                                    # N3's own bar of the day
    assert n_at(30, 1.5) == 3                                    # last bar one day old: inside 1.5 bars
    assert n_at(31, 1.5) == 2                                    # two days old: stale
    assert n_at(31, 2.5) == 3                                    # ... unless the rule allows it
    assert n_at(32, 1.5) == 3                                    # back
    assert n_at(30, 0.5) == 2 and n_at(31, 1.0) == 2 and n_at(31, 2.0) == 3            # the bound is inclusive
    it = [item_at(world, "N0", d) for d in (29, 30, 31, 32)]
    assert_bits(xs_batch(p, it, context_sids=ctx, rel_min_peers=1), xs_reference(p, it, context_sids=ctx, rel_min_peers=1))


def test_economic_alias_is_not_a_peer(world, items):
    p = world.prepared
    ctx = sorted(p.streams)
    na = [it for it in items if it[0] == sid("NA")]
    with_b = xs_batch(p, na, context_sids=ctx, rel_min_peers=1)
    without_b = xs_batch(p, na, context_sids=[s for s in ctx if s != sid("NB")], rel_min_peers=1)
    assert len(na) > 50 and with_b[1].max() >= 5
    assert_bits(with_b, without_b)
    # for another target both members of the pair are ordinary peers
    n0 = [it for it in items if it[0] == sid("N0")]
    a = xs_batch(p, n0, context_sids=ctx, rel_min_peers=1)[1]
    b = xs_batch(p, n0, context_sids=[s for s in ctx if s != sid("NB")], rel_min_peers=1)[1]
    assert (a - b == 1).all()


# --------------------------------------------------------------------------- group vocabulary
def test_group_codes_follow_values_under_a_reordered_vocabulary(world, items):
    p = world.prepared
    sub = items[::4]
    store_vals = p.meta.vocab["calendar_id"]
    assert store_vals == sorted(CLOSE_H)
    s0, n0, g0 = xs_batch(p, sub, rel_min_peers=MIN_PEERS, with_groups=True)
    rev = store_vals[::-1]
    for vocab in (rev, {**p.meta.vocab, "calendar_id": rev}):                # the value list or a whole vocabulary
        s1, n1, g1 = xs_batch(p, sub, rel_min_peers=MIN_PEERS, vocab=vocab, with_groups=True)
        assert_bits((s0, n0), (s1, n1))
        assert_bits((s0, n0), xs_reference(p, sub, rel_min_peers=MIN_PEERS, vocab=vocab))
        assert (g0 > 0).all() and (g1 > 0).all() and (g0 != g1).any()
        assert [store_vals[g - 1] for g in g0] == [rev[g - 1] for g in g1]   # the code names the same VALUE
    # the code is the as-of value: SW is XIST before the switch and XNYS after it
    sw = [it for it in sub if it[0] == sid("SW")]
    gs = XsTable(p, DAY_S).groups(sw)
    want = [store_vals.index("XNYS" if it[2] >= T_SWITCH else "XIST") + 1 for it in sw]
    assert gs.tolist() == want and len(set(want)) == 2
    # a vocabulary without a market: its targets are UNKNOWN (code 0, no peers, exact zero); the others do not change
    s2, n2, g2 = xs_batch(p, sub, rel_min_peers=MIN_PEERS, vocab=["XNYS", "ZZZZ"], with_groups=True)
    assert_bits((s2, n2), xs_reference(p, sub, rel_min_peers=MIN_PEERS, vocab=["XNYS", "ZZZZ"]))
    is_ny = np.array([store_vals[g - 1] == "XNYS" for g in g0])
    assert is_ny.any() and (~is_ny).any()
    assert (g2[is_ny] == 1).all() and (g2[~is_ny] == 0).all()
    assert not n2[~is_ny].any() and not s2[~is_ny].any()
    assert_bits((s2[is_ny], n2[is_ny]), (s0[is_ny], n0[is_ny]))
    with pytest.raises(ValueError, match="duplicate"):
        xs_batch(p, sub, vocab=["XNYS", "XNYS"])
    with pytest.raises(ValueError, match="group field"):
        xs_batch(p, sub, group_field="venue")
    assert xs.group_field("calendar") == "calendar_id" and xs.group_field("asset_class") == "asset_class"
    with pytest.raises(ValueError):
        xs.group_field("venue")
    # another category field as the group: one asset class = one market over all calendars
    sa, na_ = xs_batch(p, sub, group_field="asset_class", rel_min_peers=MIN_PEERS)
    assert_bits((sa, na_), xs_reference(p, sub, group_field="asset_class", rel_min_peers=MIN_PEERS))
    assert (na_ >= n0).all() and (na_ > n0).any()


def test_group_code_equals_the_samplers_calendar_code(world, items):
    """With the store's own vocabulary the target's group code is the batch's ``tgt_cat[:, 2]`` (calendar_id), and the
    table's universe is the sampler's context order -- the integration reads both from the batch it already builds."""
    p = world.prepared
    sub = items[::6]
    batch = build_batch(p, sub, world.panel, [0], [1], world.dcfg, exit_before_ns=None, with_labels=False,
                        need=frozenset())
    _, _, g = xs_batch(p, sub, context_sids=world.panel.context_streams, rel_min_peers=MIN_PEERS, with_groups=True)
    assert np.array_equal(g, batch["tgt_cat"][:, 2]) and batch["target_sid"] == [it[0] for it in sub]
    tab = XsTable(p, DAY_S, context_sids=world.panel.context_streams)
    assert tab.sids == sorted(set(world.panel.context_streams)) and batch["ctx_valid"].shape == (len(sub), len(tab.sids))
    assert tab.n_groups == len(p.meta.vocab["calendar_id"]) + 1
    # the sampler's economic exclusion marks exactly the streams the statistics treat as non-peers by identity
    keep = ~batch["econ_excl"]
    assert_bits(tab.lookup(sub, rel_min_peers=MIN_PEERS), tab.lookup(sub, rel_min_peers=MIN_PEERS, peer_keep=keep))


# --------------------------------------------------------------------------- sources / refusals
def test_missing_statistic_source_is_refused(world, items):
    sub = items[::25]
    plain = _world(extra=[]).prepared                                       # 9 feature columns, no HAR state
    for fn in (xs_reference, xs_batch):
        with pytest.raises(ValueError, match="extra_scale_features"):
            fn(plain, sub, stats=("gk",))
        with pytest.raises(ValueError, match="calendar_har"):
            fn(plain, sub, stats=("har1",))
        with pytest.raises(ValueError, match="statistics"):
            fn(plain, sub, stats=("z2", "nope"))
        with pytest.raises(ValueError, match="statistics"):
            fn(plain, sub, stats=())
    with pytest.raises(ValueError, match="extra_scale_features"):
        XsTable(plain, DAY_S, stats=XS_STATS)
    # z2 and f9 need neither key; f9 then comes from scale_state, the same number as X[:, 9]
    got = xs_batch(plain, sub, stats=("z2", "f9"), rel_min_peers=MIN_PEERS)
    assert_bits(got, xs_reference(plain, sub, stats=("z2", "f9"), rel_min_peers=MIN_PEERS))
    assert_bits(got, xs_batch(world.prepared, sub, stats=("z2", "f9"), rel_min_peers=MIN_PEERS))
    assert got[0].any()
    for ps in world.prepared.streams.values():
        assert ps.X[:, 9].tobytes() == ps.scale_state.tobytes()


def test_check_feature_config():
    base = C.load_config(overrides=small_overrides() + FEATURE_ON)
    xs.check_feature_config(FeatureConfig.from_config(base))
    plain = FeatureConfig.from_config(C.load_config(overrides=small_overrides()))
    xs.check_feature_config(plain, ("z2", "f9"))
    with pytest.raises(ValueError, match="extra_scale_features"):
        xs.check_feature_config(plain, ("gk",))
    with pytest.raises(ValueError, match="calendar_har"):
        xs.check_feature_config(plain, ("har1",))
    two_day = dataclasses.replace(FeatureConfig.from_config(base), har_halflife_days=(2.0, 7.0, 30.0))
    with pytest.raises(ValueError, match="1-day rung"):
        xs.check_feature_config(two_day)


def test_bad_items_and_arguments_are_refused(world, items):
    p = world.prepared
    ts, k, asof = items[100]
    for fn in (xs_reference, xs_batch):
        with pytest.raises(ValueError, match="last bar visible"):
            fn(p, [(ts, k - 1, asof)])
        with pytest.raises(ValueError, match="not in the prepared data"):
            fn(p, [("NOPE@86400.0", 3, asof)])
        with pytest.raises(ValueError, match="not in the prepared data"):
            fn(p, [items[100]], context_sids=["NOPE@86400.0"])
        with pytest.raises(ValueError, match="empty item list"):
            fn(p, [])
        with pytest.raises(ValueError, match="rel_fresh_bars"):
            fn(p, [items[100]], rel_fresh_bars=0.0)
        with pytest.raises(ValueError, match="peer_keep"):
            fn(p, [items[100]], peer_keep=np.ones((1, 3), dtype=bool))
    with pytest.raises(ValueError, match="bar_seconds"):
        XsTable(p, HOUR_S).lookup([items[100]])
    # an hourly target has its own (empty) market here: no daily stream is its peer
    hn = p.streams[sid("HN", HOUR_S)]
    kk = int(np.flatnonzero(hn.obs)[50])
    it = [(sid("HN", HOUR_S), kk, int(hn.available[kk]))]
    assert_bits(xs_batch(p, it, rel_min_peers=1), xs_reference(p, it, rel_min_peers=1))
    assert xs_batch(p, it, rel_min_peers=1)[1][0] == 0
    # a mixed batch (two bar sizes) is served per bar size
    mixed = [items[100], it[0], items[200]]
    assert_bits(xs_batch(p, mixed, rel_min_peers=1), xs_reference(p, mixed, rel_min_peers=1))


def test_prepare_is_untouched_by_the_statistics(world, items):
    """The statistics are read-only on the prepared data (the cached vocabulary view is the only thing added)."""
    p = prepare(world.store, world.fcfg)
    before = {s: (ps.X.tobytes(), ps.obs.tobytes(), ps.har_state.tobytes()) for s, ps in p.streams.items()}
    vocab = p.meta.vocab
    xs_batch(p, items[::50], vocab=vocab["calendar_id"][::-1])
    assert p.meta.vocab == vocab
    assert before == {s: (ps.X.tobytes(), ps.obs.tobytes(), ps.har_state.tobytes()) for s, ps in p.streams.items()}


def test_optional_signed_market_shock_statistics(world, items):
    """Opt-in market direction and downside; exact reference/table equality and no future visibility."""
    p = world.prepared
    names = ("ret", "downside")
    sub = items[::7]
    reference = xs_reference(p, sub, stats=names, rel_min_peers=MIN_PEERS)
    assert reference[0].shape == (len(sub), 2)
    assert_bits(reference, xs_batch(p, sub, stats=names, rel_min_peers=MIN_PEERS))
    assert_bits(reference, XsTable(p, DAY_S, np.array([it[2] for it in sub]), stats=names)
                .lookup(sub, rel_min_peers=MIN_PEERS))
    assert np.isfinite(reference[0]).all() and (reference[0][:, 1] >= 0).all()
    assert (reference[0][:, 0] < 0).any() and (reference[0][:, 0] > 0).any()
    assert (reference[0][:, 1] > 0).any()

    # Independent same-market mean, before and after a peer's 3-hour publication lag.
    context = [sid(i) for i in ("N0", "N1", "N2", "NL")]
    for extra, peers in ((0, ("N1", "N2")), (3 * H_NS, ("N1", "N2", "NL"))):
        it = item_at(world, "N0", 33, extra_ns=extra)
        got, n = xs_batch(p, [it], stats=names, context_sids=context, rel_min_peers=2, rel_fresh_bars=0.5)
        assert int(n[0]) == len(peers)
        returns = []
        for name in peers:
            ps = p.streams[sid(name)]
            last = np.searchsorted(ps.available, it[2], side="right") - 1
            returns.append(float(ps.X[last, 0]))
        expect = [sum(returns) / len(returns),
                  sum(min(r, 0.0) ** 2 for r in returns) / len(returns)]
        np.testing.assert_allclose(got[0], expect, rtol=2e-6, atol=2e-6)

    cut = int(np.median([it[2] for it in sub]))
    altered = _scramble_after(p, cut)
    past = [it for it in sub if it[2] <= cut]
    assert_bits(xs_batch(p, past, stats=names, rel_min_peers=MIN_PEERS),
                xs_batch(altered, past, stats=names, rel_min_peers=MIN_PEERS))
    for bad in (("ret", "ret"), ("downside", "nope")):
        with pytest.raises(ValueError, match="statistics"):
            xs_batch(p, sub[:1], stats=bad)


def test_shock_attention_weights_only_eligible_peers_at_their_cutoff(world):
    p = world.prepared
    stats = ("ret", "shock_attention", "relative_strength")
    context = [sid(name) for name in ("N0", "N1", "N2", "NL")]
    kwargs = dict(stats=stats, context_sids=context, rel_min_peers=2, rel_fresh_bars=0.5)
    early = item_at(world, "N0", 33)
    late = item_at(world, "N0", 33, extra_ns=3 * H_NS)
    for item, peers in ((early, ("N1", "N2")), (late, ("N1", "N2", "NL"))):
        values = []
        for name in peers:
            ps = p.streams[sid(name)]
            k = np.searchsorted(ps.available, item[2], side="right") - 1
            values.append(float(ps.X[k, 0]))
        weights = np.exp(np.tanh(np.abs(values)))
        own = p.streams[item[0]].X[item[1], 0]
        expected = [np.mean(values), np.average(values, weights=weights), np.mean(values) - own]
        features, count = xs_batch(p, [item], **kwargs)
        assert count[0] == len(peers)
        np.testing.assert_allclose(features[0], expected, atol=2e-7)
        assert_bits((features, count), xs_reference(p, [item], **kwargs))
        assert_bits((features, count), xs_batch(p, [item], **{**kwargs, "context_sids": context[::-1]}))

    table = XsTable(p, DAY_S, [early[2]], stats=stats, context_sids=context, rel_fresh_bars=0.5)
    assert_bits(table.lookup([late], rel_min_peers=2, peer_asof=[early[2]]), xs_batch(p, [early], **kwargs))
    zero, count = table.lookup([early], rel_min_peers=3)
    assert count[0] == 2 and not zero.any()
    with pytest.raises(ValueError, match="peer_asof"):
        table.lookup([early], rel_min_peers=2, peer_asof=[late[2]])

    # A target joins XNYS after the donor date. Keep its new market and current
    # return, while reading only that market's peers at the older cutoff.
    sw = p.streams[sid("SW")]
    real = (sw.sid, 42, int(sw.available[42]))
    donor = item_at(world, "N0", 38)
    assert p.meta.as_of("SW", donor[2]).calendar_id == "XIST"
    assert p.meta.as_of("SW", real[2]).calendar_id == "XNYS"
    shift_table = XsTable(p, DAY_S, stats=stats, context_sids=context[1:3], rel_fresh_bars=0.5)
    shifted, count = shift_table.lookup([real], rel_min_peers=2, peer_asof=[donor[2]])
    peers = [p.streams[s] for s in context[1:3]]
    returns = np.array([ps.X[np.searchsorted(ps.available, donor[2], side="right") - 1, 0] for ps in peers],
                       dtype=np.float64)
    assert count[0] == 2
    expected = [returns.mean(), np.average(returns, weights=np.exp(np.tanh(np.abs(returns)))),
                returns.mean() - sw.X[real[1], 0]]
    np.testing.assert_allclose(shifted[0], expected, atol=2e-7)

    cfg = C.load_config(overrides=small_overrides() + ['net.rel_stats=["ret","shock_attention"]'])
    assert cfg["net"]["rel_stats"] == ["ret", "shock_attention"]


def test_optional_peer_breadth_and_har_term_structure(world, items):
    """A peer-set's signed breadth and independently chosen configured HAR rungs are causal and permutation-invariant."""
    p = world.prepared
    names = ("breadth", "har_mid", "har_slow")
    sample = items[::9]
    ref = xs_reference(p, sample, stats=names, rel_min_peers=MIN_PEERS)
    assert_bits(ref, xs_batch(p, sample, stats=names, rel_min_peers=MIN_PEERS))
    table = XsTable(p, DAY_S, np.array([it[2] for it in sample]), stats=names)
    assert_bits(ref, table.lookup(sample, rel_min_peers=MIN_PEERS))
    stat, counts = ref
    assert np.isfinite(stat).all() and (np.abs(stat[:, 0]) <= 1).all()
    assert (stat[counts >= MIN_PEERS, 0] != 0).any()
    assert np.abs(stat[:, 1:]).max() > 0

    context = [sid(i) for i in ("N0", "N1", "N2", "NL")]
    for extra, peers in ((0, ("N1", "N2")), (3 * H_NS, ("N1", "N2", "NL"))):
        it = item_at(world, "N0", 33, extra_ns=extra)
        got, n = xs_batch(p, [it], stats=names, context_sids=context, rel_min_peers=2, rel_fresh_bars=0.5)
        assert n[0] == len(peers)
        values = []
        for name in peers:
            ps = p.streams[sid(name)]
            k = np.searchsorted(ps.available, it[2], side="right") - 1
            r = float(ps.X[k, 0])
            values.append([float((r > 0) - (r < 0)), float(ps.har_state[k, 1]), float(ps.har_state[k, 2])])
        np.testing.assert_allclose(got[0], np.mean(values, axis=0), rtol=2e-6, atol=2e-6)
    assert_bits(xs_batch(p, sample, stats=names, rel_min_peers=MIN_PEERS),
                xs_batch(p, sample, stats=names, context_sids=list(reversed(sorted(p.streams))),
                         rel_min_peers=MIN_PEERS))
    cut = sorted([it[2] for it in sample])[len(sample) // 2]
    changed = _scramble_after(p, cut)
    before = [it for it in sample if it[2] <= cut]
    assert_bits(xs_batch(p, before, stats=names, rel_min_peers=MIN_PEERS),
                xs_batch(changed, before, stats=names, rel_min_peers=MIN_PEERS))


def test_optional_har_rung_validation(world):
    enabled = FeatureConfig.from_config(C.load_config(overrides=small_overrides() + FEATURE_ON))
    for name in ("har_mid", "har_slow"):
        xs.check_feature_config(enabled, (name,))
    one = dataclasses.replace(enabled, har_halflife_days=(2.0,))
    with pytest.raises(ValueError, match="at least 2"):
        xs.check_feature_config(one, ("har_mid",))
    two = dataclasses.replace(enabled, har_halflife_days=(2.0, 7.0))
    with pytest.raises(ValueError, match="at least 3"):
        xs.check_feature_config(two, ("har_slow",))
    plain = FeatureConfig.from_config(C.load_config(overrides=small_overrides()))
    with pytest.raises(ValueError, match="calendar_har"):
        xs.check_feature_config(plain, ("har_mid",))


def test_optional_peer_lag_momentum_and_coverage_are_asof_safe(world, items):
    """Vectorised/reference parity, late publication, missing prior bar and no future influence."""
    p = world.prepared
    stats = ("ret_lag1", "lag1_coverage")
    sample = items[::13]
    ref = xs_reference(p, sample, stats=stats, rel_min_peers=MIN_PEERS)
    assert_bits(ref, xs_batch(p, sample, stats=stats, rel_min_peers=MIN_PEERS))
    tab = XsTable(p, DAY_S, np.array([t[2] for t in sample]), stats=stats)
    assert_bits(ref, tab.lookup(sample, rel_min_peers=MIN_PEERS))
    assert np.isfinite(ref[0]).all() and (ref[0][:, 1] >= 0).all() and (ref[0][:, 1] <= 1).all()
    assert bool((ref[0][:, 1] == 1).any()) and bool((ref[0][:, 0] != 0).any())

    context = [sid(x) for x in ("N0", "N1", "N2", "NL")]
    for lag_ns, peers in ((0, ("N1", "N2")), (3 * H_NS, ("N1", "N2", "NL"))):
        it = item_at(world, "N0", 33, extra_ns=lag_ns)
        got, n = xs_batch(p, [it], stats=stats, context_sids=context, rel_min_peers=2,
                          rel_fresh_bars=0.5)
        assert int(n[0]) == len(peers)
        lag = []
        for iid in peers:
            ps = p.streams[sid(iid)]
            k = np.searchsorted(ps.available, it[2], side="right") - 1
            usable = k > 0 and bool(ps.obs[k - 1]) and int(ps.available[k - 1]) <= int(ps.available[k])
            lag.append((float(ps.X[k - 1, 0]) if usable else 0.0, float(usable)))
        np.testing.assert_allclose(got[0], np.mean(lag, axis=0), rtol=2e-6, atol=2e-6)

    cut = sorted([t[2] for t in sample])[len(sample) // 2]
    changed = _scramble_after(p, cut)
    past = [t for t in sample if t[2] <= cut]
    assert_bits(xs_batch(p, past, stats=stats, rel_min_peers=MIN_PEERS),
                xs_batch(changed, past, stats=stats, rel_min_peers=MIN_PEERS))
    cfg = C.load_config(overrides=small_overrides() + [
        'net.rel_stats=["ret","ret_lag1","lag1_coverage"]'])
    assert cfg["net"]["rel_stats"] == ["ret", "ret_lag1", "lag1_coverage"]


def test_volume_price_proxy_with_real_causal_volume_features():
    """Compare reference, precomputed table and sampler with actual populated volumes."""
    rng = np.random.default_rng(29)
    market = rng.standard_normal(N_DAYS)
    frames, recs = [], []
    for j in range(4):
        f = _frame(f"V{j}", CLOSE_H["XNYS"], rng, market)
        f["volume"] = 1000.0 * (1.0 + (np.arange(len(f)) % 9)) * (1.0 + j * 0.1)
        frames.append(f)
        recs.append(_rec(f"V{j}", "XNYS"))
    cfg = C.load_config(overrides=small_overrides() + FEATURE_ON)
    w = build_world(pd.concat(frames, ignore_index=True), {"instruments": recs}, cfg, bar_seconds=DAY_S)
    items = anchors(w.prepared, w.panel, T0_NS + 20 * DAY_NS, T0_NS + 40 * DAY_NS,
                    mode="event", event_max=2)
    stats = ("pv_net", "pv_coverage", "relative_strength", "pv_relative", "pv_in", "pv_out")
    expected = xs_reference(w.prepared, items, stats=stats, rel_min_peers=2)
    actual = xs_batch(w.prepared, items, stats=stats, rel_min_peers=2)
    assert_bits(expected, actual)
    table = XsTable(w.prepared, DAY_S, np.unique([it[2] for it in items]), stats=stats)
    assert_bits(expected, table.lookup(items, rel_min_peers=2))
    assert np.any(np.abs(actual[0][:, 0]) > 1e-6)
    assert np.any(actual[0][:, 1] > 0.0)
    assert np.any(np.abs(actual[0][:, 3]) > 1e-6)
    assert np.all(actual[0][:, 4] >= 0.0)
    assert np.all(actual[0][:, 5] >= 0.0)
    np.testing.assert_allclose(actual[0][:, 4] - actual[0][:, 5], actual[0][:, 0],
                               rtol=1e-6, atol=2e-7)
    assert np.all((actual[0][:, 1] >= 0.0) & (actual[0][:, 1] <= 1.0))
    # With the same as-of and complete peers, relative pressure is zero-centered.
    # This is an arithmetic property, not evidence of actual conserved cash flows.
    t = int(w.prepared.streams[sid("V0")].available[30])
    equal_asof = [(sid(f"V{j}"), 30, t) for j in range(4)]
    rel_pv, counts = xs_batch(w.prepared, equal_asof, stats=("pv_relative",), rel_min_peers=2)
    assert np.all(counts == 3)
    np.testing.assert_allclose(float(rel_pv[:, 0].sum()), 0.0, atol=1e-6)
    # Changing bars not published yet must leave every at-asof signal unchanged.
    original = xs_batch(w.prepared, equal_asof, stats=("pv_net", "pv_relative"), rel_min_peers=2)
    for stream in w.prepared.streams.values():
        future = stream.available > t
        stream.X[future, 0] = -7.0
        stream.X[future, 4] = 7.0
    after = xs_batch(w.prepared, equal_asof, stats=("pv_net", "pv_relative"), rel_min_peers=2)
    assert_bits(original, after)




def test_volume_price_proxy_zero_if_volume_absent(world):
    items = anchors(world.prepared, world.panel, T0_NS + 10 * DAY_NS, T0_NS + 15 * DAY_NS,
                    mode="event", event_max=2)
    out, count = xs_batch(world.prepared, items, stats=("pv_net", "pv_coverage", "pv_relative", "pv_in", "pv_out"), rel_min_peers=2)
    assert np.array_equal(out, np.zeros_like(out))
    assert np.any(count >= 2)
