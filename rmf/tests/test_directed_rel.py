"""Native LATVORA REL opt-in directed lag discovery, causal time and ablation.

These are source-level tests against Prepared features of the SAME LATVORA net:
no standalone replacement forecasting model.
"""
from __future__ import annotations

import numpy as np
import pytest

from rmf.directed_rel import lead_edges, _partial_coefficient
from rmf.xs import XsTable, xs_reference
from test_xs_stats import _world, item_at, sid, DAY_S


def _planted():
    world = _world()
    rng = np.random.default_rng(405)
    driver = rng.standard_normal(70).astype(np.float32)
    noise = rng.standard_normal(70).astype(np.float32)
    # N0[t] directly drives N1[t+1]; N2 is an unrelated disturbance.
    target = np.zeros(70,dtype=np.float32)
    target[1:] = 0.9*driver[:-1] + 0.08*rng.standard_normal(69)
    for symbol, values in (("N0",driver),("N1",target),("N2",noise)):
        world.prepared.streams[sid(symbol)].X[:,0] = values
    return world


def test_partial_corr_removes_own_return_shortcut():
    rng=np.random.default_rng(123)
    own=rng.standard_normal(100)
    peer=own+0.01*rng.standard_normal(100)
    target=own+0.05*rng.standard_normal(100)
    # A mere correlation through target's own previous value is suppressed.
    assert abs(_partial_coefficient(own,peer,target)) < 0.2


def test_learned_directed_edge_recovers_driver_not_unrelated():
    w=_planted()
    anchor=item_at(w,"N1",55)
    edges=lead_edges(w.prepared,sid("N1"),anchor[2],
                     peer_sids=[sid(x) for x in ("N0","N1","N2")])
    assert edges, "planted direct influence was not discovered"
    assert edges[0]["source"] == sid("N0")
    assert edges[0]["target"] == sid("N1")
    assert edges[0]["beta"] > 0.4
    assert edges[0]["observations"] >= 24
    assert all(x["source"] != sid("N1") for x in edges)


def test_reference_table_and_batch_dropout_exact():
    w=_planted()
    items=[item_at(w,"N1",i) for i in range(20,58,3)]
    stats=("ret","lead1","lead1_strength","lead1_coverage")
    ctx=[sid("N0"),sid("N1"),sid("N2")]
    ref=xs_reference(w.prepared,items,stats=stats,context_sids=ctx,rel_min_peers=1)
    tab=XsTable(w.prepared,DAY_S,stats=stats,context_sids=ctx)
    got=tab.lookup(items,rel_min_peers=1)
    assert ref[0].dtype==np.float32
    np.testing.assert_array_equal(got[0],ref[0])
    np.testing.assert_array_equal(got[1],ref[1])
    assert np.any(got[0][:,1]!=0)
    assert np.all(np.isfinite(got[0]))
    keep=np.zeros((len(items),len(ctx)),dtype=bool)
    keep[:,0]=True
    masked=tab.lookup(items,peer_keep=keep,rel_min_peers=1)
    masked_ref=xs_reference(w.prepared,items,stats=stats,context_sids=ctx,
                            peer_keep=keep,rel_min_peers=1)
    np.testing.assert_array_equal(masked[0],masked_ref[0])
    np.testing.assert_array_equal(masked[1],masked_ref[1])
    # Source N0 dropout abolishes any directed contribution.
    keep[:,0]=False
    keep[:,2]=True
    removed=tab.lookup(items,peer_keep=keep,rel_min_peers=1)
    assert np.all(removed[0][:,1]==0)


def test_unpublished_future_is_strictly_invisible():
    w=_planted()
    item=item_at(w,"N1",52)
    kwargs=dict(peer_sids=[sid("N0"),sid("N1"),sid("N2")])
    original=lead_edges(w.prepared,sid("N1"),item[2],**kwargs)
    ref=XsTable(w.prepared,DAY_S,stats=("lead1","lead1_strength"),
                 context_sids=kwargs["peer_sids"])
    out=ref.lookup([item],rel_min_peers=1)
    # Both the target's unseen response and the peer's future motion are
    # modified by huge amounts. No edge or feature may change at old as-of.
    a=w.prepared.streams[sid("N1")].X
    b=w.prepared.streams[sid("N0")].X
    orig_a,orig_b=float(a[54,0]),float(b[54,0])
    try:
        a[54,0]=3333.
        b[54,0]=-4444.
        assert original==lead_edges(w.prepared,sid("N1"),item[2],**kwargs)
        assert np.array_equal(out[0],ref.lookup([item],rel_min_peers=1)[0])
    finally:
        a[54,0]=orig_a
        b[54,0]=orig_b


def test_shifted_peer_cutoff_cannot_reveal_future():
    w=_planted()
    item=item_at(w,"N1",55)
    universe=[sid(x) for x in ("N0","N1","N2")]
    table=XsTable(w.prepared,DAY_S,stats=("lead1","lead1_strength","lead1_coverage"),
                  context_sids=universe)
    regular=table.lookup([item],rel_min_peers=1)
    past=item_at(w,"N1",27)[2]
    shifted=table.lookup([item],rel_min_peers=1,peer_asof=np.array([past],dtype=np.int64))
    assert np.isfinite(shifted[0]).all()
    assert not np.array_equal(regular[0],shifted[0])
    with pytest.raises(ValueError):
        table.lookup([item],peer_asof=np.array([int(item[2])+1],dtype=np.int64))


def test_old_native_default_stats_unchanged():
    w=_planted()
    item=[item_at(w,"N1",51)]
    native=XsTable(w.prepared,DAY_S,context_sids=[sid("N0"),sid("N1"),sid("N2")])
    assert native.stats == ("z2","gk","f9","har1")
    stat,n=native.lookup(item,rel_min_peers=1)
    assert stat.shape==(1,4)
    assert np.all(np.isfinite(stat))
    assert n.tolist()==[2]


def test_two_day_lag_finds_the_correct_direction():
    w=_world()
    rng=np.random.default_rng(409)
    driver=rng.standard_normal(70).astype(np.float32)
    tgt=np.zeros(70,dtype=np.float32)
    tgt[2:]=0.9*driver[:-2]+0.05*rng.standard_normal(68)
    disturbance=rng.standard_normal(70).astype(np.float32)
    for n,v in (("N0",driver),("N1",tgt),("N2",disturbance)):
        w.prepared.streams[sid(n)].X[:,0]=v
    item=item_at(w,"N1",55)
    peers=[sid("N0"),sid("N1"),sid("N2")]
    two=lead_edges(w.prepared,sid("N1"),item[2],peer_sids=peers,lag=2)
    one=lead_edges(w.prepared,sid("N1"),item[2],peer_sids=peers,lag=1)
    assert two and two[0]["source"]==sid("N0")
    assert two[0]["lag_bars"]==2 and two[0]["beta"]>0.4
    assert all(edge["source"]!=sid("N0") for edge in one)
    stats=("lead1","lead2","lead2_strength","lead2_coverage")
    v,n=XsTable(w.prepared,DAY_S,stats=stats,context_sids=peers).lookup([item],rel_min_peers=1)
    assert n.tolist()==[2]
    assert v.shape==(1,4) and abs(v[0,1])>0.001
    ref=xs_reference(w.prepared,[item],stats=stats,context_sids=peers,rel_min_peers=1)
    np.testing.assert_array_equal(v,ref[0])
    with pytest.raises(ValueError,match="lag"):
        lead_edges(w.prepared,sid("N1"),item[2],peer_sids=peers,lag=3)


def test_unrelated_noise_does_not_create_frequent_stable_edges():
    """Two disjoint half windows must reject most accidental correlations."""
    w=_world()
    rng=np.random.default_rng(68081)
    universe=[sid("N0"),sid("N1"),sid("N2")]
    item=item_at(w,"N1",55)
    false_edges=0
    trials=60
    for _ in range(trials):
        for name in ("N0","N1","N2"):
            w.prepared.streams[sid(name)].X[:,0]=rng.standard_normal(70)
        false_edges+=len(lead_edges(w.prepared,sid("N1"),item[2],
                                   peer_sids=universe,lag=2))
    assert false_edges<=2, f"Too many random false positives: {false_edges}/{trials}"


def test_group_switch_cannot_reuse_stale_market_history():
    w=_world()
    # SW switches from XIST to XNYS at day40. At day45 its new market
    # has at most five historical days of peer/target group continuity.
    # No learned multi-week edge may be carried from the previous group.
    ps=w.prepared.streams[sid("SW")]
    item=(sid("SW"),45,int(ps.available[45]))
    edges=lead_edges(w.prepared,sid("SW"),item[2],
                     peer_sids=[sid(x) for x in ("SW","N0","N1","I0","I1")],
                     lag=2)
    assert edges==[]


def test_two_day_future_mutation_does_not_change_past_feature():
    w=_planted()
    item=item_at(w,"N1",52)
    peers=[sid(x) for x in ("N0","N1","N2")]
    tab=XsTable(w.prepared,DAY_S,stats=("lead2","lead2_strength"),
                context_sids=peers)
    baseline=tab.lookup([item],rel_min_peers=1)
    own=w.prepared.streams[sid("N1")].X
    driver=w.prepared.streams[sid("N0")].X
    old1,old2=own[55:,0].copy(),driver[55:,0].copy()
    try:
        own[55:,0]=2000
        driver[55:,0]=-1500
        result=tab.lookup([item],rel_min_peers=1)
        np.testing.assert_array_equal(baseline[0],result[0])
    finally:
        own[55:,0]=old1
        driver[55:,0]=old2


def test_directed_message_keeps_shrunken_edge_strength():
    """A weak learned edge must not be normalized into a unit-strength signal."""
    w=_world()
    rng=np.random.default_rng(49020)
    driver=rng.standard_normal(70).astype(np.float32)
    follower=np.zeros(70,dtype=np.float32)
    follower[2:]=0.9*driver[:-2]+0.02*rng.standard_normal(68)
    for name,values in (("N0",driver),("N1",follower),("N2",rng.standard_normal(70))):
        w.prepared.streams[sid(name)].X[:,0]=values
    item=item_at(w,"N1",57)
    peers=[sid("N0"),sid("N1"),sid("N2")]
    edges=lead_edges(w.prepared,sid("N1"),item[2],peer_sids=peers,lag=2)
    assert edges and edges[0]["source"]==sid("N0")
    tab=XsTable(w.prepared,DAY_S,stats=("lead2","lead2_strength","lead2_coverage"),
                context_sids=peers)
    values,counts=tab.lookup([item],rel_min_peers=1)
    expected=sum(edge["beta"]*edge["source_return"] for edge in edges)/len(edges)
    np.testing.assert_allclose(values[0,0],expected,rtol=1e-6,atol=1e-7)
    assert 0.1<edges[0]["beta"]<1.0
    assert abs(values[0,0]) < abs(edges[0]["source_return"])


def test_directed_columns_prefix_fallback_and_parallel_match_lead_edges(monkeypatch):
    """Prefix-sum engine, fallback path and ThreadPoolExecutor parallel path match scalar lead_edges."""
    import rmf.directed_rel as DR

    w = _world()
    # Inject strong planted correlations between XNYS streams to test sorting & lag1/lag2 together.
    rng = np.random.default_rng(7711)
    n0 = rng.standard_normal(70).astype(np.float32)
    n1 = np.zeros(70, dtype=np.float32)
    n1[1:] = 0.85 * n0[:-1] + 0.05 * rng.standard_normal(69)
    n2 = np.zeros(70, dtype=np.float32)
    n2[2:] = -0.8 * n0[:-2] + 0.05 * rng.standard_normal(68)
    w.prepared.streams[sid("N0")].X[:, 0] = n0
    w.prepared.streams[sid("N1")].X[:, 0] = n1
    w.prepared.streams[sid("N2")].X[:, 0] = n2

    peers = sorted(s for s in w.prepared.streams if abs(w.prepared.streams[s].bar_seconds - DAY_S) <= 1e-9)
    base_items = []
    for sym in ("N0", "N1", "N2", "N3", "N5", "NA", "NL", "I0", "SW"):
        ps = w.prepared.streams.get(sid(sym))
        if ps is None:
            continue
        for k in range(25, len(ps.available) - 1, 2):
            base_items.append((sid(sym), k, int(ps.available[k])))
    # Repeat rows, masks, asof shifts and true peer counts consistently past the 512-row parallel threshold.
    rep = (540 // len(base_items)) + 1
    items = base_items * rep
    stats = tuple(DR.STATS)
    n_base = len(base_items)
    keep_base = np.ones((n_base, len(peers)), dtype=bool)
    keep_base[::5, 0] = False
    asof_base = np.array([int(it[2]) for it in base_items], dtype=np.int64)
    asof_base[::7] -= 3_600 * 10 ** 9  # shift every 7th row back 1h (valid <= asof)

    tab = XsTable(w.prepared, DAY_S, stats=stats, context_sids=peers)
    tab_out, tab_cnt = tab.lookup(
        base_items, rel_min_peers=1, peer_keep=keep_base, peer_asof=asof_base
    )
    keep = np.tile(keep_base, (rep, 1))
    peer_asof = np.tile(asof_base, rep)
    counts = np.tile(tab_cnt, rep)

    monkeypatch.setenv("LATROVA_XS_THREADS", "3")
    fast_out = DR.directed_columns(
        w.prepared, items, peer_sids=peers, stats=stats, counts=counts, min_peers=1,
        peer_keep=keep, peer_asof=peer_asof,
    )
    # Force non-prefix fallback path (_compute_target_rows) and verify exact equality.
    monkeypatch.setattr(DR, "_compute_target_rows_prefix", DR._compute_target_rows)
    fallback_out = DR.directed_columns(
        w.prepared, items, peer_sids=peers, stats=stats, counts=counts, min_peers=1,
        peer_keep=keep, peer_asof=peer_asof,
    )
    np.testing.assert_array_equal(fast_out, fallback_out)
    np.testing.assert_array_equal(fast_out[:n_base], tab_out)
    assert np.any(fast_out[:, 0] != 0.0)
    assert (tab_cnt >= 0).all()


def test_directed_columns_handles_truncated_empty_peer_stream():
    """Peers truncated down to zero visible bars (e.g. post-split listings) never IndexError."""
    import dataclasses
    import rmf.directed_rel as DR

    w = _world()
    empty_sid = sid("N5")
    ps_empty = w.prepared.streams[empty_sid]
    empty_ps = dataclasses.replace(
        ps_empty,
        available=ps_empty.available[:0],
        close_time=ps_empty.close_time[:0],
        obs=ps_empty.obs[:0],
        X=ps_empty.X[:0],
        logc=ps_empty.logc[:0],
    )
    w.prepared.streams[empty_sid] = empty_ps
    peers = sorted(s for s in w.prepared.streams if abs(w.prepared.streams[s].bar_seconds - DAY_S) <= 1e-9)
    ps_t = w.prepared.streams[sid("N1")]
    items = [(sid("N1"), k, int(ps_t.available[k])) for k in range(30, 55, 2)]
    tab = XsTable(w.prepared, DAY_S, stats=tuple(DR.STATS), context_sids=peers)
    got_vals, got_cnt = tab.lookup(items, rel_min_peers=1)
    assert got_vals.shape == (len(items), len(DR.STATS)) and np.all(np.isfinite(got_vals))
    assert (got_cnt >= 1).all()

