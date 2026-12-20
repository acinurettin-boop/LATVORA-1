"""Forecast key (rmf/forecast_key.py, schema latvora-forecast-key/v1): the identity of the information a
forecast used.  CPU, synthetic data, tiny networks (the worlds of test_state / test_state_serving / test_api_pool).

Under test:
* the content identity of a stream is the same through every path: the store's arrays, a state built in one pass, in
  blocks, advanced in blocks / bar by bar (late and very late finer bars, the L26 intraday store, an L35 source), saved
  and loaded, and at an as-of inside the tail;
* the key of a forecast: the same visible information gives the same key (store path vs state path, chunked vs one batch,
  bars after the as-of present or not, the encoder artifact's prepare path); a revised bar, another finer-source binding,
  a revised finer bar the target bar reads, another peer set give another key; a bar that is not visible, a finer bar the
  target bar cannot read yet, a stream that is not in the context / not a peer leave it unchanged; a confidence level or a
  threshold (views of one distribution) does not change it; ``prepared=`` gives no key; ``forecast_id`` keeps its formula
  (and is the SAME for the revised bar -- the G9 defect the key closes);
* a state file written without the digests serves the same rows without a key;
* pool / bundle rows: the key over the contributing member keys; the ledger records a bundle row's members, their
  statuses and the disagreement next to the union mixture.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rmf import api
from rmf import forecast_key as FK
from rmf.api import Query, predict, predict_pool
from rmf.bundle import predict_bundle
from rmf.features import FeatureConfig, load_rv_store, prepare
from rmf.ids import MetaTable
from rmf.ledger import Ledger
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import T0_NS
from test_api_pool import ASOF as POOL_ASOF, DAY, HALF, ISSUED, w  # noqa: F401  (fixture)
from test_bundle import b  # noqa: F401  (fixture)
from test_relational_training import ASOF as REL_ASOF, DAY_NS, MIN_PEERS
from test_relational_training import sid as rel_sid
from test_state import H_NS, N_H, NAMES, NO_FINE, Q, _append, _cut, _fcfg, _state_at, models, world  # noqa: F401
from test_state_serving import _rel_cut, rel  # noqa: F401  (fixture)

CPU = api.resolve_device("cpu")


def _id(x) -> tuple:
    assert x is not None
    return int(x[0]), FK.hex2(x[1]), FK.hex2(x[2])


def _fc(art) -> FeatureConfig:
    return FeatureConfig(**api.load_members(art, CPU)[0].art.configs["feature"])


def _keys(preds) -> list:
    return [p.forecast.forecast_key for p in preds]


def _dicts(preds, drop=("data_version",)) -> str:
    return json.dumps([{k: v for k, v in p.to_dict(include_distribution=True).items() if k not in drop} for p in preds],
                      sort_keys=True)


def _scaled(df: pd.DataFrame, rows, factor: float) -> pd.DataFrame:
    """``df`` with the OHLC of ``rows`` (index labels) multiplied by ``factor`` (a revised bar; OHLC stays consistent)."""
    out = df.copy()
    out.loc[rows, ["open", "high", "low", "close"]] = out.loc[rows, ["open", "high", "low", "close"]] * factor
    return out


# ===================================================================================================== stream identity
@pytest.mark.parametrize("rv", [False, True])
def test_the_stream_identity_is_the_same_through_every_path(world, rv, tmp_path):
    fcfg = _fcfg(world, "close", rv=rv)
    store, fine = world["hourly"], world["fine"]
    idx = api._fine_index({Q: fine}, load_rv_store(fcfg.rv_store) if rv else None)
    tmax = world["tmax"]
    want = {s: _id(api.store_identity(store, s, tmax, idx)) for s in store.streams}
    # the finer digest is non-zero exactly where finer rows exist; the row counts are the stream lengths
    for s in store.streams:
        assert want[s][0] == store.data(s).n_rows
        assert (want[s][2] == "0" * 32) == (NO_FINE in s), s
    one = FeatureState.from_store(store, fcfg, sources={Q: fine}, tail_bars=64)
    blocks = FeatureState.from_store(store, fcfg, sources={Q: fine}, tail_bars=64, block_rows=97)
    t0 = T0_NS + 700 * H_NS
    inc = _state_at(world, fcfg, t0, tail_bars=64)
    rng = np.random.default_rng(5)
    edges = [t0]
    while edges[-1] < tmax:
        edges.append(edges[-1] + int(rng.choice([1, 1, 2, 7, 40])) * H_NS)
    for a, c in zip(edges[:-1], edges[1:]):
        _append(world, inc, a, c)
    last = FeatureState.from_store(Store.build(_cut(world["dfh"], -1, tmax - 30 * H_NS), world["meta"], name="h"),
                                   fcfg, sources={Q: Store.build(_cut(world["dff"], -1, tmax - 30 * H_NS), world["meta"],
                                                                 name="f")}, tail_bars=64)
    prev = tmax - 30 * H_NS
    times = np.unique(np.concatenate([world["dfh"]["available_at"].to_numpy(), world["dff"]["available_at"].to_numpy()]))
    for t in times[times > prev]:                             # every availability instant on its own
        _append(world, last, prev, int(t))
        prev = int(t)
    loaded = FeatureState.load(inc.save(tmp_path / f"inc_{rv}.npz"))
    for st in (one, blocks, inc, last, loaded):
        assert {s: _id(st.stream_identity(s)) for s in store.streams} == want
    # an as-of inside the tail: the store's identity at that as-of (the rows available then)
    for back in (1, 4, 29):
        a = inc.head_ns - back * H_NS + 7
        for st in (inc, loaded):
            assert {s: _id(st.stream_identity(s, a)) for s in store.streams} == \
                   {s: _id(api.store_identity(store, s, a, idx)) for s in store.streams}
    assert one.stream_identity("NOPE@3600.0")[0] == 0


def test_a_state_file_without_the_digests_serves_the_same_rows_without_a_key(world, models, tmp_path):
    art = models["pooled"]
    fcfg = _fc(art)
    asof = world["tmax"] - 3 * H_NS
    cut_h = Store.build(_cut(world["dfh"], -1, asof), world["meta"], name="h")
    cut_f = Store.build(_cut(world["dff"], -1, asof), world["meta"], name="f")
    st = FeatureState.from_store(cut_h, fcfg, sources={Q: cut_f}, tail_bars=64)
    path = st.save(tmp_path / "new.npz")
    # the file a state of release 1.0.0 wrote: no digest arrays, no dig_ok scalar
    with np.load(path, allow_pickle=False) as z:
        packed = {k: z[k] for k in z.files}
    header = json.loads(bytes(packed["__header__"]).decode("utf-8"))
    for ent in header["streams"]:
        ent["scalars"].pop("dig_ok")
    drop = {"tail.dig", "tail.src_dig", "dig_total", "src_total"}
    old = {k: v for k, v in packed.items() if k.split("#")[0] not in drop
           and not k.split("#")[0].endswith((".dg_ct", ".dg_av", ".dg_h"))}
    assert len(old) < len(packed)
    old["__header__"] = np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    with open(tmp_path / "old.npz", "wb") as fh:
        np.savez(fh, **old)
    back = FeatureState.load(tmp_path / "old.npz")
    assert back.stream_identity(f"{NAMES[0]}@3600.0") is None
    targets = [f"{n}@3600.0" for n in NAMES]
    kw = dict(asof=asof, queries=[Query(0, 1), Query(1, 1)], device="cpu", issued_at=asof)
    ref = predict(art, None, targets, None, state=st, **kw)
    got = predict(art, None, targets, None, state=back, **kw)
    assert all(k is not None for k, p in zip(_keys(ref), ref) if p.status == "OK") and set(_keys(got)) == {None}
    assert _dicts(got, drop=("forecast_key",)) == _dicts(ref, drop=("forecast_key",))
    # saved again by 1.1 code: still no key (the digests cannot be recovered from the tail)
    again = FeatureState.load(back.save(tmp_path / "again.npz"))
    assert again.stream_identity(f"{NAMES[0]}@3600.0") is None


# ===================================================================================================== the key of a forecast
def test_the_key_follows_the_information_the_forecast_used(world, models):
    art = models["pooled"]
    fcfg = _fc(art)
    dfh, dff, meta = world["dfh"], world["dff"], world["meta"]

    def finer_after(t):
        """Finer bars of the first instrument that close after its last visible hourly bar and are visible at ``t``."""
        h0 = dfh[(dfh["instrument_id"] == NAMES[0]) & (dfh["available_at"] <= t)]
        f0 = dff[dff["instrument_id"] == NAMES[0]]
        return int(((f0["bar_close"] > int(h0["bar_close"].iloc[-1])) & (f0["available_at"] <= t)).sum())

    # 50 minutes after an hourly close, at a time when some finer bars after that close are already available
    asof = next(t for t in (T0_NS + (N_H - j) * H_NS + 50 * 60 * 10**9 for j in range(6, 60)) if finer_after(t))
    cut_h, cut_f = Store.build(_cut(dfh, -1, asof), meta, name="h"), Store.build(_cut(dff, -1, asof), meta, name="f")
    targets = [f"{n}@3600.0" for n in NAMES]
    qs = [Query(0, 1), Query(0, 1, threshold_bps=25.0, confidence=0.5), Query(1, 1), Query(0, 4)]
    # The assertions compare distributions bit for bit across CPU chunk sizes.
    kw = dict(asof=asof, queries=qs, device="cpu", issued_at=asof, stable_cpu=True)
    base = predict(art, cut_h, targets, None, sources={Q: cut_f}, **kw)
    ok = [p for p in base if p.status == "OK"]
    assert len(ok) == len(base) == 20
    model_id = api.ensemble_model_id(api.load_members(art, CPU))
    for p in base:
        f = p.forecast
        assert f.forecast_id == api.forecast_id(model_id, "", f.target_stream, asof, f.d, f.h)    # the pilot formula
        assert FK.is_key(f.forecast_key) and f.forecast_key.endswith(f":{f.d}:{f.h}")
        assert p.to_dict()["forecast_key"] == f.forecast_key
    # a confidence level / a threshold are views of ONE distribution: the same key; another cell: another key
    for t in range(len(targets)):
        r = base[t * len(qs):(t + 1) * len(qs)]
        assert r[0].forecast.forecast_key == r[1].forecast.forecast_key and r[0].forecast.weights == r[1].forecast.weights
        assert r[0].numbers != r[1].numbers
    assert len(set(_keys(base))) == len(targets) * 3
    # the same visible information through the state (one pass; built earlier and advanced bar by bar), chunked
    st = FeatureState.from_store(cut_h, fcfg, sources={Q: cut_f}, tail_bars=64)
    old = _state_at(world, fcfg, asof - 100 * H_NS, tail_bars=64)
    for a in range(100):
        _append(world, old, asof - (100 - a) * H_NS, asof - (99 - a) * H_NS)
    for s in (st, old):
        for chunk in (1, 2, None):
            got = predict(art, None, targets, None, state=s, target_chunk=chunk, **kw)
            assert _keys(got) == _keys(base) and _dicts(got) == _dicts(base)
    # bars after the as-of (the whole stores): not visible, the same rows and keys
    assert _dicts(predict(art, world["hourly"], targets, None, sources={Q: world["fine"]}, **kw)) == _dicts(base)
    # an unrelated stream (another instrument; a SELF network reads no other stream): the keys stay
    extra = dfh[dfh["instrument_id"] == NAMES[1]].assign(instrument_id="SYN:I9:USD")
    meta9 = type(meta).from_dict({"instruments": [r for r in meta.to_records()] +
                                  [{**meta.to_records()[0], "instrument_id": "SYN:I9:USD", "economic_id": "SYN:I9:USD"}]})
    with_extra = Store.build(_cut(pd.concat([dfh, extra], ignore_index=True), -1, asof), meta9, name="h9")
    assert _keys(predict(art, with_extra, targets, None, sources={Q: cut_f}, **kw)) == _keys(base)

    sid0 = targets[0]
    vis_h = (dfh["instrument_id"] == NAMES[0]) & (dfh["available_at"] <= asof)
    k_row = dfh.index[vis_h][-1]                                 # the target's last visible bar
    ct_k, av_k = int(dfh.loc[k_row, "bar_close"]), int(dfh.loc[k_row, "available_at"])

    def run(h_df=dfh, f_df=dff, sources=True):
        sh = Store.build(_cut(h_df, -1, asof), meta, name="h'")
        src = {Q: Store.build(_cut(f_df, -1, asof), meta, name="f'")} if sources else None
        return predict(art, sh, targets, None, sources=src, **kw)

    def per_target(preds):
        return [_keys(preds)[t * len(qs):(t + 1) * len(qs)] for t in range(len(targets))]

    pb = per_target(base)
    # (1) a revised bar of the target: another distribution, the SAME forecast_id (G9), another key; others unchanged
    rev = run(h_df=_scaled(dfh, [dfh.index[vis_h][-3]], 1.01))
    pr = per_target(rev)
    assert all(a != c for a, c in zip(pr[0], pb[0])) and pr[1:] == pb[1:]
    assert [p.forecast.forecast_id for p in rev] == [p.forecast.forecast_id for p in base]
    assert rev[0].forecast.weights != base[0].forecast.weights or rev[0].forecast.scale != base[0].forecast.scale
    # (2) a revised finer bar the target's last bar reads: another key; one it cannot read yet (closes after it): same
    fin = (dff["instrument_id"] == NAMES[0])
    read = dff.index[fin & (dff["bar_close"] <= ct_k) & (dff["available_at"] <= av_k)][-1]
    after = dff.index[fin & (dff["bar_close"] > ct_k) & (dff["available_at"] <= asof)]
    assert len(after) >= 1
    pr = per_target(run(f_df=_scaled(dff, [read], 1.02)))
    assert all(a != c for a, c in zip(pr[0], pb[0])) and pr[1:] == pb[1:]
    assert _dicts(run(f_df=_scaled(dff, list(after), 1.02))) == _dicts(base)
    # (3) another finer-source binding: none bound (SOURCE_MISSING, the no-source rows) -> every key changes, except
    # the instrument that has no finer stream at all (its rows and its information are the same either way)
    bare = run(sources=False)
    assert all(api.SOURCE_MISSING in p.warnings for p in bare)
    for p, a, c in zip(bare, _keys(bare), _keys(base)):
        same = NO_FINE in p.forecast.target_stream
        assert (a == c) == same
        if same:
            assert p.forecast.weights == base[_keys(base).index(c)].forecast.weights
    # (4) prepared features: the bars are not seen, no key
    pre = predict(art, None, targets, None, prepared=prepare(cut_h, fcfg, sources={Q: cut_f}), **kw)
    assert set(_keys(pre)) == {None} and _dicts(pre, drop=("data_version", "forecast_key")) == \
        _dicts(base, drop=("data_version", "forecast_key"))


def test_the_encoder_artifact_prepare_path_gives_the_state_path_key(world, models):
    art = models["encoder"]
    asof = world["tmax"] - 3 * H_NS
    cut_h = Store.build(_cut(world["dfh"], -1, asof), world["meta"], name="h")
    targets = [f"{n}@3600.0" for n in NAMES]
    kw = dict(asof=asof, queries=[Query(0, 1), Query(0, 4)], device="cpu", issued_at=asof)
    cold = predict(art, cut_h, targets, None, **kw)                # prepare path (an encoder reads windows)
    warm = predict(art, None, targets, None, state=FeatureState.from_store(cut_h, _fc(art), tail_bars=48), **kw)
    assert sum(p.status == "OK" for p in cold) >= 6
    assert _keys(warm) == _keys(cold) and all(FK.is_key(k) for k, p in zip(_keys(cold), cold) if p.status == "OK")
    # the encoder reads the context: a revised bar of ANOTHER stream (a valid context column) changes the key
    dfh = world["dfh"]
    other = dfh.index[(dfh["instrument_id"] == NAMES[2]) & (dfh["available_at"] <= asof)][-2]
    rev = predict(art, Store.build(_cut(_scaled(dfh, [other], 1.01), -1, asof), world["meta"], name="h2"), targets,
                  None, **kw)
    assert all(a != c for a, c, p in zip(_keys(rev), _keys(cold), cold) if p.status == "OK")
    # ... and with no context only the revised stream's own keys change (no other stream is read)
    none = predict(art, cut_h, targets, [], **kw)
    k0 = _keys(none)
    k1 = _keys(predict(art, Store.build(_cut(_scaled(dfh, [other], 1.01), -1, asof), world["meta"], name="h3"),
                       targets, [], **kw))
    assert sum(p.status == "OK" for p in none) >= 6
    for t, sid in enumerate(targets):
        for a, c in zip(k1[2 * t:2 * t + 2], k0[2 * t:2 * t + 2]):
            assert (a == c) == (NAMES[2] not in sid) or a is None


def test_context_metadata_changes_the_key_at_its_publication(world, models, tmp_path):
    art = models["encoder"]
    asof = world["tmax"] - 3 * H_NS
    target, peer = (f"{iid}@3600.0" for iid in NAMES[:2])
    meta = world["meta"]
    records = meta.to_records()
    original = next(r for r in records if r["instrument_id"] == NAMES[1])
    revision = {**original, "revision_id": original["revision_id"] + 1,
                "available_at_ns": asof, "quote_currency": "UNRECOGNIZED"}
    updated = MetaTable.from_records([*records, revision], vocab=meta.vocab)
    bars = _cut(world["dfh"], -1, asof)
    base_store = Store.build(bars, meta, name="original")
    next_store = Store.build(bars, updated, name="revised")

    def query(store, when, context, **extra):
        return predict(art, store, [target], context, asof=when, issued_at=when,
                       queries=[Query(0, 1)], device="cpu", **extra)

    assert _dicts(query(base_store, asof - 1, [peer])) == _dicts(query(next_store, asof - 1, [peer]))
    before = query(base_store, asof, [peer])[0]
    after = query(next_store, asof, [peer])[0]
    assert before.status == after.status == "OK"
    assert before.forecast.n_context_pooled == after.forecast.n_context_pooled == 1
    assert before.forecast.forecast_id == after.forecast.forecast_id
    assert before.forecast.forecast_key != after.forecast.forecast_key
    assert (before.forecast.weights, before.forecast.loc, before.forecast.scale) != (
        after.forecast.weights, after.forecast.loc, after.forecast.scale)
    assert _dicts(query(base_store, asof, [])) == _dicts(query(next_store, asof, []))
    warm = FeatureState.from_store(next_store, _fc(art), tail_bars=64)
    assert _keys(query(None, asof, [peer], state=warm)) == _keys([after])
    with Ledger(tmp_path / "peer-meta.sqlite", clock=lambda: asof) as ledger:
        refs = [ledger.issue(p) for p in (before, after)]
        assert set(ledger.pending()) == set(refs) and len(set(refs)) == 2


@pytest.mark.parametrize("kind", ["pooled", "encoder"])
def test_bar_revision_is_never_used_first_release_vintage(world, models, tmp_path, kind):
    art = models[kind]
    asof = world["tmax"] - 3 * H_NS
    target, peer = NAMES[:2]
    revised = target if kind == "pooled" else peer
    context = [] if kind == "pooled" else [f"{peer}@3600.0"]
    frame = world["dfh"].assign(revision_id=0, received_at=world["dfh"]["available_at"])
    visible = frame.index[(frame["instrument_id"] == revised) & (frame["available_at"] <= asof)]
    earlier = visible[-1] if kind == "pooled" else visible[-5]
    original = _scaled(frame, [earlier], 1.07)
    correction = original.loc[[earlier]].assign(available_at=asof, received_at=asof, revision_id=1)
    future = _scaled(correction, [earlier], 1.09).assign(
        available_at=asof + 1, received_at=asof + 1, revision_id=2)
    meta = world["meta"]
    original_store = Store.build(frame, meta, name="original")
    revised_store = Store.build(pd.concat([frame, correction, future], ignore_index=True), meta, name="revised")
    manual = Store.build(original, meta, name="current-vintage-on-original-clock")
    disk = revised_store.save(tmp_path / "revised-store")
    sources = {Q: world["fine"]} if kind == "pooled" else None

    def query(store, when, **extra):
        return predict(art, store, [f"{target}@3600.0"], context, asof=when, issued_at=when,
                       queries=[Query(0, 1)], device="cpu", stable_cpu=True, sources=sources, **extra)

    old = query(original_store, asof - 1)
    assert old[0].status == "OK"
    assert _dicts(query(revised_store, asof - 1)) == _dicts(query(disk, asof - 1)) == _dicts(old)
    # first-release vintage (1.36.1): a published correction is never used -- a cold request equals the warm state and
    # the training features, which read the first release of every bar
    before, after = query(original_store, asof), query(revised_store, asof)
    assert after[0].status == "OK" and _keys(before) == _keys(after)
    assert before[0].forecast.forecast_id == after[0].forecast.forecast_id
    assert before[0].numbers == after[0].numbers
    assert after[0].forecast.reference_price == before[0].forecast.reference_price
    assert _dicts(after) == _dicts(query(disk, asof)) == _dicts(before)
    assert _dicts(query(revised_store, asof + 1)) == _dicts(query(disk, asof + 1)) == _dicts(query(original_store, asof + 1))


# ===================================================================================================== REL: the peer set
def test_shared_artifact_in_training_mode_cannot_issue_stochastic_forecasts(rel):
    import torch
    mem = api.load_members(rel["art"], CPU)[0]
    for layer in (mem.net, next(iter(mem.net.children()))):
        layer.train()
        rng = torch.get_rng_state().clone()
        with pytest.raises(api.ApiError, match="eval"):
            api.load_members(mem, CPU)
        assert layer.training and torch.equal(torch.get_rng_state(), rng)
        mem.net.eval()
    assert api.load_members(mem, CPU) == [mem]
    with pytest.raises(api.ApiError, match="device"):
        api.load_members(mem, torch.device("meta"))


def test_frozen_peer_identity_and_explicit_no_context(rel):
    art, t = rel["art"], REL_ASOF
    mem = api.load_members(art, CPU)[0]
    peers = [rel_sid(f"XA{i}") for i in range(6)]
    mem.art.configs["data"].update(xs_target_peers_only=True, xs_peer_universe=peers)
    cut = _rel_cut(rel, -1, t)
    kw = dict(asof=t, queries=[Query(0, 1)], device="cpu", issued_at=t)
    target, subset = peers[:1], peers[1:2]
    base = predict(mem, cut, target, None, **kw)
    assert base[0].status == "OK" and base[0].forecast.n_context_pooled == 5
    st = FeatureState.from_store(cut, _fc(art), tail_bars=64)
    for got in (predict(mem, cut, target, subset, **kw),
                predict(mem, None, target, subset, state=st, **kw)):
        assert _keys(got) == _keys(base)
        assert got[0].numbers == base[0].numbers
    for iid, affects in (("XA3", True), ("XA7", False)):
        df = rel["bars"]
        rows = df.index[(df["instrument_id"] == iid) & (df["available_at"] <= t)][-1:]
        revised = _scaled(df, list(rows), 1.03)
        store = Store.build(revised[revised["available_at"] <= t], rel["meta"], name="rev")
        got = predict(mem, store, target, subset, **kw)
        assert (_keys(got) != _keys(base)) is affects
    none = predict(mem, cut, target, [], **kw)
    assert "NO_CONTEXT" in none[0].warnings and _keys(none) != _keys(base)
    assert none[0].numbers == predict(art, cut, target, [], **kw)[0].numbers


def test_future_only_frozen_peer_is_absent_at_issue_across_inputs(rel):
    art, t = rel["art"], REL_ASOF
    mem = api.load_members(art, CPU)[0]
    peers = [rel_sid(f"XA{i}") for i in range(6)]
    mem.art.configs["data"].update(xs_target_peers_only=True, xs_peer_universe=peers)
    df = rel["bars"]
    mask = (df.available_at <= t + DAY_NS) & ((df.instrument_id != "XA5") | (df.available_at > t))
    store = Store.build(df[mask], rel["meta"], name="late")
    state = FeatureState.from_store(store, _fc(art), tail_bars=128)
    prep = prepare(store, _fc(art))
    kw = dict(asof=t, queries=[Query(0, 1)], device="cpu", issued_at=t)
    for src, extra in ((store, {}), (None, {"state": state}), (None, {"prepared": prep})):
        with pytest.raises(api.ApiError, match="frozen peer universe.*XA5"):
            predict(mem, src, peers[:1], peers[1:2], **kw, **extra)
        no_ctx = predict(mem, src, peers[:1], [], **kw, **extra)[0]
        assert no_ctx.status == "OK" and "NO_CONTEXT" in no_ctx.warnings
        unknown = predict(mem, src, peers[-1:], [], **kw, **extra)[0]
        assert unknown.status == "UNKNOWN_TARGET" and unknown.forecast.currency == "UNKNOWN"
        assert np.isnan(unknown.forecast.horizon_nominal_seconds)


def test_a_relational_key_follows_the_peer_set_not_other_markets(rel):
    art = rel["art"]
    t = REL_ASOF
    df = rel["bars"]
    targets = [rel_sid("XA0"), rel_sid("XB0")]
    kw = dict(asof=t, queries=[Query(0, 1)], device="cpu", issued_at=t)
    cut = _rel_cut(rel, -1, t)
    base = predict(art, cut, targets, None, **kw)
    assert all(p.status == "OK" and p.forecast.selection_method == "xs_market" and p.forecast.n_context_pooled >= MIN_PEERS
               for p in base)
    kb = _keys(base)
    warm = predict(art, None, targets, None, state=FeatureState.from_store(cut, _fc(art), tail_bars=64), **kw)
    assert _keys(warm) == kb

    def revised(iid):
        rows = df.index[(df["instrument_id"] == iid) & (df["available_at"] <= t)][-1:]
        d2 = _scaled(df, list(rows), 1.03)
        return Store.build(d2[d2["available_at"] <= t], rel["meta"], name="rev")

    # a bar of a market-B peer: XB0's peer set changed, XA0's did not (another market is not a peer)
    k = _keys(predict(art, revised("XB3"), targets, None, **kw))
    assert k[0] == kb[0] and k[1] != kb[1]
    # the context restricted to market A: XA0 has the same peers (same key); XB0 has none (another key, NO_CONTEXT)
    ctx_a = [s for s in cut.streams if s.startswith("XA")]
    got = predict(art, cut, targets, ctx_a, **kw)
    assert _keys(got)[0] == kb[0] and _keys(got)[1] != kb[1] and "NO_CONTEXT" in got[1].warnings
    # one market-A peer less: another peer set, another key
    assert _keys(predict(art, cut, targets, ctx_a[:-2], **kw))[0] != kb[0]
    # no context: no peers
    assert all(a != c for a, c in zip(_keys(predict(art, cut, targets, [], **kw)), kb))


# ===================================================================================================== pool, bundle, ledger
def test_ensemble_and_pool_identity_ignore_input_order(w, tmp_path):
    kw = dict(asof=POOL_ASOF, device="cpu", issued_at=ISSUED)
    args = (w.day, ["ASY00@86400.0"], None)
    a = predict(w.d_arts, *args, queries=[Query(0, 1)], **kw)[0]
    b = predict(w.d_arts[::-1], *args, queries=[Query(0, 1)], **kw)[0]
    assert a.forecast == b.forecast and a.numbers == b.numbers and a.forecast.forecast_key
    with Ledger(tmp_path / "ensemble.sqlite", clock=lambda: a.forecast.issued_at) as led:
        assert led.issue(a) == led.issue(b)
        assert len(led.pending()) == 1
    pools = [predict_pool(groups, ["ASY00"], horizon_seconds=[DAY], **kw)[0]
             for groups in (w.groups, w.groups[::-1])]
    a, b = pools
    assert len(a.contributors) == 2
    assert a.fields["forecast_key"] == b.fields["forecast_key"]
    assert (a.weights, a.loc, a.scale, a.numbers) == (b.weights, b.loc, b.scale, b.numbers)


def test_pool_and_bundle_keys_and_the_bundle_record_in_the_ledger(w, b, tmp_path):  # noqa: F811
    targets = ["ASY00", "ASY01", "NOPE"]
    hs = [HALF, DAY, 3 * DAY]
    kw = dict(asof=POOL_ASOF, horizon_seconds=hs, device="cpu", issued_at=ISSUED)
    rows = predict_pool([(w.d_arts, w.day), (w.h_art, w.half)], targets, **kw)
    n2 = 0
    for p in rows:
        key = p.fields["forecast_key"]
        if p.status != "OK":
            assert key is None
            continue
        mk = [g.prediction.forecast.forecast_key for g in p.contributors]
        assert all(FK.is_key(x) for x in mk)
        if len(mk) == 1:
            assert key == mk[0]                                    # one contributor: that member's row and key
        else:
            n2 += 1
            assert key == FK.pool_key("pool", api.POOL_RULE, mk, 0.0, p.horizon_seconds)
            assert key == FK.pool_key("pool", api.POOL_RULE, mk[::-1], 0.0, p.horizon_seconds)   # group order: same
        assert p.to_dict()["forecast_key"] == key
        assert [g["forecast_key"] for g in p.to_dict()["pool_groups"]] == \
               [g.prediction.forecast.forecast_key if g.prediction is not None else None for g in p.groups]
    assert n2 >= 2
    # the bundle: its own key (bundle id + member keys); the ledger stores members, statuses and the disagreement
    got = predict_bundle(b.both, {DAY: w.day, HALF: w.half}, targets, **kw)
    with Ledger(tmp_path / "l.sqlite") as led:
        n_dis = 0
        for p in got:
            if p.status != "OK":
                assert p.to_forecast().forecast_key is None and p.fields["forecast_key"] is None
                continue
            rec = p.to_forecast()
            assert FK.is_key(rec.forecast_key) and rec.forecast_key != p.pool_model_id
            mk = [g.prediction.forecast.forecast_key for g in p.contributors]
            assert rec.forecast_key.startswith(FK.KEY_PREFIX) and rec.forecast_key not in mk
            ref = led.issue(p)
            assert ref == rec.forecast_key and led.issue(p) == ref           # a re-issue writes nothing
            iss = led.forecast(ref)
            assert iss.forecast == rec and iss.pool == p.pool_record()
            pool = iss.pool
            assert [m["status"] for m in pool["members"]] == [g.status for g in sorted(p.groups, key=lambda g: g.group)]
            assert sum(m["contributed"] for m in pool["members"]) == len(p.contributors)
            # the record's mixture is the UNION of the contributing members (weights / G), not averaged parameters
            G = len(p.contributors)
            assert len(rec.weights) == sum(len(g.prediction.forecast.weights) for g in p.contributors)
            assert rec.weights == pytest.approx([x / G for g in p.contributors for x in g.prediction.forecast.weights],
                                                rel=1e-15)
            if G > 1:
                n_dis += 1
                assert pool["disagreement"]["mean"] == p.disagreement["mean"] and pool["disagreement"]["n_members"] == G
            else:
                assert pool["disagreement"] is None
        assert n_dis >= 1
