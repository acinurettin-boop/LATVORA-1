"""Configurable sampler and feature limits. Synthetic panels only, CPU.

Contract under test -- each limit change is additive; legacy digests remain pinned except that the slot variance
is independently checked against its corrected positive reduction. Defaults remain hash-neutral
at the default:

* event anchors: one global time array instead of one union of all other streams per target; the anchor list
  is the list of the earlier implementation (kept here as the reference), item by item;
* context cap: ``data.context_max`` -- a deterministic per-row subset, the slot values are the values of the
  uncapped batch, the batch says when a row was cut;
* list lengths: ``feature.har_halflife_days`` / ``feature.rv_halflife_bars`` of any length >= 1;
* slot layout: ``feature.slot_layout`` and the vectorised slot recursion.

"Bit-identical at the defaults" is proven against digests computed with the code BEFORE these changes (``GOLDEN``, same
builders, Windows 11, CPU, the numpy / scipy of the repository root.venv), as ``test_records.py`` does for the model id.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import time
import tracemalloc
import warnings

import numpy as np
import pytest
import torch

from conftest import build_world, small_overrides
from rmf import config as C
from rmf import features as FT
from rmf import sampler as SM
from rmf.config import ConfigError, load_config
from rmf.features import FeatureConfig, Prepared, PreparedStream, prepare
from rmf.models.net import Net, NetConfig
from rmf.sampler import BATCH_KEYS, DataConfig, PanelSpec, anchors, build_batch, data_config_dict
from rmf.synthetic import make_async_bars, make_synthetic_bars
from rmf.trainer import batch_to_torch

DAY, HOUR = 86400.0, 3600.0
DAY_NS, HOUR_NS = int(DAY * 1e9), int(HOUR * 1e9)
D_Q = np.array([0, 0, 1], dtype=np.int64)
H_Q = np.array([1, 3, 1], dtype=np.int64)

# Digests of the default-configuration batches, anchors and prepared states, computed with the code BEFORE the limits
# changes (the builders below, unchanged).  The default flow must keep them.
GOLDEN = {
    "async": {
        "anchors_close": "5d727b3c377ae093", "anchors_event": "69c4b1163ab5df20", "augment": "536be2a1ef9bc442",
        "feature_hash": "cdc9f07dbb4d8deb1e58b468bc4492957080d0f5723bfd81d934f3613d506666", "full": "a9ab3ca8b94c4a42",
        "placebo": "e30e9f619c9897a4", "pooled": "87d4be3ca04493b1", "self": "32f9bf68265e876e",
        "state": "ced5a7d23a2ffb0f",
    },
    "hourly": {
        "anchors_close": "ea8b2fa966de53c3", "anchors_event": "b2ab8a70757b4194", "augment": "1708ada00d88e491",
        "feature_hash": "537a3a05c4c3a5f4b1694464b8d64d8c3ecbc13d74dbe77bb05145608e87b266", "full": "1547e5f5f7895fc4",
        "placebo": "0b53a65026a27659", "pooled": "2be80e35a0cef148", "self": "ae4b15465f97c83f",
        "state": "442b266755f099da",
    },
    "m15": {
        "anchors_close": "0e7928eca924c3e4", "anchors_event": "110775b13f8aa2fa", "augment": "c4c941cc9f2e7e04",
        "feature_hash": "7abce88d838e65eda7ee5b922d632016bdb979644a48d5f4f1ab87a9c004a864", "full": "3031117c8f46e7b1",
        "placebo": "bb9a0406ae7af57b", "pooled": "413a8e43b6706f2d", "self": "c93f449bf6d27f96",
        "state": "ca8a372d7d12cd04",
    },
}


# ===================================================================================================== builders
def digest(obj) -> str:
    """sha256 (16 hex digits) of a nested structure of arrays / tensors / dicts / lists / scalars: dtype, shape and bytes
    of every array, so two structures have the same digest iff they are bit-identical."""
    h = hashlib.sha256()

    def feed(x):
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        if isinstance(x, np.ndarray):
            h.update(str(x.dtype).encode() + repr(x.shape).encode())
            h.update(np.ascontiguousarray(x).tobytes() if x.dtype != object else repr(x.tolist()).encode())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                feed(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for v in x:
                feed(v)
            h.update(b"]")
        else:
            h.update(repr(x).encode())

    feed(obj)
    return h.hexdigest()[:16]


def make_world(name: str):
    if name == "async":          # two venues closing half a bar apart: event anchors, fresh pairs, Yang-Zhang, F = 12
        cfg = load_config(overrides=small_overrides() + [
            "data.fresh_pairs=true", "data.anchor_mode=event", "data.event_anchor_max=2",
            "feature.vol_estimator=yang_zhang", "feature.extra_scale_features=true"])
        bars, inst = make_async_bars(6, 500, DAY, 3)
        return build_world(bars, inst, cfg, bar_seconds=DAY)
    if name == "hourly":         # hour-of-week slots, seasonality scalars, calendar HAR (n_q = 12), missing bars
        cfg = load_config(overrides=small_overrides() + [
            "feature.slot_season=true", "feature.seasonality=true", "feature.calendar_har=true", "net.family=D"])
        bars, inst = make_synthetic_bars("leadlag", 5, 1500, HOUR, 7, missing_fraction=0.05)
        return build_world(bars, inst, cfg, bar_seconds=HOUR)
    if name == "m15":            # time-of-day slots (96)
        cfg = load_config(overrides=small_overrides() + ["feature.slot_season=true", "net.family=D"])
        bars, inst = make_synthetic_bars("null", 3, 2000, 900.0, 5)
        return build_world(bars, inst, cfg, bar_seconds=900.0)
    raise KeyError(name)


def span(world) -> tuple[int, int]:
    ps = world.prepared.streams[sorted(world.prepared.streams)[0]]
    return int(ps.available[300]), int(ps.available[-30])


def pick_items(world, n: int = 40) -> list:
    lo, hi = span(world)
    items = anchors(world.prepared, world.panel, lo, hi, mode=world.dcfg.anchor_mode,
                    event_max=int(world.dcfg.event_anchor_max))
    return items[::max(1, len(items) // n)][:n]


def batch(world, items, dcfg=None, **kw):
    kw.setdefault("exit_before_ns", None)
    return build_batch(world.prepared, items, world.panel, D_Q, H_Q, dcfg or world.dcfg, with_labels=True,
                       label_cfg=world.lcfg, **kw)


def golden_of(world) -> dict:
    """The digests ``GOLDEN`` holds for one world (default configuration of every key added by the limits work)."""
    p, panel = world.prepared, world.panel
    lo, hi = span(world)
    items = pick_items(world)
    first = min(int(ps.available[0]) for ps in p.streams.values())
    offs = {sid: i % 3 for i, sid in enumerate(sorted(p.streams))}
    return {
        "anchors_close": digest(anchors(p, panel, lo, hi)),
        "anchors_event": digest(anchors(p, panel, lo, hi, stride=3, mode="event", event_max=2, offsets=offs)),
        "full": digest(batch(world, items)),
        "self": digest(batch(world, items, need=frozenset())),
        "pooled": digest(batch(world, items, need={"ctx_valid", "ctx_any", "ctx_scale_state"})),
        "augment": digest(batch(world, items, rng=np.random.default_rng(5), augment=True)),
        "placebo": digest(batch(world, items, rng=np.random.default_rng(7), placebo=True, audit=True, split_start_ns=first)),
        "state": digest({sid: [ps.X, ps.vol, ps.scale_state, ps.har_state, ps.slot_state, ps.obs]
                         for sid, ps in p.streams.items()}),
        "feature_hash": p.feature_hash,
    }


@pytest.fixture(scope="module")
def worlds():
    return {name: make_world(name) for name in GOLDEN}


# ===================================================================================================== defaults: golden
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_default_batches_anchors_and_states_are_bit_identical_to_the_code_before(worlds, name):
    w = worlds[name]
    got = golden_of(w)
    # Preserve every legacy digest (including the historical state) using the
    # independent old recursion. The corrected state is checked separately;
    # changing the expected hash to the implementation's output would hide
    # regressions in unrelated state columns.
    if w.fcfg.slot_season:
        legacy = {}
        for sid, ps in w.prepared.streams.items():
            args = (ps.X[:, 0].astype(np.float64), ps.obs, ps.close_time,
                    float(ps.bar_seconds), w.fcfg.slot_halflife_days, w.fcfg.slot_layout)
            np.testing.assert_array_equal(ps.slot_state, slot_state_reference(*args, positive=True))
            legacy[sid] = [ps.X, ps.vol, ps.scale_state, ps.har_state, slot_state_reference(*args), ps.obs]
        got["state"] = digest(legacy)
    assert got == GOLDEN[name]


def test_new_keys_default_off_are_hash_neutral_and_schema_checked():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert cfg["data"]["context_max"] == 0 == C.HASH_NEUTRAL_DEFAULTS["data.context_max"]
    assert cfg["feature"]["slot_layout"] == "auto" == C.HASH_NEUTRAL_DEFAULTS["feature.slot_layout"]
    assert cfg["feature"]["har_halflife_days"] == [1.0, 7.0, 30.0] and cfg["feature"]["rv_halflife_bars"] == [1.0, 5.0, 22.0]
    stripped = copy.deepcopy(cfg)
    for path in ("data.context_max", "feature.slot_layout"):
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    base = ["label.span_slack_seconds=0", "net.family=D"]
    h0 = C.config_hash(load_config(overrides=base))
    for on in ("data.context_max=64", "feature.slot_layout=hour_of_week"):
        assert C.config_hash(load_config(overrides=base + [on])) != h0
    for bad in ("data.context_max=-1", "data.context_max=1.5", "data.context_max=true", "feature.slot_layout=week",
                "feature.slot_layout=true"):
        with pytest.raises(ConfigError):
            load_config(overrides=base + [bad])
    # the data config of an artifact does not write the key at 0 (the earlier bytes) and restores it on load
    d0 = DataConfig.from_config(cfg)
    assert d0.context_max == 0 and "context_max" not in data_config_dict(d0)
    d1 = dataclasses.replace(d0, context_max=7)
    assert data_config_dict(d1)["context_max"] == 7 and DataConfig(**data_config_dict(d1)) == d1
    assert DataConfig(**data_config_dict(d0)) == d0
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="context_max"):
            dataclasses.replace(d0, context_max=bad)
    # the feature config: "auto" is never serialised, an explicit layout only with the element on
    f0 = FeatureConfig.from_config(cfg)
    assert f0.slot_layout == "auto" and "slot_layout" not in f0.to_dict()
    legacy = {k: v for k, v in cfg["feature"].items() if k != "slot_layout"}
    assert FeatureConfig.from_config({"feature": legacy}) == f0 and FeatureConfig(**legacy).hash() == f0.hash()
    on = dataclasses.replace(f0, slot_season=True)
    how = dataclasses.replace(on, slot_layout="hour_of_week")
    assert "slot_layout" not in on.to_dict() and how.to_dict()["slot_layout"] == "hour_of_week"
    assert on.hash() != how.hash() != f0.hash()
    assert dataclasses.replace(f0, slot_layout="time_of_day").hash() == f0.hash()         # off: the layout is not read
    assert FeatureConfig(**how.to_dict()) == how
    with pytest.raises(ValueError, match="slot_layout"):
        dataclasses.replace(f0, slot_layout="daily")
    assert C.SLOT_LAYOUTS == FT.SLOT_LAYOUTS
    # the reserved budget keys: declared, validated, in the defaults -- and named as unused in one place
    assert set(C.BUDGET_KEYS_UNUSED) < set(C.SCHEMA) and "budget.encode_chunk" not in C.BUDGET_KEYS_UNUSED
    assert all(C._get_path(cfg, k) is not None for k in C.BUDGET_KEYS_UNUSED)


# ===================================================================================================== event anchors
def anchors_reference(prepared, panel, start_ns, end_ns, *, stride=1, mode="target_close", event_max=2, offsets=None):
    """The implementation of ``sampler.anchors`` BEFORE the limits change, kept verbatim as the reference: per target, the
    union of the availability times of all OTHER context streams (O(N^2 K) over the targets)."""
    out = []
    ev_times: dict[str, np.ndarray] = {}
    for sid in sorted(set(panel.target_streams)):
        ps = prepared.streams[sid]
        off = 0 if offsets is None else int(offsets.get(sid, 0))
        sel = np.flatnonzero(ps.obs & (ps.available >= start_ns) & (ps.available < end_ns))[off::stride]
        out.extend((sid, int(k), int(ps.available[k])) for k in sel)
        if mode == "event" and sel.size:
            others = [prepared.streams[c].available for c in sorted(set(panel.context_streams))
                      if c != sid and c in prepared.streams]
            if not others:
                continue
            key = "|".join(sorted(set(panel.context_streams) - {sid}))
            times = ev_times.get(key)
            if times is None:
                times = ev_times[key] = np.unique(np.concatenate(others))
            bar_ns = int(round(float(ps.bar_seconds) * 1e9))
            K = ps.available.shape[0]
            nxt = np.where(sel + 1 < K, ps.available[np.minimum(sel + 1, K - 1)], ps.available[sel] + bar_ns)
            hi_t = np.minimum(nxt, int(end_ns))
            lo = np.searchsorted(times, ps.available[sel], side="right")
            hi = np.searchsorted(times, hi_t, side="left")
            cnt = hi - lo
            for k, a, c in zip(sel[cnt > 0], lo[cnt > 0], cnt[cnt > 0]):
                m = int(min(event_max, c))
                picks = a + (np.arange(1, m + 1, dtype=np.int64) * int(c)) // m - 1
                out.extend((sid, int(k), int(times[i])) for i in np.unique(picks))
    out.sort(key=lambda t: (t[2], t[0]))
    return out


def light_prepared(avail: dict, bar_seconds: float, warmup: int = 12) -> Prepared:
    """A ``Prepared`` that holds what ``anchors`` reads (availability, observation flag, bar size) and nothing else."""
    streams = {}
    for sid, av in avail.items():
        k = av.shape[0]
        z = np.zeros(k, dtype=np.float32)
        streams[sid] = PreparedStream(sid=sid, bar_seconds=float(bar_seconds), close_time=av.copy(), available=av,
                                      logc=np.zeros(k), vol=z, X=np.zeros((k, 1), dtype=np.float32),
                                      obs=np.arange(k) >= warmup, ohlc_present=np.ones(k, dtype=bool))
    return Prepared(streams, "light", "light", None)


def async_times(n_streams: int, n_bars: int, bar_seconds: float, seed: int, *, shared: int = 0, ragged: bool = False) -> dict:
    """Availability times of ``n_streams`` asynchronous streams: stream ``i`` closes at its own offset inside the bar.
    ``shared``: that many streams reuse the offset of another stream (simultaneous publication); ``ragged``: missing
    bars, late publication and several bars published at the same time."""
    rng = np.random.default_rng(seed)
    bar_ns = int(bar_seconds * 1e9)
    offs = rng.choice(bar_ns - 1, size=n_streams, replace=False).astype(np.int64) + 1
    for i in range(shared):
        offs[n_streams - 1 - i] = offs[i]
    out = {}
    for i in range(n_streams):
        t = 1_420_070_400 * 1_000_000_000 + (np.arange(n_bars, dtype=np.int64) + 1) * bar_ns + offs[i]
        if ragged:
            t = t[rng.random(n_bars) > 0.1]
            lag = np.where(rng.random(t.shape[0]) < 0.2, rng.integers(0, 3 * bar_ns, t.shape[0]), 0)
            t = np.maximum.accumulate(t + lag)                              # monotone, with repeated times
        out[f"S{i:04d}@{float(bar_seconds)}"] = t
    return out


EVENT_CASES = [dict(stride=1, event_max=1), dict(stride=1, event_max=2), dict(stride=1, event_max=5),
               dict(stride=3, event_max=2), dict(stride=4, event_max=3, offsets="rotate")]


def _both(prepared, panel, lo, hi, **kw):
    if kw.get("offsets") == "rotate":
        kw["offsets"] = {sid: i % kw["stride"] for i, sid in enumerate(sorted(prepared.streams))}
    got = anchors(prepared, panel, lo, hi, mode="event", **kw)
    want = anchors_reference(prepared, panel, lo, hi, mode="event", **kw)
    assert got == want                                                    # same items, same order
    assert all(type(x) is int for it in got[:50] for x in it[1:])        # plain Python ints, as before
    return got


@pytest.mark.parametrize("name", ["async", "hourly", "m15"])
def test_event_anchors_equal_the_earlier_implementation_on_the_fixtures(worlds, name):
    w = worlds[name]
    p, panel = w.prepared, w.panel
    lo, hi = span(w)
    sids = sorted(p.streams)
    for kw in EVENT_CASES:
        full = _both(p, panel, lo, hi, **dict(kw))
        if name == "async":
            assert len(full) > len(anchors(p, panel, lo, hi, stride=kw["stride"]))   # the panel has event times
        elif name == "m15":                                                # one grid, no gap: close anchors only
            assert full == anchors(p, panel, lo, hi, stride=kw["stride"], offsets=(
                {sid: i % kw["stride"] for i, sid in enumerate(sids)} if kw.get("offsets") else None))
    # targets that are not contexts, contexts that are not targets, a context list with the target alone / nothing, a
    # context that is not in the prepared data
    for tg, cx in ((sids[:2], sids[2:]), (sids[:3], sids[1:4]), (sids[:1], sids[:1]), (sids[:2], []),
                   (sids[1:3], sids + ["NOPE@86400.0"]), (sids, sids[:1])):
        sub = PanelSpec("sub", list(tg), list(cx), panel.bar_seconds)
        _both(p, sub, lo, hi, stride=2, event_max=2)
    # a window that ends inside the data: no event time at / after the end
    mid = (lo + hi) // 2
    got = _both(p, panel, lo, mid, stride=1, event_max=3)
    assert all(lo <= t < mid for _, _, t in got)
    # close mode is untouched by the event code
    assert anchors(p, panel, lo, hi, stride=2) == anchors_reference(p, panel, lo, hi, stride=2)


@pytest.mark.parametrize("seed, shared, ragged", [(1, 0, False), (2, 5, False), (3, 0, True), (4, 6, True)])
def test_event_anchors_equal_the_earlier_implementation_on_ragged_async_panels(seed, shared, ragged):
    av = async_times(40, 120, HOUR, seed, shared=shared, ragged=ragged)
    p = light_prepared(av, HOUR)
    sids = sorted(av)
    t0 = min(int(a[0]) for a in av.values())
    lo, hi = t0 + 20 * HOUR_NS, t0 + 100 * HOUR_NS
    panel = PanelSpec("rag", sids, sids, HOUR)
    for kw in EVENT_CASES:
        got = _both(p, panel, lo, hi, **dict(kw))
    assert len(got) > 40 * 20                                              # the cases are not vacuous
    if shared:                                                             # a time shared with another stream stays an
        twin = PanelSpec("twin", [sids[0]], [sids[0], sids[-1]], HOUR)     # event time; the target's own times never are
        ev = [it for it in _both(p, twin, lo, hi, event_max=3) if it[2] != int(av[sids[0]][it[1]])]
        assert all(t in set(av[sids[-1]].tolist()) for _, _, t in ev) and bool(ev) == ragged
    sub = PanelSpec("sub", sids[5:17], sids[:30], HOUR)
    _both(p, sub, lo, hi, stride=2, event_max=4)


def test_event_anchors_scale_with_the_number_of_bars_not_its_square():
    """N = 400 asynchronous streams of 500 bars (the audit's case; measured before the change, stride 1: 19.8 s and
    718 MB).  The whole list is built within loose bounds that the earlier implementation cannot meet -- it kept one union
    of the 199 500 times of all other streams per target, 400 x 1.6 MB -- and it is the reference's list on a sample of
    the targets."""
    n, k = 400, 500
    av = async_times(n, k, HOUR, 11)
    p = light_prepared(av, HOUR)
    sids = sorted(av)
    t0 = min(int(a[0]) for a in av.values())
    lo, hi = t0 + 15 * HOUR_NS, t0 + (k - 5) * HOUR_NS
    panel = PanelSpec("big", sids, sids, HOUR)
    tracemalloc.start()
    t = time.perf_counter()
    got = anchors(p, panel, lo, hi, stride=5, mode="event", event_max=2)
    secs = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    n_close = len(anchors(p, panel, lo, hi, stride=5))
    assert 2.9 * n_close < len(got) <= 3 * n_close      # 399 event times a bar, two picks each (fewer at the window's end)
    assert secs < 10.0, secs                                               # measured 0.9 s (tracemalloc on)
    assert peak < 96 * 2 ** 20, peak                                       # measured 25 MB: mostly the list itself
    sample = sids[::67]
    sub = PanelSpec("sample", sample, sids, HOUR)
    want = anchors_reference(p, sub, lo, hi, stride=5, mode="event", event_max=2)
    keep = set(sample)
    assert [it for it in got if it[0] in keep] == want
    # the global time table: one entry per distinct time, with the number of streams that publish at it
    times, n_src = SM._event_times(p, panel)
    assert times.shape == (n * k,) and (np.diff(times) > 0).all() and (n_src == 1).all()


# ===================================================================================================== context cap
def cap_world():
    """12 asynchronous streams on three calendars and two asset classes; streams 9-11 start 250 bars late (so the number
    of eligible contexts differs between early and late rows)."""
    cfg = load_config(overrides=small_overrides() + ["data.fresh_pairs=true", "feature.extra_scale_features=true"])
    bars, inst = make_async_bars(12, 420, DAY, 5)
    for i, rec in enumerate(inst["instruments"]):
        rec["calendar_id"] = ("XNYS", "XIST", "24x7")[i % 3]
        rec["asset_class"] = ("equity", "crypto")[(i // 3) % 2]
    late = {rec["instrument_id"] for rec in inst["instruments"][9:]}
    t_late = int(bars["bar_close"].min()) + 250 * DAY_NS
    bars = bars[~(bars["instrument_id"].isin(late) & (bars["bar_close"] < t_late))].reset_index(drop=True)
    return build_world(bars, inst, cfg, bar_seconds=DAY)


@pytest.fixture(scope="module")
def capw():
    w = cap_world()
    ps = w.prepared.streams[sorted(w.prepared.streams)[0]]
    items = anchors(w.prepared, w.panel, int(ps.available[200]), int(ps.available[-20]), stride=7)
    return w, items


STREAM_HASHES = (0x7DF481DB6497192D, 0x4479CCB3DA1732D0)       # stream_hash of "CRYPTO:BTC:USDT@3600.0" / "CRYPTO:ETH:USDT@3600.0" (sha256, first 8 bytes)
PAIR_HASH = 0xF016199A17F59238                # pair_hash(BTC target, ETH context)
CTX_KEYS_3D = ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "pair_z", "pair_obs")
CTX_KEYS_2D = ("ctx_valid", "ctx_dt", "ctx_bar", "ctx_scale_state", "fresh_z", "fresh_n", "fresh_sq")


def _py_pair_hash(t_sid: str, c_sid: str) -> int:
    """``sampler.pair_hash`` in plain Python integers."""
    mask = 2 ** 64 - 1
    ht, hc = (int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little") for s in (t_sid, c_sid))
    x = (ht * 0x9E3779B97F4A7C15 + hc) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def test_the_cap_keeps_a_documented_deterministic_subset_with_the_values_of_the_uncapped_batch(capw):
    w, items = capw
    ctx = sorted(set(w.panel.context_streams))
    nc = len(ctx)
    assert nc == 12
    full = batch(w, items)
    assert set(full) == set(BATCH_KEYS) | set(SM.FRESH_KEYS)             # no cap key at the default
    n_el = full["ctx_valid"].sum(1)
    assert {8, 11} <= set(n_el.tolist()) <= {8, 9, 10, 11}                # early rows: three contexts not yet eligible
    rec = {r["instrument_id"]: r for r in w.instruments["instruments"]}
    inst = [s.rsplit("@", 1)[0] for s in ctx]
    nb = max(1, (nc - 1).bit_length())
    for m in (1, 6, 9, 11):
        cap = batch(w, items, dataclasses.replace(w.dcfg, context_max=m))
        assert set(cap) == set(full) | set(SM.CAP_KEYS)
        cols = cap["ctx_cols"]
        assert cols.shape == (len(items), m) and cols.dtype == np.int32
        np.testing.assert_array_equal(cap["ctx_n_eligible"], n_el)
        np.testing.assert_array_equal(cap["ctx_truncated"], n_el > m)
        np.testing.assert_array_equal(cap["n_pooled"], np.minimum(n_el, m))
        assert cap["meta"]["context_max"] == m and cap["meta"]["context_truncated"] == int((n_el > m).sum())
        for b, (sid, _, asof) in enumerate(items):
            # the rule, re-derived: eligible contexts ordered by (other calendar, other asset class, hash, stream id)
            me = rec[sid.rsplit("@", 1)[0]]
            elig = [j for j in range(nc) if full["ctx_valid"][b, j]]
            order = sorted(elig, key=lambda j: (rec[inst[j]]["calendar_id"] != me["calendar_id"],
                                                rec[inst[j]]["asset_class"] != me["asset_class"],
                                                (_py_pair_hash(sid, ctx[j]) >> 3) >> nb, j))
            want = order[:m] + [-1] * (m - len(order[:m]))
            assert cols[b].tolist() == want, (m, b)
            filled = cols[b] >= 0
            # the slots hold exactly the uncapped batch's columns; empty slots are blank
            for key in CTX_KEYS_3D + CTX_KEYS_2D:
                np.testing.assert_array_equal(cap[key][b, filled], full[key][b, cols[b, filled]], err_msg=key)
                assert not cap[key][b, ~filled].any(), key
            assert not cap["econ_excl"][b, filled].any() and cap["econ_excl"][b, ~filled].all()
        # the same market comes first: with one slot the kept context shares the target's calendar whenever one is eligible
        if m == 1:
            for b, (sid, _, _) in enumerate(items):
                me = rec[sid.rsplit("@", 1)[0]]
                same = [j for j in range(nc) if full["ctx_valid"][b, j] and rec[inst[j]]["calendar_id"] == me["calendar_id"]]
                assert bool(same) and cols[b, 0] in same
        # every non-context key is untouched
        for key in ("tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "tgt_pair_z", "tgt_pair_obs", "queries", "y", "y_valid",
                    "scale", "asof", "placebo_asof", "tgt_scale_state"):
            np.testing.assert_array_equal(cap[key], full[key], err_msg=key)
        assert cap["target_sid"] == full["target_sid"]
    # a universe that fits: nothing is selected, every array is the uncapped one, the bookkeeping keys still exist
    for m in (12, 500):
        fit = batch(w, items, dataclasses.replace(w.dcfg, context_max=m))
        for key in full:
            if key != "meta":
                np.testing.assert_array_equal(fit[key], full[key], err_msg=key)
        assert not fit["ctx_truncated"].any() and fit["ctx_cols"].shape == (len(items), nc)
        np.testing.assert_array_equal(fit["ctx_cols"], np.broadcast_to(np.arange(nc), (len(items), nc)))
        np.testing.assert_array_equal(fit["ctx_n_eligible"], n_el)
        assert fit["meta"]["context_truncated"] == 0 and fit["meta"]["context_max"] == m


def test_the_capped_subset_depends_on_the_row_only(capw):
    """Not on the other rows of the batch, the order of the items or of the panel's lists, the random generator, ``need``."""
    w, items = capw
    dcfg = dataclasses.replace(w.dcfg, context_max=5)
    ref = batch(w, items, dcfg)
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(items))
    shuffled = PanelSpec("shuffled", list(reversed(w.panel.target_streams)),
                         [w.panel.context_streams[i] for i in rng.permutation(len(w.panel.context_streams))],
                         w.panel.bar_seconds)
    other = build_batch(w.prepared, [items[i] for i in perm], shuffled, D_Q, H_Q, dcfg, exit_before_ns=None,
                        with_labels=True, label_cfg=w.lcfg)
    for key in CTX_KEYS_3D + CTX_KEYS_2D + SM.CAP_KEYS + ("econ_excl", "n_pooled"):
        np.testing.assert_array_equal(other[key], ref[key][perm], err_msg=key)
    for b in (0, len(items) // 2, len(items) - 1):                        # a batch of one row
        one = batch(w, [items[b]], dcfg)
        for key in CTX_KEYS_3D + CTX_KEYS_2D + SM.CAP_KEYS:
            np.testing.assert_array_equal(one[key][0], ref[key][b], err_msg=key)
    # reduced batches: the same slots, the same values, the same bookkeeping
    for need in (frozenset(), {"ctx_valid", "ctx_any", "ctx_scale_state"}, {"ctx_cat", "pair_z", "pair_obs", "ctx_q"},
                 {"ctx_valid", "ctx_any", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "fresh_z", "fresh_n", "fresh_sq"}):
        red = batch(w, items, dcfg, need=need)
        assert set(SM.CAP_KEYS) <= set(red)
        for key in red:
            if key == "ctx_any":
                np.testing.assert_array_equal(red[key], ref["ctx_mask"].any(-1))
            elif key != "meta":
                np.testing.assert_array_equal(red[key], ref[key], err_msg=key)
    # the hash is a fixed function of the two ids (no process / platform dependence), not symmetric
    a, b = "CRYPTO:BTC:USDT@3600.0", "CRYPTO:ETH:USDT@3600.0"
    assert (SM.stream_hash(a), SM.stream_hash(b)) == STREAM_HASHES and _py_pair_hash(a, b) == PAIR_HASH
    ha, hb = np.array([SM.stream_hash(a)], dtype=np.uint64), np.array([SM.stream_hash(b)], dtype=np.uint64)
    assert int(SM.pair_hash(ha, hb)[0]) == _py_pair_hash(a, b) != _py_pair_hash(b, a) == int(SM.pair_hash(hb, ha)[0])


def test_capped_batches_work_with_augmentation_placebo_and_the_network(capw):
    w, items = capw
    dcfg = dataclasses.replace(w.dcfg, context_max=9)
    full, cap = batch(w, items), batch(w, items, dcfg)
    # augmentation: the keep mask is drawn on the slots; a kept slot is the unaugmented slot, a dropped one is blank
    aug = batch(w, items, dcfg, rng=np.random.default_rng(1), augment=True)
    kept = aug["ctx_valid"]
    assert kept.shape == cap["ctx_valid"].shape and not (kept & ~cap["ctx_valid"]).any() and kept.sum() < cap["ctx_valid"].sum()
    np.testing.assert_array_equal(aug["ctx_cols"], cap["ctx_cols"])       # the subset itself is not random
    np.testing.assert_array_equal(aug["ctx_n_eligible"], cap["ctx_n_eligible"])
    for key in CTX_KEYS_3D + ("ctx_dt", "ctx_scale_state", "fresh_z"):
        np.testing.assert_array_equal(aug[key][kept], cap[key][kept], err_msg=key)
        assert not aug[key][~kept].any(), key
    aug2 = batch(w, items, dcfg, rng=np.random.default_rng(1), augment=True)
    assert digest(aug) == digest(aug2)
    # placebo with the audit: donor contexts in the slots, the audit statistics exist and the audit function accepts them
    first = min(int(ps.available[0]) for ps in w.prepared.streams.values())
    pl = batch(w, items, dcfg, rng=np.random.default_rng(2), placebo=True, audit=True, split_start_ns=first)
    assert pl["ctx_x"].shape[1] == 9 and pl["meta"]["n_items"] > 0 and "audit" in pl["meta"]
    rep = SM.placebo_audit([pl])
    assert np.isfinite(rep["ks_ret"]) and 0.0 <= rep["miss_donor"] <= 1.0
    # the network: on rows that were not cut the capped batch holds the same context SET, so the output is the same up
    # to the order of the float sums; cut rows are finite
    torch.manual_seed(0)
    sizes = tuple(len(w.meta.vocab[f]) + 1 for f in ("asset_class", "quote_currency", "calendar_id", "volume_kind",
                                                     "price_adjustment"))
    base = dict(d_model=16, heads=2, layers=2, r_latent=4, mixture_k=3, cat_vocab_sizes=sizes, dropout=0.0,
                n_features=w.prepared.n_features, n_q=w.prepared.n_q, mode="relational")
    for kw in (dict(family="B"), dict(family="D", cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "max")),
               dict(family="D", loc_mode="structured", head_scale="unit", head_shape="pooled", loc_signals="relative",
                    scale_skip="termstruct")):
        net = Net(NetConfig(**{**base, **kw}).validate(), lookback=w.dcfg.lookback).eval()
        g = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for _, prm in sorted(net.named_parameters()):
                prm.add_(0.05 * torch.randn(prm.shape, generator=g))
            o_full, o_cap = net(batch_to_torch(full, "cpu")), net(batch_to_torch(cap, "cpu"))
        whole = torch.from_numpy(~cap["ctx_truncated"])
        assert whole.any() and not whole.all()
        for key in ("logits", "mu", "sigma", "scale_mult"):
            assert bool(torch.isfinite(o_cap[key]).all())
            assert torch.allclose(o_cap[key][whole], o_full[key][whole], atol=2e-5, rtol=1e-5), (kw, key)
        assert torch.equal(o_cap["diag"]["n_pooled"][whole], o_full["diag"]["n_pooled"][whole])
        assert (o_cap["diag"]["n_pooled"][~whole] == 9).all()


def test_the_cap_bounds_the_context_arrays_of_a_large_universe():
    """Nc = 240 contexts, B = 48: the capped context arrays are [B, 16, ...] and the batch is built within a small
    fraction of the uncapped allocation (tracemalloc; the audit's case is Nc in the thousands, where the uncapped
    arrays do not fit at all)."""
    cfg = load_config(overrides=small_overrides())
    bars, inst = make_synthetic_bars("null", 240, 160, DAY, 9)
    w = build_world(bars, inst, cfg, bar_seconds=DAY)
    ps = w.prepared.streams[sorted(w.prepared.streams)[0]]
    items = anchors(w.prepared, w.panel, int(ps.available[100]), int(ps.available[-10]), stride=250)[:48]
    assert len(items) == 48

    def peak(dcfg):
        SM._get_flat(w.prepared).cn_flat()                                 # caches of the prepared data: built before
        build_batch(w.prepared, items[:2], w.panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)
        tracemalloc.start()
        b = build_batch(w.prepared, items, w.panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)
        p = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return b, p

    full, p_full = peak(w.dcfg)
    cap, p_cap = peak(dataclasses.replace(w.dcfg, context_max=16))
    assert full["ctx_x"].shape == (48, 240, 16, 9) and cap["ctx_x"].shape == (48, 16, 16, 9)
    assert cap["pair_z"].shape == (48, 16, 32) and cap["ctx_truncated"].all() and (cap["ctx_n_eligible"] == 239).all()
    assert (cap["n_pooled"] == 16).all() and (cap["ctx_cols"] >= 0).all()
    assert p_cap < p_full / 4, (p_cap, p_full)                              # measured: 1.1 MB against 13.3 MB


def test_shuffled_shared_timestamps_reuse_visible_history_without_changing_batches(monkeypatch):
    cfg = load_config(overrides=small_overrides())
    bars, inst = make_synthetic_bars("null", 48, 150, DAY, 9)
    w = build_world(bars, inst, cfg, bar_seconds=DAY)
    sids = sorted(w.prepared.streams)[:12]
    items = [(sid, k, int(w.prepared.streams[sid].available[k]))
             for sid in sids for k in (100, 101)]

    def batch(samples):
        return build_batch(w.prepared, samples, w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, label_cfg=w.lcfg)

    parts = [batch(items[i:i + 8]) for i in range(0, len(items), 8)]
    original = SM._n_vis
    visits = []

    def observe(fl, panel, asof):
        visits.append(len(asof))
        return original(fl, panel, asof)

    monkeypatch.setattr(SM, "_n_vis", observe)
    result = batch(items)
    assert 2 in visits
    for key in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_cat", "ctx_q", "pair_z", "pair_obs", "y", "y_valid"):
        np.testing.assert_array_equal(result[key], np.concatenate([part[key] for part in parts]))


# ===================================================================================================== list lengths
def _fcfg(**kw) -> FeatureConfig:
    return dataclasses.replace(FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"])), **kw)


@pytest.mark.parametrize("days", [(3.0,), (1.0, 30.0), (0.5, 1.0, 7.0, 30.0, 90.0), (1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0)])
def test_har_lists_of_any_length_size_the_state_the_query_scalars_and_the_batch(worlds, days):
    w = worlds["hourly"]
    ov = small_overrides() + ["feature.calendar_har=true", f"feature.har_halflife_days={list(days)}"]
    cfg = load_config(overrides=ov)
    fc = FeatureConfig.from_config(cfg)
    n = len(days)
    assert fc.har_halflife_days == tuple(days) and fc.har_width == n and fc.n_q == FT.S_QUERY + n
    assert fc.to_dict()["har_halflife_days"] == list(days) and FeatureConfig(**fc.to_dict()) == fc
    p = prepare(w.store, fc)
    assert p.har_width == n and p.n_q == FT.S_QUERY + n
    ones = [prepare(w.store, dataclasses.replace(fc, har_halflife_days=(d,))) for d in days]
    for sid, ps in p.streams.items():
        assert ps.har_state.shape == (ps.X.shape[0], n) and ps.har_state.dtype == np.float32
        for j in range(n):                                                 # column j = the one-rung state of half-life j
            np.testing.assert_array_equal(ps.har_state[:, j], ones[j].streams[sid].har_state[:, 0])
    # the batch: n extra query scalars of the target and of every context, in list order
    items = pick_items(w, 12)
    b = build_batch(p, items, w.panel, D_Q, H_Q, DataConfig.from_config(cfg), exit_before_ns=None, with_labels=False)
    assert b["tgt_q"].shape == (12, FT.S_QUERY + n) and b["ctx_q"].shape[-1] == FT.S_QUERY + n
    for i, (sid, k, _) in enumerate(items):
        np.testing.assert_array_equal(b["tgt_q"][i, FT.S_QUERY:], p.streams[sid].har_state[k])
    # the artifact feature schema names every column; the default three keep their names
    from rmf import trainer

    names = trainer.feature_schema(p)["query_scalars"]
    assert len(names) == p.n_q and len(set(names)) == len(names)
    assert names[FT.S_QUERY:] == list(FT.har_query_names(n)) == [f"har_{i + 1}" for i in range(n)]
    assert FT.har_query_names(3) == trainer.QUERY_NAMES_HAR == ("har_day", "har_week", "har_month")
    # a truncated copy keeps the width (it is read from the data)
    cut = trainer.truncate_prepared(p, span(w)[1])
    assert cut.har_width == n and cut.n_q == p.n_q


def test_default_har_and_rv_lists_are_the_earlier_contract(worlds):
    f0 = _fcfg()
    assert FT.S_HAR == 3 and FT.S_RV == 4 and f0.har_width == 0 and f0.rv_width == 0 and f0.n_q == FT.S_QUERY
    on = _fcfg(calendar_har=True, rv_store="some/store")
    assert on.har_width == FT.S_HAR and on.rv_width == FT.S_RV and on.n_q == FT.S_QUERY + FT.S_HAR + FT.S_RV
    assert C.SCALE_LIST_DEFAULT_LENGTH == len(f0.har_halflife_days) == len(f0.rv_halflife_bars) == 3
    assert worlds["hourly"].prepared.har_width == 3 and worlds["async"].prepared.har_width == 0
    assert worlds["hourly"].prepared.n_q == FT.S_QUERY + FT.S_SEASON + FT.S_HAR
    assert FT.rv_query_names(4) == ("rv_1", "rv_2", "rv_3", "rv_present")


def test_rv_lists_of_any_length_size_the_state():
    rng = np.random.default_rng(0)
    k = 300
    rv = np.abs(rng.standard_normal(k)) * 1e-4
    rv[rng.random(k) < 0.2] = np.nan
    vol = np.full(k, 0.01)
    obs = np.arange(k) >= 12
    for hls in ((4.0,), (1.0, 22.0), (1.0, 2.0, 5.0, 10.0, 22.0, 66.0)):
        fc = _fcfg(rv_store="some/store", rv_halflife_bars=hls)
        assert fc.rv_width == len(hls) + 1 and fc.n_q == FT.S_QUERY + len(hls) + 1
        st = FT.rv_state_series(rv, vol, obs, fc)
        assert st.shape == (k, len(hls) + 1) and st.dtype == np.float32
        np.testing.assert_array_equal(st[:, -1], (np.isfinite(rv) & obs).astype(np.float32))     # presence: LAST column
        for j, hl in enumerate(hls):                                       # column j = the one-half-life state
            one = FT.rv_state_series(rv, vol, obs, dataclasses.replace(fc, rv_halflife_bars=(hl,)))
            np.testing.assert_array_equal(st[:, j], one[:, 0])
        assert FT.rv_query_names(len(hls) + 1)[-1] == "rv_present" and len(FT.rv_query_names(len(hls) + 1)) == len(hls) + 1
    # the default list gives the earlier four columns (same expressions: first three of a longer list starting with it)
    d3 = FT.rv_state_series(rv, vol, obs, _fcfg(rv_store="s"))
    d4 = FT.rv_state_series(rv, vol, obs, _fcfg(rv_store="s", rv_halflife_bars=(1.0, 5.0, 22.0, 66.0)))
    assert d3.shape == (k, 4)
    np.testing.assert_array_equal(d3[:, :3], d4[:, :3])
    np.testing.assert_array_equal(d3[:, 3], d4[:, 4])


def test_bad_scale_lists_are_refused_with_a_clear_message():
    on = ["label.span_slack_seconds=0", "feature.calendar_har=true"]
    for bad, match in (("feature.har_halflife_days=[]", "empty"), ("feature.har_halflife_days=[1, 0]", "must be >"),
                       ("feature.har_halflife_days=[1, 7, 7]", "distinct"), ("feature.har_halflife_days=[7, 1, 7.0, 30]", "distinct"),
                       ("feature.har_halflife_days=3", "list")):
        with pytest.raises(ConfigError, match=match):
            load_config(overrides=on + [bad])
    with pytest.raises(ConfigError, match="distinct"):
        load_config(overrides=["feature.rv_store=some/store", "feature.rv_halflife_bars=[5, 1, 5]"])
    assert load_config(overrides=["feature.rv_store=some/store", "feature.rv_halflife_bars=[5, 1]"])
    assert load_config(overrides=on + ["feature.har_halflife_days=[30]"])
    # with the element off the list is not read: only the default length is accepted (the earlier contract, unchanged)
    for bad in ("feature.har_halflife_days=[1, 7]", "feature.rv_halflife_bars=[1, 5, 22, 66]"):
        with pytest.raises(ConfigError, match="expected length 3"):
            load_config(overrides=["label.span_slack_seconds=0", bad])
    assert load_config(overrides=["label.span_slack_seconds=0", "feature.har_halflife_days=[2, 7, 30]"])
    # the same rules in the feature config itself
    with pytest.raises(ValueError, match="more than once"):
        _fcfg(calendar_har=True, har_halflife_days=(1.0, 7.0, 1.0))
    with pytest.raises(ValueError, match="more than once"):
        _fcfg(rv_store="s", rv_halflife_bars=(5.0, 5.0))
    with pytest.raises(ValueError, match="at least one positive"):
        _fcfg(calendar_har=True, har_halflife_days=())
    with pytest.raises(ValueError, match="at least one positive"):
        _fcfg(calendar_har=True, har_halflife_days=(1.0, float("inf")))
    with pytest.raises(ValueError, match="while the element is off"):
        _fcfg(har_halflife_days=(1.0, 7.0))
    with pytest.raises(ValueError, match="while the element is off"):
        _fcfg(rv_halflife_bars=(1.0,))
    with pytest.raises(ValueError, match="list of positive numbers"):
        _fcfg(calendar_har=True, har_halflife_days=3.0)


def test_calendar_rungs_that_collapse_to_the_same_bars_are_reported():
    assert FT.har_rung_bars(DAY, (1.0, 7.0, 30.0)) == (1.0, 7.0, 30.0) and FT.har_duplicate_rungs(DAY, (1.0, 7.0, 30.0)) == []
    assert FT.har_duplicate_rungs(7 * DAY, (1.0, 7.0, 30.0)) == [(1.0, 7.0)]
    assert FT.har_duplicate_rungs(30 * DAY, (1.0, 7.0, 30.0, 90.0)) == [(1.0, 7.0, 30.0)]
    assert FT.har_duplicate_rungs(HOUR, (1.0, 7.0, 30.0)) == []
    cfg = load_config(overrides=small_overrides() + ["feature.calendar_har=true"])
    bars, inst = make_synthetic_bars("null", 2, 200, 7 * DAY, 3)
    w = None
    with pytest.warns(UserWarning, match=r"har_halflife_days.*bar_seconds=604800.*\(1\.0, 7\.0\)"):
        w = build_world(bars, inst, cfg, bar_seconds=7 * DAY)
    for ps in w.prepared.streams.values():                                 # the values are what they always were
        np.testing.assert_array_equal(ps.har_state[:, 0], ps.har_state[:, 1])
        assert np.abs(ps.har_state[ps.obs, 2]).sum() > 0
    with warnings.catch_warnings():                                        # distinct rungs: silent
        warnings.simplefilter("error", UserWarning)
        prepare(w.store, dataclasses.replace(w.fcfg, har_halflife_days=(7.0, 30.0, 90.0)))


# ===================================================================================================== slot layout
def slot_state_reference(f0, obs, close_time, bar_seconds, halflife_days, layout="auto", *, positive=False):
    """``features.slot_state_series`` BEFORE the limits change (one ``lfilter`` per slot), kept verbatim as the reference;
    the slot of a bar and the half-life come from the current functions (the layout is their argument)."""
    K = f0.shape[0]
    out = np.full((K, 2), np.nan, dtype=np.float64)
    if FT.slot_layout(bar_seconds, layout) is None or K == 0:
        return out
    slot = FT.slot_of(close_time, bar_seconds, layout)
    contrib = FT.slot_contributes(obs, close_time, bar_seconds)
    hl = FT.slot_halflife_occurrences(bar_seconds, halflife_days, layout)
    a = np.abs(np.asarray(f0, dtype=np.float64))
    idx = np.flatnonzero(contrib)
    if idx.size == 0:
        return out
    order = idx[np.argsort(slot[idx], kind="stable")]
    cuts = np.flatnonzero(np.diff(slot[order])) + 1
    e = np.full(K, np.nan)
    prev2 = np.zeros(K)
    first = np.zeros(K)
    for grp in np.split(order, cuts):
        num, den = FT._ewma_parts(a[grp], np.ones(grp.size), hl)
        v = num / den
        e[grp] = v
        prev2[grp[1:]] = v[:-1] ** 2
        first[grp[0]] = 1.0
    d2 = np.where(contrib, np.nan_to_num(e) ** 2 - prev2, 0.0)
    s2 = np.cumsum(d2)
    if positive:
        # Independent scalar online tree, not the batch merge algorithm.
        # Leaves are padded on the right, so every bar sees only its
        # current slot levels. Updating a leaf recomputes its ancestors.
        slots = int(FT.slot_layout(bar_seconds, layout)[1])
        width = 1 << (slots - 1).bit_length()
        squares = e ** 2
        tree = [0.] * (2 * width)
        for k in range(K):
            if contrib[k]:
                q = width + int(slot[k])
                tree[q] = float(squares[k])
                while q > 1:
                    q //= 2
                    tree[q] = tree[q * 2] + tree[q * 2 + 1]
            s2[k] = tree[1]
    n = np.cumsum(first)
    out[:, 0] = e
    ok = n > 0
    out[ok, 1] = np.maximum(s2[ok], 0.0) / n[ok]
    return out


def _series(k: int, bar_seconds: float, seed: int, gaps: bool = True):
    rng = np.random.default_rng(seed)
    bar_ns = int(round(bar_seconds * 1e9))
    step = np.ones(k, dtype=np.int64)
    if gaps:
        step[rng.random(k) < 0.03] = rng.integers(2, 40)
    t = 1_420_070_400 * 1_000_000_000 + np.cumsum(step) * bar_ns
    f0 = (rng.standard_normal(k) * (1.0 + 0.5 * np.sin(np.arange(k) / 7.0))).astype(np.float32).astype(np.float64)
    return f0, np.arange(k) >= 12, t


SLOT_CASES = [(HOUR, 3000), (4 * HOUR, 2000), (900.0, 5000), (60.0, 6000), (1.0, 20_000), (0.25, 20_000), (DAY, 400),
              (7 * DAY, 300)]


@pytest.mark.parametrize("bar_seconds, k", SLOT_CASES)
def test_slot_state_is_bit_identical_to_the_per_slot_recursion_for_every_bar_size_and_layout(bar_seconds, k):
    f0, obs, t = _series(k, bar_seconds, 3)
    for layout in FT.SLOT_LAYOUTS:
        got = FT.slot_state_series(f0, obs, t, bar_seconds, 28.0, layout)
        want = slot_state_reference(f0, obs, t, bar_seconds, 28.0, layout, positive=True)
        assert got.shape == (k, 2) and got.tobytes() == want.tobytes(), (bar_seconds, layout)
    # the default argument is "auto", and "auto" is the earlier rule by bar size
    assert FT.slot_state_series(f0, obs, t, bar_seconds, 28.0).tobytes() == FT.slot_state_series(
        f0, obs, t, bar_seconds, 28.0, "auto").tobytes()
    auto = FT.slot_layout(bar_seconds)
    assert auto == (None if bar_seconds >= DAY else ("hour_of_week", 168) if bar_seconds >= HOUR
                    else ("time_of_day", int(np.ceil(DAY / bar_seconds))))


def test_both_evaluation_orders_of_the_slot_recursion_are_bit_identical():
    """``_slot_levels`` advances all slots together when there are more slots than occurrences and uses one filter per
    slot otherwise; the two orders compute the same recursions (forced here on the same input)."""
    rng = np.random.default_rng(1)
    for n_slots, n_occ, hl in ((500, 7, 4.0), (7, 500, 28.0), (60, 60, 1.0), (1, 300, 3.0), (300, 1, 5.0)):
        lens = rng.integers(1, n_occ + 1, size=n_slots)
        lens[rng.integers(n_slots)] = n_occ
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        a = np.abs(rng.standard_normal(int(lens.sum())))
        a[rng.random(a.shape[0]) < 0.05] = 0.0
        got = FT._slot_levels(a, starts, hl)
        want = np.empty_like(a)
        for s, ln in zip(starts, lens):
            num, den = FT._ewma_parts(a[s:s + ln], np.ones(ln), hl)
            want[s:s + ln] = num / den
        assert got.tobytes() == want.tobytes(), (n_slots, n_occ)
        decay = 0.5 ** (1.0 / hl)                                          # the recursion itself, in plain Python floats
        s, ln = int(starts[-1]), int(lens[-1])
        num = den = 0.0
        for i in range(ln):
            num, den = decay * num + float(a[s + i]), decay * den + 1.0
            assert got[s + i] == num / den


def test_explicit_slot_layouts_give_every_bar_size_its_slots():
    t = 1_420_070_400 * 1_000_000_000 + np.arange(5000, dtype=np.int64) * int(900e9)
    how = ((t // HOUR_NS) + 72) % 168                                      # Monday 00:00 UTC = slot 0
    for bs in (0.5, 60.0, 900.0, HOUR, 4 * HOUR, DAY, 7 * DAY):
        assert FT.slot_layout(bs, "hour_of_week") == ("hour_of_week", 168)
        np.testing.assert_array_equal(FT.slot_of(t, bs, "hour_of_week"), how)
        assert FT.slot_layout(bs, "none") is None and (FT.slot_of(t, bs, "none") == -1).all()
        assert np.isnan(FT.slot_halflife_occurrences(bs, 28.0, "none"))
        n_tod = max(1, int(np.ceil(DAY / bs)))
        assert FT.slot_layout(bs, "time_of_day") == ("time_of_day", n_tod)
        sl = FT.slot_of(t, bs, "time_of_day")
        assert sl.min() >= 0 and sl.max() < n_tod
        np.testing.assert_array_equal(sl, (t % DAY_NS) // int(round(bs * 1e9)))
    # the half-life keeps its calendar time in the slot's contributing bars
    assert FT.slot_halflife_occurrences(900.0, 28.0, "hour_of_week") == 16.0          # 4 bars an hour, 4 weeks
    assert FT.slot_halflife_occurrences(HOUR, 28.0, "hour_of_week") == 4.0 == FT.slot_halflife_occurrences(HOUR, 28.0)
    assert FT.slot_halflife_occurrences(DAY, 28.0, "hour_of_week") == 4.0
    assert FT.slot_halflife_occurrences(4 * HOUR, 28.0, "time_of_day") == 28.0
    assert FT.slot_halflife_occurrences(7 * DAY, 28.0, "time_of_day") == 4.0          # one bar a week
    assert FT.slot_halflife_occurrences(900.0, 28.0, "time_of_day") == 28.0 == FT.slot_halflife_occurrences(900.0, 28.0)
    with pytest.raises(ValueError, match="slot_layout"):
        FT.slot_layout(HOUR, "weekly")


@pytest.mark.parametrize("name, layout", [("m15", "hour_of_week"), ("hourly", "time_of_day"), ("hourly", "none"),
                                          ("m15", "auto")])
def test_the_configured_slot_layout_reaches_the_prepared_state_and_the_batch(worlds, name, layout):
    w = worlds[name]
    bs = float(w.panel.bar_seconds)
    fc = dataclasses.replace(w.fcfg, slot_layout=layout)
    p = prepare(w.store, fc)
    assert p.slot_layout == layout and p.slot_season
    assert (p.feature_hash == w.prepared.feature_hash) == (layout == "auto")
    items = pick_items(w, 16)
    d, h = np.array([0, 1, 0, 3]), np.array([1, 1, 24, 100])
    b = build_batch(p, items, w.panel, d, h, w.dcfg, exit_before_ns=None, with_labels=False)
    g = b[FT.SLOT_KEY]
    assert g.shape == (16, 4) and g.dtype == np.float32 and np.isfinite(g).all()
    for i, (sid, k, _) in enumerate(items):
        ps = p.streams[sid]
        np.testing.assert_array_equal(ps.slot_state, slot_state_reference(
            ps.X[:, 0].astype(np.float64), ps.obs, ps.close_time, bs, fc.slot_halflife_days, layout, positive=True))
        want = FT.slot_season_log_g(ps.slot_state, ps.close_time, bs, np.array([k]), d, h, layout=layout)[0]
        np.testing.assert_array_equal(g[i], want.astype(np.float32))
    if layout == "none":
        assert not g.any() and all(np.isnan(ps.slot_state).all() for ps in p.streams.values())
    elif layout == "auto":
        np.testing.assert_array_equal(g, build_batch(w.prepared, items, w.panel, d, h, w.dcfg, exit_before_ns=None,
                                                     with_labels=False)[FT.SLOT_KEY])
    else:
        auto = build_batch(w.prepared, items, w.panel, d, h, w.dcfg, exit_before_ns=None, with_labels=False)[FT.SLOT_KEY]
        assert np.abs(g).sum() > 0 and not np.array_equal(g, auto)
        # the independent definition: G^2 = mean over the label's bars of (level of the bar's slot at k)^2 / m2_k
        sid, k, _ = items[5]
        ps = p.streams[sid]
        bar_ns = int(round(bs * 1e9))
        lv = {}
        for j in range(k + 1):
            if np.isfinite(ps.slot_state[j, 0]):
                lv[int(FT.slot_of(ps.close_time[j], bs, layout))] = ps.slot_state[j, 0]
        for q in range(4):
            sl = [int(FT.slot_of(ps.close_time[k] + i * bar_ns, bs, layout)) for i in range(int(d[q]) + 1, int(d[q] + h[q]) + 1)]
            g2 = np.mean([lv[s] ** 2 / ps.slot_state[k, 1] if s in lv else 1.0 for s in sl])
            assert abs(0.5 * np.log(g2) - g[5, q]) < 1e-6
    # a truncated copy keeps the layout
    from rmf import trainer

    assert trainer.truncate_prepared(p, span(w)[1]).slot_layout == layout


def test_slot_state_of_one_second_bars_is_not_a_python_loop_over_the_slots():
    """1-second bars: 86 400 time-of-day slots.  The vector recursion is bit-identical to the per-slot loop and several
    times faster (loose bound)."""
    k = 180_000
    f0, obs, t = _series(k, 1.0, 8, gaps=False)
    t0 = time.perf_counter()
    got = FT.slot_state_series(f0, obs, t, 1.0, 28.0)
    t_new = time.perf_counter() - t0
    t0 = time.perf_counter()
    slot_state_reference(f0, obs, t, 1.0, 28.0)
    t_old = time.perf_counter() - t0
    want = slot_state_reference(f0, obs, t, 1.0, 28.0, positive=True)
    assert got.tobytes() == want.tobytes()
    assert np.isfinite(got[obs & (np.arange(k) > 13), 0]).all()
    assert t_new < t_old / 3.0, (t_new, t_old)
