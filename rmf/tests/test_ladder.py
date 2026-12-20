"""Multi-resolution variance ladder (``rmf/ladder.py`` standalone).

Synthetic two-resolution world built here: one 15-minute path; the hourly (and 4-hour) bars are aggregated from it.  The
fine stream of the main world begins late, has ~2 % random gaps, a three-hour outage and one late-available bar (the bar
closing with hour ``LATE``); the hourly stream has a two-bar gap.  Contract under test: the L24 identity (bit for bit, also on
a real hourly stream), the direct definition (brute-force loops), the as-of rule across both streams, the late-bar rule,
the presence flag and the fallback, unit conversion, absent rungs, unobserved rows, a vendor disagreement, the prefix
property, source selection, and the schema / requirement helpers.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import meta_for
from rmf import features as FT
from rmf import ladder as LD
from rmf.features import FeatureConfig
from rmf.store import Store, StreamData
from rmf.synthetic import T0_NS

Q, H, H4, DAY = 900.0, 3600.0, 14400.0, 86400.0
Q_NS, H_NS = int(Q * 1e9), int(H * 1e9)
SUB = 4
N_HOURS = 1200
FINE_START, OUT_A, OUT_B, LATE, TGAP = 150, 400, 403, 500, (700, 701)   # hours (0-based; hour i closes at T0 + (i + 1) h)
LATE_DELAY_NS = 20 * 60 * 10**9
ESTIMATORS = ("close", "yang_zhang")
DEFAULT = LD.LADDER_HALFLIFE_SECONDS
R = len(DEFAULT)


def _cfg(est="close", **kw) -> FeatureConfig:
    return FeatureConfig(vol_halflife_bars=20.0, vol_fast_halflife=5.0, vol_slow_halflife=60.0, vol_warmup_bars=10,
                         vol_floor=1e-6, volume_halflife_bars=20.0, clip_ret=10.0, clip_range=10.0, clip_body=10.0,
                         clip_gap=10.0, clip_vol=5.0, clip_vr=3.0, vol_estimator=est, **kw)


def _sd(inst, bs, ct, o, h, l_, c, av=None) -> StreamData:
    ct = np.asarray(ct, dtype=np.int64)
    av = ct.copy() if av is None else np.asarray(av, dtype=np.int64)
    ohlcv = np.column_stack([o, h, l_, c, np.full(ct.shape[0], 1.0e3)]).astype(np.float64)
    return StreamData(inst, float(bs), ct, av, np.zeros(ct.shape[0], dtype=np.int32), ohlcv,
                      np.isfinite(ohlcv[:, :3]).all(axis=1), False, av.copy())


def _path(n, seed=7, bar_ns=Q_NS):
    """A price path of ``n`` bars with slowly varying volatility: (close_time, o, h, l, c)."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    sig = 0.002 * np.exp(0.7 * np.sin(2 * np.pi * i / (96 * 9.0)) + 0.25 * np.sin(2 * np.pi * i / 96.0))
    c = 100.0 * np.exp(np.cumsum(sig * rng.standard_normal(n)))
    o = np.concatenate([[100.0], c[:-1]])
    h = np.maximum(o, c) * (1.0 + 0.0005 * rng.random(n))
    l_ = np.minimum(o, c) * (1.0 - 0.0005 * rng.random(n))
    return T0_NS + (i + 1) * bar_ns, o, h, l_, c


def _agg(p, sub):
    ct, o, h, l_, c = (a.reshape(-1, sub) for a in p)
    return ct[:, -1], o[:, 0], h.max(axis=1), l_.min(axis=1), c[:, -1]


def _take(p, keep):
    return tuple(a[keep] for a in p)


def _cut(sd: StreamData, t_ns: int) -> StreamData:
    """Rows with ``available < t`` (a prefix), copied."""
    n = int(np.searchsorted(sd.available, int(t_ns), side="left"))
    return StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[:n].copy(), sd.available[:n].copy(),
                      sd.revision[:n].copy(), sd.ohlcv[:n].copy(), sd.ohlc_present[:n].copy(), False,
                      sd.available[:n].copy())


def _scaled(sd: StreamData, rows, factor, cols=(0, 1, 2, 3)) -> StreamData:
    ov = sd.ohlcv.copy()
    for col in cols:
        ov[rows, col] = ov[rows, col] * factor
    return replace(sd, ohlcv=ov)


def _reavail(sd: StreamData, av) -> StreamData:
    av = np.asarray(av, dtype=np.int64)
    return replace(sd, available=av, first_avail=av.copy())


@pytest.fixture(scope="module")
def world():
    p = _path(N_HOURS * SUB)
    hourly = _agg(p, SUB)
    clean_fine, clean_tgt = _sd("AAA", Q, *p), _sd("AAA", H, *hourly)
    rng = np.random.default_rng(11)
    keep = rng.random(N_HOURS * SUB) >= 0.02
    for hr in (FINE_START, LATE, TGAP[0]):                    # no random gaps around the special hours
        keep[(hr - 2) * SUB:(hr + 4) * SUB] = True
    keep[:FINE_START * SUB] = False                           # the fine data begins at hour FINE_START
    keep[OUT_A * SUB:OUT_B * SUB] = False                     # outage: hours OUT_A .. OUT_B - 1 have no fine bar
    av = p[0].copy()
    jq = (LATE + 1) * SUB - 1                                 # the fine bar closing with hour LATE comes out late
    av[jq] += LATE_DELAY_NS
    av[jq + 1] = max(av[jq + 1], av[jq])                      # availability is monotone
    fine = _sd("AAA", Q, *_take(p, keep), av=av[keep])
    hkeep = np.ones(N_HOURS, dtype=bool)
    hkeep[list(TGAP)] = False
    tgt = _sd("AAA", H, *_take(hourly, hkeep))
    return {"p": p, "clean_fine": clean_fine, "clean_tgt": clean_tgt, "fine": fine, "tgt": tgt,
            "h4": _sd("AAA", H4, *_agg(p, 16))}


def _k(sd: StreamData, hour: int) -> int:
    """Row of the target bar closing at the end of ``hour``."""
    k = int(np.searchsorted(sd.close_time, T0_NS + (hour + 1) * H_NS))
    assert sd.close_time[k] == T0_NS + (hour + 1) * H_NS
    return k


def _state(tgt_sd, sources, cfg, hls=None):
    return LD.ladder_state_detail(LD.LadderTarget.from_stream(tgt_sd, cfg), sources, cfg, hls)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ----------------------------------------------------------------------------------------- direct definition (loops)
def _homes(tc, ct):
    out = np.zeros(ct.shape[0], dtype=np.int64)
    i = 0
    for n, t in enumerate(ct):
        while i < tc.shape[0] and tc[i] < t:
            i += 1
        out[n] = i
    return out


class _Ref:
    """The module text, written as explicit sums (no recursion, no searchsorted)."""

    def __init__(self, tgt: LD.LadderTarget, sources: dict, cfg, hls):
        self.t, self.cfg, self.hls = tgt, cfg, hls
        self.K = tgt.close_time.shape[0]
        self.src = {}
        for f, sd in sources.items():
            if f < tgt.bar_seconds:
                v = LD.bar_variance(sd, cfg)
                home = _homes(tgt.close_time, sd.close_time)
                adm = (home < self.K) & (sd.available <= tgt.available[np.minimum(home, self.K - 1)])
                self.src[float(f)] = (sd, v, adm & np.isfinite(v))

    def _fine(self, f, T, k):
        sd, v, con = self.src[f]
        t = self.t
        vis = np.flatnonzero((sd.close_time <= t.close_time[k]) & (sd.available <= t.available[k]))
        if vis.size == 0:
            return None
        assert vis[-1] == vis.size - 1                                     # the visible bars are a prefix
        use = vis[con[vis]]
        if use.size == 0 or not sd.close_time[use[-1]] > t.close_time[k] - int(t.bar_seconds * 1e9):
            return None                                                    # not current
        wts = (0.5 ** (1.0 / max(1.0, T / f))) ** (vis[-1] - use).astype(np.float64)
        e = float(np.sum(wts * v[use]) / np.sum(wts))
        return np.log(max(e, self.cfg.vol_floor ** 2) * (t.bar_seconds / f)) - 2.0 * np.log(t.vol[k])

    def _own(self, T, k):
        t = self.t
        i = np.arange(1, k + 1)
        wts = (0.5 ** (1.0 / max(1.0, T / t.bar_seconds))) ** (k - i).astype(np.float64)
        e = float(np.sum(wts * t.bar_var[i]) / np.sum(wts))
        return np.log(max(e, self.cfg.vol_floor ** 2)) - 2.0 * np.log(t.vol[k])

    def row(self, k):
        n = len(self.hls)
        out, used = np.zeros(n + 1), np.zeros(n)
        if not self.t.obs[k]:
            return out, used
        for j, T in enumerate(self.hls):
            for f in sorted(self.src):
                val = self._fine(f, T, k) if f <= T else None
                if val is not None:
                    out[j], used[j] = val, f
                    out[n] = 1.0
                    break
            else:
                if self.t.bar_seconds <= T:
                    out[j], used[j] = self._own(T, k), self.t.bar_seconds
        out[:n] = np.clip(out[:n], -self.cfg.clip_vr, self.cfg.clip_vr)
        return out, used


# ----------------------------------------------------------------------------------------- L24 identity
@pytest.mark.parametrize("est", ESTIMATORS)
@pytest.mark.parametrize("bs", [Q, H, DAY])
@pytest.mark.parametrize("days", [(1.0, 7.0, 30.0), (0.5, 3.0, 10.0)])
def test_without_a_finer_source_the_calendar_rungs_equal_l24_bit_for_bit(est, bs, days):
    cfg = _cfg(est, calendar_har=True, har_halflife_days=days)
    sd = _sd("AAA", bs, *_path(3000, seed=3, bar_ns=int(bs * 1e9)))
    hls = LD.har_identity_halflife_seconds(cfg)
    assert hls == tuple(d * 86400.0 for d in days)
    state, used = _state(sd, None, cfg, hls)
    assert state.dtype == np.float32 and state.shape == (sd.n_rows, 4)
    har = FT.prepare_stream(f"AAA@{bs}", sd, cfg).har_state
    assert (np.abs(har).sum(axis=0) > 0).all()
    if bs > min(hls):
        # the stated limit of the identity: L24 floors a half-life shorter than the bar at one bar, the ladder has no rung
        # with T < b without a finer source (column 0, absent); the rungs with T >= b are still L24's bit for bit
        short = np.array(hls) < bs
        assert short.tolist() == [True, False, False]
        assert (state[:, :3][:, short] == 0).all() and (used[:, short] == 0).all()
        assert _same(np.ascontiguousarray(state[:, :3][:, ~short]), np.ascontiguousarray(har[:, ~short]))
        return
    # (i) the production path
    assert _same(state[:, :3], har)
    # (ii) har_state_series called with the locals of prepare_stream, as LadderTarget documents them
    r = np.full(sd.n_rows, np.nan)
    r[1:] = np.diff(np.log(sd.ohlcv[:, 3]))
    t = LD.LadderTarget.from_stream(sd, cfg)
    bar_var = None if est == "close" else t.bar_var
    assert _same(state[:, :3], FT.har_state_series(r, bar_var, t.vol, bs, t.obs, cfg))
    assert _same(_state(sd, {}, cfg, hls)[0], state)
    assert (state[:, 3] == 0).all() and (used[t.obs] == bs).all() and (used[~t.obs] == 0).all()
    # the standalone inputs are prepare_stream's: observed rows and the standardiser
    ps = FT.prepare_stream(f"AAA@{bs}", sd, cfg)
    assert np.array_equal(t.obs, ps.obs) and _same(t.vol[t.obs].astype(np.float32), ps.vol[ps.obs])


@pytest.mark.slow
@pytest.mark.parametrize("est", ESTIMATORS)
def test_l24_identity_on_a_real_hourly_stream(est):
    """Use the hourly development store (LATROVA_TEST_HOURLY_STORE or data/stores/hourly), only before 2024."""
    import pyarrow.parquet as pq

    root = Path(os.environ.get("LATROVA_TEST_HOURLY_STORE", FT.REPO_ROOT / "data" / "stores" / "hourly"))
    assert (root / "manifest.json").is_file(), f"development store missing: {root}"
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    e = next(x for x in man["streams"] if x["sid"] == "CRYPTO:BTC:USDT@3600.0")
    cut = int(np.datetime64("2024-01-01T00:00:00", "ns").astype(np.int64))
    t = pq.read_table(root / e["file"], filters=[("available", "<", cut)])
    ct = t["close_time"].to_numpy().astype(np.int64)
    sd = _sd(e["instrument_id"], e["bar_seconds"], ct, *(t[c].to_numpy().astype(np.float64)
                                                         for c in ("open", "high", "low", "close")),
             av=t["available"].to_numpy().astype(np.int64))
    assert sd.n_rows > 20_000 and sd.available[-1] < cut
    cfg = _cfg(est, calendar_har=True)
    state, _ = _state(sd, None, cfg, LD.har_identity_halflife_seconds(cfg))
    har = FT.prepare_stream(e["sid"], sd, cfg).har_state
    assert _same(state[:, :3], har) and np.abs(har).sum() > 0 and (state[:, 3] == 0).all()
    # in the default ladder the three calendar rungs are columns 3..5 and the 4-hour rung is new own-stream information
    full, used = _state(sd, None, cfg)
    assert _same(full[:, 3:6], har) and (full[:, 0] == 0).all() and np.abs(full[:, 2]).sum() > 0


# ----------------------------------------------------------------------------------------- definition
@pytest.mark.parametrize("est", ESTIMATORS)
def test_rows_equal_the_direct_definition(world, est):
    cfg = _cfg(est)
    tgt, fine = world["tgt"], world["fine"]
    state, used = _state(tgt, {Q: fine}, cfg)
    assert state.shape == (tgt.n_rows, R + 1) and state.dtype == np.float32 and np.isfinite(state).all()
    ref = _Ref(LD.LadderTarget.from_stream(tgt, cfg), {Q: fine}, cfg, DEFAULT)
    hours = [3, 12, 40, FINE_START - 1, FINE_START, FINE_START + 1, 260, OUT_A - 1, OUT_A, OUT_B - 1, OUT_B, LATE - 1, LATE,
             LATE + 1, LATE + 2, TGAP[0] - 1, TGAP[1] + 1, TGAP[1] + 2, 955, N_HOURS - 1]
    seen = set()
    for hr in hours:
        k = _k(tgt, hr)
        want, wused = ref.row(k)
        np.testing.assert_allclose(state[k], want, rtol=0, atol=2e-5, err_msg=f"hour {hr}")
        np.testing.assert_array_equal(used[k], wused, err_msg=f"hour {hr}")
        seen.add((bool(want[R]), tuple(wused)))
    # the list covers: not observed, no finer data yet (own-stream rungs only), finer data current
    assert seen == {(False, (0.0,) * R), (False, (0.0, H, H, H, H, H)), (True, (Q,) * R)}


def test_a_current_fine_rung_is_the_fine_streams_own_ewma_state(world):
    """Complete on-time fine data: rung_T(k) = 2 log(vol_T of the 15-minute stream at its bar closing with k) + log 4
    - 2 log(vol_k), the 15-minute stream's own ``_vol_from_bar_var`` (bit for bit)."""
    for est in ESTIMATORS:
        cfg = _cfg(est)
        tgt, fine = world["clean_tgt"], world["clean_fine"]
        t = LD.LadderTarget.from_stream(tgt, cfg)
        state, used = _state(tgt, {Q: fine}, cfg)
        vf = LD.bar_variance(fine, cfg)
        jk = (np.arange(tgt.n_rows) + 1) * SUB - 1
        assert np.array_equal(fine.close_time[jk], tgt.close_time)
        for j, T in enumerate(DEFAULT):
            vt = FT._vol_from_bar_var(vf, max(1.0, T / Q), cfg.vol_floor)[jk]
            want = np.clip(2.0 * (np.log(vt) - np.log(t.vol)) + np.log(4.0), -cfg.clip_vr, cfg.clip_vr)
            want = np.where(t.obs, want, 0.0).astype(np.float32)
            assert _same(state[:, j], want)
        assert (state[t.obs, R] == 1).all() and (used[t.obs] == Q).all()


# ----------------------------------------------------------------------------------------- as-of / late bar
@pytest.mark.parametrize("est", ESTIMATORS)
def test_bars_available_after_bar_k_do_not_change_rows_up_to_k(world, est):
    cfg = _cfg(est)
    tgt, fine = world["tgt"], world["fine"]
    base, _ = _state(tgt, {Q: fine}, cfg)
    rng = np.random.default_rng(5)
    for hr in (LATE, 301, TGAP[1] + 1):
        k = _k(tgt, hr)
        a_k = int(tgt.available[k])
        later_f, later_t = fine.available > a_k, tgt.available > a_k
        f2 = _scaled(fine, later_f, np.exp(0.05 * rng.standard_normal(int(later_f.sum()))))
        t2 = _scaled(tgt, later_t, np.exp(0.05 * rng.standard_normal(int(later_t.sum()))))
        new, _ = _state(t2, {Q: f2}, cfg)
        assert _same(new[:k + 1], base[:k + 1])
        assert not np.array_equal(new[k + 1:], base[k + 1:])                # later rows do move
        only_fine, _ = _state(tgt, {Q: f2}, cfg)                            # the fine store alone
        assert _same(only_fine[:k + 1], base[:k + 1]) and not np.array_equal(only_fine[k + 1:], base[k + 1:])
    # at hour LATE the perturbed set includes the fine bar that CLOSES with the hour (available 20 minutes later)
    jq = int(np.flatnonzero(fine.close_time == tgt.close_time[_k(tgt, LATE)])[0])
    assert fine.available[jq] > tgt.available[_k(tgt, LATE)]


@pytest.mark.parametrize("est", ESTIMATORS)
def test_a_late_fine_bar_is_excluded_at_its_bar_and_never_enters_later(world, est):
    cfg = _cfg(est)
    tgt, fine = world["tgt"], world["fine"]
    k = _k(tgt, LATE)
    jq = int(np.flatnonzero(fine.close_time == tgt.close_time[k])[0])
    t = LD.LadderTarget.from_stream(tgt, cfg)
    st = LD.fine_asof(t, fine, cfg)
    # the late bar: not admitted, weight 0; it is the only one; the state at k stops before it, at k + 1 it runs past it
    assert not st.admitted[jq] and st.w[jq] == 0 and st.x[jq] == 0 and st.admitted.sum() == fine.n_rows - 1
    assert st.index[k] == jq - 1 and st.index[k + 1] == jq + SUB and st.current[k] and st.current[k + 1]
    late, _ = _state(tgt, {Q: fine}, cfg)
    assert late[k, R] == 1                                              # three of the hour's four bars are visible
    # the same bar on time is counted at k (and from then on)
    av = fine.available.copy()
    av[jq], av[jq + 1] = fine.close_time[jq], fine.close_time[jq + 1]
    on_time = _reavail(fine, av)
    st2 = LD.fine_asof(t, on_time, cfg)
    assert st2.admitted.all() and st2.index[k] == jq
    ont, _ = _state(tgt, {Q: on_time}, cfg)
    assert _same(ont[:k], late[:k]) and not np.array_equal(ont[k, :R], late[k, :R])
    assert not np.array_equal(ont[k + 1, :R], late[k + 1, :R])          # on time it is part of the state at k + 1 too
    # changing the late bar's prices: rows <= k are bit-equal (it is not visible there) ...
    moved, _ = _state(tgt, {Q: _scaled(fine, [jq], 1.004)}, cfg)
    assert _same(moved[:k + 1], late[:k + 1])
    # ... and rows > k move only through the NEXT fine bar's return (previous close), as in L26
    assert not np.array_equal(moved[k + 1], late[k + 1])
    if est == "yang_zhang":
        # its own variance alone (the high: no other bar reads it) changes NOTHING, at k, at k + 1 or later ...
        hi = _scaled(fine, [jq], 1.02, cols=(1,))
        assert LD.bar_variance(hi, cfg)[jq] != LD.bar_variance(fine, cfg)[jq]
        assert np.array_equal(np.delete(LD.bar_variance(hi, cfg), jq), np.delete(LD.bar_variance(fine, cfg), jq),
                              equal_nan=True)
        assert _same(_state(tgt, {Q: hi}, cfg)[0], late)
        # ... while for the on-time bar the same change moves row k and the rows after it
        ont_hi, _ = _state(tgt, {Q: _scaled(on_time, [jq], 1.02, cols=(1,))}, cfg)
        assert _same(ont_hi[:k], ont[:k]) and not np.array_equal(ont_hi[k], ont[k])
        assert not np.array_equal(ont_hi[k + 1], ont[k + 1])


# ----------------------------------------------------------------------------------------- presence / fallback / zeros
@pytest.mark.parametrize("est", ESTIMATORS)
def test_presence_flag_fallback_and_zero_rows(world, est):
    cfg = _cfg(est)
    tgt, fine = world["tgt"], world["fine"]
    t = LD.LadderTarget.from_stream(tgt, cfg)
    state, used = _state(tgt, {Q: fine}, cfg)
    none, used0 = _state(tgt, None, cfg)
    pres = state[:, R]
    assert set(np.unique(pres)) == {0.0, 1.0}
    # not observed (warm-up): the whole row is 0
    assert (~t.obs).sum() == cfg.vol_warmup_bars + 1 and (state[~t.obs] == 0).all() and (none[~t.obs] == 0).all()
    # before the fine data begins and in the outage: presence 0 and exactly the row of a run without any source
    k0, ka, kb = _k(tgt, FINE_START), _k(tgt, OUT_A), _k(tgt, OUT_B)
    absent = np.zeros(tgt.n_rows, dtype=bool)
    absent[:k0] = True
    absent[ka:kb] = True
    assert (pres[absent] == 0).all() and _same(state[absent], none[absent])
    assert np.array_equal(used[absent], used0[absent])
    # everywhere else (observed) the finer source is current, although ~2 % of its bars are missing
    assert (pres[~absent & t.obs] == 1).all() and (used[~absent & t.obs] == Q).all()
    assert pres[k0] == 1 and pres[ka - 1] == 1 and pres[kb] == 1
    # rungs with T < b: 0 and absent without a current source, non-zero with one
    assert (state[absent, 0] == 0).all() and (none[:, 0] == 0).all() and (used0[:, 0] == 0).all()
    assert (none[:, R] == 0).all() and (used0[t.obs, 1:] == H).all()
    assert (state[~absent & t.obs, 0] != 0).mean() > 0.99
    # a source that is not finer than the target (or bound under the target's own bar size) is ignored
    assert _same(_state(tgt, {H: tgt, 2 * H: _sd("AAA", 2 * H, *_agg(world["p"], 8))}, cfg)[0], none)


def test_constant_variance_gives_zero_rungs_from_every_stream():
    """|r| = sigma on every 15-minute bar; signs (+, +, +, -) inside the hour and of the hours inside the 4-hour bar, so the
    hourly squared return is exactly 4 sigma^2 and the 4-hour one 16 sigma^2: every stream measures the same variance per
    unit time, and every rung is log(1) = 0 after the (b / f) conversion."""
    cfg = _cfg("close")
    n4 = 400
    rng = np.random.default_rng(2)
    pat = np.array([1.0, 1.0, 1.0, -1.0])
    sgn = (np.repeat(rng.choice([-1.0, 1.0], n4), 16) * np.tile(np.repeat(pat, 4), n4) * np.tile(pat, 4 * n4))
    c = 100.0 * np.exp(np.cumsum(0.001 * sgn))
    o = np.concatenate([[100.0], c[:-1]])
    p = (T0_NS + (np.arange(16 * n4) + 1) * Q_NS, o, np.maximum(o, c), np.minimum(o, c), c)
    fine, hourly, h4 = _sd("AAA", Q, *p), _sd("AAA", H, *_agg(p, 4)), _sd("AAA", H4, *_agg(p, 16))
    np.testing.assert_allclose(LD.bar_variance(hourly, cfg)[1:], 4 * 0.001 ** 2, rtol=1e-9)
    np.testing.assert_allclose(LD.bar_variance(h4, cfg)[1:], 16 * 0.001 ** 2, rtol=1e-9)
    for tgt, sources, want_used in [
        (hourly, {Q: fine}, (Q,) * R), (hourly, None, (0.0, H, H, H, H, H)),
        (h4, {Q: fine, H: hourly}, (Q,) * R), (h4, {H: hourly}, (0.0, H, H, H, H, H)), (h4, None, (0.0, 0.0, H4, H4, H4, H4)),
    ]:
        state, used = _state(tgt, sources, cfg)
        obs = LD.LadderTarget.from_stream(tgt, cfg).obs
        assert obs.sum() > 300 and (used[obs] == np.array(want_used, dtype=np.float32)).all()
        assert np.abs(state[obs, :R]).max() < 1e-6
        assert (state[obs, R] == (1.0 if sources else 0.0)).all()


def test_rungs_shorter_than_the_bar_are_absent_without_a_source(world):
    cfg = _cfg()
    for sd, n_absent in ((world["clean_tgt"], 1), (world["h4"], 2), (_sd("AAA", DAY, *_path(900, bar_ns=int(DAY * 1e9))), 3)):
        state, used = _state(sd, None, cfg)
        obs = LD.LadderTarget.from_stream(sd, cfg).obs
        assert (state[:, :n_absent] == 0).all() and (used[:, :n_absent] == 0).all() and (state[:, R] == 0).all()
        assert (np.abs(state[obs, n_absent:R]).sum(axis=0) > 0).all() and (used[obs, n_absent:] == sd.bar_seconds).all()
        sch = LD.ladder_schema(sd.bar_seconds, (), DEFAULT)
        assert [e["exists"] for e in sch] == [False] * n_absent + [True] * (R - n_absent) + [False]
        assert [e["needs_source"] for e in sch[:R]] == [True] * n_absent + [False] * (R - n_absent)


@pytest.mark.parametrize("est", ESTIMATORS)
def test_the_finest_current_source_feeds_a_rung_and_coarser_ones_are_the_fallback(world, est):
    """4-hour target, sources 15 m (begins late, outage, gaps) and 1 h (complete, a two-bar gap)."""
    cfg = _cfg(est)
    h4, fine, hourly = world["h4"], world["fine"], world["tgt"]
    src = {Q: fine, H: hourly}
    state, used = _state(h4, src, cfg)
    t = LD.LadderTarget.from_stream(h4, cfg)
    ref = _Ref(t, src, cfg, DEFAULT)
    kinds = set()
    for k in (5, 20, FINE_START // 4 - 1, FINE_START // 4 + 1, OUT_A // 4, OUT_A // 4 + 1, LATE // 4, TGAP[0] // 4, 290):
        want, wused = ref.row(k)
        np.testing.assert_allclose(state[k], want, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(used[k], wused)
        kinds.add(tuple(wused))
    assert kinds == {(0.0,) * R, (0.0, H, H, H, H, H), (Q,) * R}
    assert (state[t.obs, R] == 1).all()                                 # the hourly source is always current
    early = t.obs & (h4.close_time < fine.close_time[0])
    assert early.sum() > 20 and _same(state[early], _state(h4, {H: hourly}, cfg)[0][early])


# ----------------------------------------------------------------------------------------- vendor disagreement
@pytest.mark.parametrize("est", ESTIMATORS)
def test_a_vendor_disagreement_is_bounded_by_the_clip_and_flagged(world, est):
    cfg = _cfg(est)
    tgt, fine = world["clean_tgt"], world["clean_fine"]
    assert not LD.source_disagreement(tgt, fine).any()
    assert not LD.source_disagreement(world["tgt"], world["fine"]).any()   # gaps / a late bar are not a disagreement
    k = 600
    jq = (k + 1) * SUB - 1
    bad = _scaled(fine, [jq], 1.3, cols=(1, 3))        # the 15-minute archive closes the hour 30 % above the hourly bar
    assert bad.ohlcv[jq, 3] != tgt.ohlcv[k, 3]
    assert np.flatnonzero(LD.source_disagreement(tgt, bad)).tolist() == [k]
    base, _ = _state(tgt, {Q: fine}, cfg)
    state, _ = _state(tgt, {Q: bad}, cfg)
    assert np.isfinite(state).all() and np.abs(state[:, :R]).max() <= cfg.clip_vr
    assert state[k, 0] == np.float32(cfg.clip_vr) and state[k, R] == 1
    assert _same(state[:k], base[:k]) and not np.array_equal(state[k:], base[k:])
    # a non-positive / missing fine price does not crash either: the bar and the next return carry no variance
    hole = replace(fine, ohlcv=np.where(np.arange(fine.n_rows)[:, None] == jq, np.nan, fine.ohlcv),
                   ohlc_present=fine.ohlc_present & (np.arange(fine.n_rows) != jq))
    st, _ = _state(tgt, {Q: hole}, cfg)
    assert np.isfinite(st).all() and np.abs(st[:, :R]).max() <= cfg.clip_vr and _same(st[:k], base[:k])


# ----------------------------------------------------------------------------------------- prefix property
@pytest.mark.parametrize("est", ESTIMATORS)
def test_truncating_both_streams_at_a_time_keeps_the_earlier_rows(world, est):
    cfg = _cfg(est)
    tgt, fine = world["tgt"], world["fine"]
    full, full_used = _state(tgt, {Q: fine}, cfg)
    late_close = int(tgt.close_time[_k(tgt, LATE)])
    cuts = [late_close + 1, late_close + 10 * 60 * 10**9, late_close + LATE_DELAY_NS + 1,
            T0_NS + 77 * H_NS + 1, T0_NS + (FINE_START + 1) * H_NS + Q_NS + 1, T0_NS + (OUT_A + 2) * H_NS + 1,
            T0_NS + (TGAP[1] + 1) * H_NS + 1, T0_NS + 1001 * H_NS + 2 * Q_NS + 1]
    for cut in cuts:
        ts, fs = _cut(tgt, cut), _cut(fine, cut)
        assert 0 < ts.n_rows < tgt.n_rows and fs.n_rows < fine.n_rows
        part, part_used = _state(ts, {Q: fs}, cfg)
        assert _same(part, full[:ts.n_rows]) and _same(part_used, full_used[:ts.n_rows])
    # the cut between the hour's close and the late bar's availability does not hold the late bar at all
    fs = _cut(fine, late_close + 10 * 60 * 10**9)
    assert fs.close_time[-1] == late_close - Q_NS


# ----------------------------------------------------------------------------------------- schema / requirements / stores
def test_column_names_schema_and_requirements():
    assert LD.ladder_halflives() == DEFAULT == (900.0, 3600.0, 14400.0, 86400.0, 604800.0, 2592000.0)
    assert LD.ladder_width() == 7 and LD.ladder_width((86400, 604800)) == 3
    assert LD.ladder_column_names() == ("ladder_900s", "ladder_3600s", "ladder_14400s", "ladder_86400s", "ladder_604800s",
                                        "ladder_2592000s", "ladder_fine_present")
    assert LD.ladder_column_names([450.5, 60]) == ("ladder_450.5s", "ladder_60s", "ladder_fine_present")
    assert LD.ladder_requirements(H, [Q]) == [{"role": "ladder", "bar_seconds": 900.0, "optional": True}]
    assert LD.ladder_requirements(DAY, [H, Q, 60]) == [{"role": "ladder", "bar_seconds": f, "optional": True}
                                                       for f in (60.0, 900.0, 3600.0)]
    assert LD.ladder_requirements(Q, [Q, H]) == [] and LD.ladder_requirements(H, []) == []
    assert LD.ladder_requirements(DAY, [H], halflife_seconds=[900]) == []      # finer than the bar but feeds no rung
    sch = LD.ladder_schema(H, [Q], DEFAULT)
    assert json.loads(json.dumps(sch)) == sch and len(sch) == LD.ladder_width() == R + 1
    assert [e["name"] for e in sch] == list(LD.ladder_column_names())
    assert sch[0]["streams"] == [{"bar_seconds": Q, "role": "ladder", "halflife_bars": 1.0, "unit_factor": 4.0}]
    assert sch[3]["streams"] == [{"bar_seconds": Q, "role": "ladder", "halflife_bars": 96.0, "unit_factor": 4.0},
                                 {"bar_seconds": H, "role": "target", "halflife_bars": 24.0, "unit_factor": 1.0}]
    assert sch[-1] == {"name": "ladder_fine_present", "kind": "presence", "sources": [Q], "exists": True}
    mat = LD.ladder_hash_material({900: "v15", 60.0: "v1"})
    assert mat == {"ladder_halflife_seconds": list(DEFAULT),
                   "ladder_sources": [{"role": "ladder", "bar_seconds": 60.0, "data_version": "v1"},
                                      {"role": "ladder", "bar_seconds": 900.0, "data_version": "v15"}]}
    for bad in ([], [0], [900, -1], [900, 900], [float("nan")], "x"):
        with pytest.raises(ValueError):
            LD.ladder_halflives(bad)
    # None reads the feature config's key once the integrator has added it
    class _C:
        ladder_halflife_seconds = [3600, 86400]
    assert LD.ladder_halflives(None, _C()) == (3600.0, 86400.0) and LD.ladder_halflives(None, _cfg()) == DEFAULT


def test_store_binding_by_instrument_and_bar_size(world):
    cfg = _cfg("yang_zhang")
    tgt, fine = world["tgt"], world["fine"]
    other = replace(world["clean_tgt"], instrument_id="BBB")
    store = Store("h", meta_for("AAA", "BBB"), {f"AAA@{H}": tgt, f"BBB@{H}": other})
    src = Store("q", meta_for("AAA", "CCC"), {f"AAA@{Q}": fine, f"CCC@{Q}": replace(fine, instrument_id="CCC")})
    bound = LD.bind_sources(store, {900: src})
    assert set(bound) == {f"AAA@{H}", f"BBB@{H}"} and bound[f"BBB@{H}"] == {} and bound[f"AAA@{H}"][Q] is fine
    assert LD.bind_sources(store, None) == {f"AAA@{H}": {}, f"BBB@{H}": {}}
    assert LD.bind_sources(src, {900: src}) == {f"AAA@{Q}": {}, f"CCC@{Q}": {}}          # not finer: unbound
    out = LD.prepare_ladder(store, {900: src}, cfg)
    assert _same(out[f"AAA@{H}"], _state(tgt, {Q: fine}, cfg)[0])
    assert _same(out[f"BBB@{H}"], _state(other, None, cfg)[0]) and (out[f"BBB@{H}"][:, R] == 0).all()
    assert LD.ladder_hash_material({900: src})["ladder_sources"][0]["data_version"] == src.data_version
    # refused: a source bound under the wrong bar size, a stream with revisions
    with pytest.raises(ValueError, match="bar_seconds"):
        _state(tgt, {60.0: fine}, cfg)
    # 1.36.0: a revised source enters at its first-release vintage (single-revision data: the same state)
    np.testing.assert_equal(_state(tgt, {Q: replace(fine, has_revisions=True)}, cfg), _state(tgt, {Q: fine}, cfg))
