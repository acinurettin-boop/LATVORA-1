"""Forecast ledger (rmf/ledger.py).  Hand-made stores for the rules, a tiny CPU net for the
round trip against ``api.predict``.  Every clock is simulated: the ledger takes its own clock as an argument."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pandas as pd
import pytest

from conftest import meta_for, mk_bars
from rmf import api, trainer
from rmf import dist as D
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.calibration import CalibratedMixture
from rmf.config import iso_to_ns, load_defaults
from rmf.features import FeatureConfig, prepare
from rmf.forecast import Forecast, return_start_text
from rmf.forecast_distribution import PITPool
from rmf.ids import MetaTable, stream_id
from rmf.labels import LabelConfig, label
from rmf import forecast_key as FK
from rmf.ledger import (CLASS_LIVE, CLASS_LIVE_UNVERIFIED, CLASS_RETRO, LEDGER_SCHEMA, LEDGER_SCHEMA_V1,
                        ForecastKeyConflict, IssueRejected, Ledger, LedgerError, SettleRejected, _ddl)
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_latvora_v2 import DAY, DAY_NS, WEIGHTS, _train_cfg

T0 = iso_to_ns("2021-03-01T00:00:00+00:00")
N = 60
MINUTE = 60 * 10**9
LAG = 5 * MINUTE                               # hand-made bars become available five minutes after they close
SA, SB = stream_id("AAA", DAY), stream_id("BBB", DAY)
LEVELS = load_defaults()["calibration"]["coverage_levels"]


class Clock:
    def __init__(self, now: int):
        self.now = int(now)

    def __call__(self) -> int:
        return self.now


def _closes(seed: int, n: int = N) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(0.01 * np.random.default_rng(seed).standard_normal(n)))


def _frame(iid: str, closes, close_times=None) -> pd.DataFrame:
    ct = T0 + (np.arange(len(closes), dtype=np.int64) + 1) * DAY_NS if close_times is None else close_times
    return mk_bars(closes, ct, bar_seconds=DAY, iid=iid, available_lag_ns=LAG)


def _store(frames, name: str = "hand") -> Store:
    df = pd.concat(frames, ignore_index=True)
    return Store.build(df, meta_for(*sorted(set(df["instrument_id"]))), name=name)


def _fc(store: Store, sid: str, k: int, d: int, h: int, *, tag: str = "hand", **over) -> Forecast:
    """A hand-made OK forecast whose reference bar is bar ``k`` of ``sid`` (as-of = that bar's availability)."""
    sd = store.data(sid)
    asof = int(sd.available[k])
    f = Forecast(
        forecast_id=f"{tag}:{sid}:{asof}:{d}:{h}", model_id=f"model-{tag}", data_version=store.data_version, label_version="lv",
        scope_version="sv", calibration_version="cv", target_stream=sid, asof=asof, issued_at=asof,
        last_target_event_time=int(sd.close_time[k]), reference_price=float(sd.ohlcv[k, 3]),
        reference_time=int(sd.close_time[k]), currency="USD", return_start=return_start_text(d), d=d, h=h,
        horizon_nominal_seconds=DAY * h, clock="target_bars", status="OK", n_context_pooled=1, n_context_attended=1,
        selection_method="all", selection_hash="abc", context_contract="ctx-v1:86400.0;pair=anchor",
        weights=[0.7, 0.3], loc=[0.001, -0.002], scale=[0.01 * h ** 0.5, 0.03 * h ** 0.5], warnings=["UNVALIDATED_COMBINATION"])
    return dataclasses.replace(f, **over)


def _issue_live(led: Ledger, clock: Clock, f: Forecast) -> Forecast:
    """Issue ``f`` one minute after its as-of, as a live forecast (the ledger clock is the forecaster's clock)."""
    clock.now = f.asof + MINUTE
    f = dataclasses.replace(f, issued_at=clock.now)
    assert led.issue(f, issued_mode="live") == f.forecast_id
    return f


def _dump(path) -> dict:
    con = sqlite3.connect(str(path))
    try:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                for t in ("ledger_meta", "forecasts", "outcomes", "rejections")}
    finally:
        con.close()


def _row_scores(f: Forecast, y: float) -> dict:
    """Scores of one forecast from ``rmf.dist`` directly (independent of the ledger's padded arrays)."""
    lg, mu, sg, yy = np.log(np.asarray(f.weights))[None], np.asarray(f.loc)[None], np.asarray(f.scale)[None], np.array([y])
    return {"crps": float(D.gmm_crps_np(lg, mu, sg, yy)[0]), "nll": float(D.gmm_nll_np(lg, mu, sg, yy)[0]),
            "pit": float(D.gmm_cdf_np(lg, mu, sg, yy)[0]), "p_up": float(D.gmm_prob_above_np(lg, mu, sg, np.zeros(1))[0]),
            "mean": float(D.gmm_mean_np(lg, mu, sg)[0]), "std": float(np.sqrt(D.gmm_var_np(lg, mu, sg)[0]))}


def _check_cell(cell: dict, rows: list, levels=LEVELS) -> None:
    """``rows`` = [(Forecast, realised log-return, standardiser or None)]: the cell must be exactly their statistics."""
    s = [_row_scores(f, y) for f, y, _ in rows]
    ys = np.array([y for _, y, _ in rows])
    pit = np.array([x["pit"] for x in s])
    assert cell["n"] == len(rows)
    assert cell["crps"] == pytest.approx(np.mean([x["crps"] for x in s]), rel=1e-12)
    assert cell["nll"] == pytest.approx(np.mean([x["nll"] for x in s]), rel=1e-12)
    np.testing.assert_allclose(np.sort(cell["pit"]), np.sort(pit), rtol=1e-12)     # row order: see the settled_rows test
    for L in levels:
        lo, hi = (1 - L) / 2, 1 - (1 - L) / 2
        assert cell["coverage"][repr(float(L))] == pytest.approx(np.mean((pit >= lo) & (pit <= hi)))
    assert cell["dir_hit_rate"] == pytest.approx(np.mean([(x["p_up"] > 0.5) == (y > 0) for x, y in zip(s, ys)]))
    assert cell["dir_brier"] == pytest.approx(np.mean([(x["p_up"] - (y > 0)) ** 2 for x, y in zip(s, ys)]))
    assert cell["mean_pred_log_return"] == pytest.approx(np.mean([x["mean"] for x in s]), rel=1e-12, abs=1e-15)
    assert cell["mean_realized_log_return"] == pytest.approx(ys.mean(), rel=1e-12, abs=1e-15)
    sc = [x["crps"] / z for x, (_, _, z) in zip(s, rows) if z is not None]
    assert cell["n_scrps"] == len(sc)
    if sc:
        assert cell["scrps"] == pytest.approx(np.mean(sc), rel=1e-5)
    else:
        assert cell["scrps"] is None


@pytest.fixture(scope="module")
def hand() -> Store:
    return _store([_frame("AAA", _closes(1)), _frame("BBB", _closes(2))])


@pytest.fixture(scope="module")
def hand_prep(hand, cfg_default):
    return prepare(hand, FeatureConfig.from_config(cfg_default))


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
def ledger(tmp_path, clock):
    with Ledger(tmp_path / "ledger.sqlite", clock=clock) as led:
        yield led


def _end(store: Store) -> int:
    return max(int(store.data(s).available[-1]) for s in store.streams)


# ------------------------------------------------------------------------------------------------- file and schema
def test_schema_version_is_recorded_and_a_reopened_ledger_keeps_its_rows(tmp_path, hand, clock):
    path = tmp_path / "l.sqlite"
    with Ledger(path, clock=clock) as led:
        assert led.schema_version == LEDGER_SCHEMA
        f = _issue_live(led, clock, _fc(hand, SA, 20, 0, 1))
        clock.now = _end(hand)
        o = led.settle(f.forecast_id, hand)
    with Ledger(path, clock=clock, must_exist=True) as led:
        assert led.schema_version == LEDGER_SCHEMA
        got = led.forecast(f.forecast_id)
        assert got.forecast == f and got.issued_mode == "live" and got.recorded_at == f.asof + MINUTE
        assert led.outcome(f.forecast_id) == o and led.pending() == []
    with pytest.raises(LedgerError):
        Ledger(tmp_path / "missing.sqlite", must_exist=True)
    other = tmp_path / "other.sqlite"
    con = sqlite3.connect(str(other))
    con.execute("CREATE TABLE forecasts (forecast_id TEXT)")
    con.commit()
    con.close()
    with pytest.raises(LedgerError, match="integrity"):
        Ledger(other)


def test_failed_commit_rolls_back_so_the_same_ledger_can_retry(ledger, clock, hand):
    forecast = _fc(hand, SA, 20, 0, 1)
    clock.now = forecast.issued_at
    ledger._con.execute("PRAGMA busy_timeout = 0")
    reader = sqlite3.connect(ledger.path, isolation_level=None)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM forecasts").fetchone()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            ledger.issue(forecast, issued_mode="live")
    finally:
        reader.close()

    assert ledger.forecast(forecast.forecast_id) is None
    assert ledger.issue(forecast, issued_mode="live") == forecast.forecast_id


def test_a_ledger_whose_append_only_trigger_was_removed_does_not_open(tmp_path, clock):
    path = tmp_path / "l.sqlite"
    Ledger(path, clock=clock).close()
    con = sqlite3.connect(str(path))
    con.execute("DROP TRIGGER outcomes_no_update")
    con.commit()
    con.close()
    with pytest.raises(LedgerError, match="outcomes_no_update"):
        Ledger(path, clock=clock)


def v1_ledger_file(path) -> None:
    """A ledger file as release 1.0.0 wrote it (``rmf-ledger/v1``: its schema objects verbatim, its meta rows), empty."""
    con = sqlite3.connect(str(path), isolation_level=None)
    try:
        con.execute("BEGIN")
        for sql in _ddl(LEDGER_SCHEMA_V1).values():
            con.execute(sql)
        con.execute("INSERT INTO ledger_meta (key, value) VALUES ('schema_version', ?)", (LEDGER_SCHEMA_V1,))
        con.execute("INSERT INTO ledger_meta (key, value) VALUES ('created_at_ns', '0')")
        con.execute("COMMIT")
    finally:
        con.close()


# ------------------------------------------------------------------------------------------------- immutability
@pytest.mark.parametrize("schema", ["v2", "v1"])
def test_forecasts_and_outcomes_cannot_be_updated_deleted_or_replaced(tmp_path, hand, clock, schema):
    path = tmp_path / "l.sqlite"
    if schema == "v1":
        v1_ledger_file(path)
    with Ledger(path, clock=clock) as led:
        assert led.schema_version == (LEDGER_SCHEMA if schema == "v2" else LEDGER_SCHEMA_V1)
        a = _issue_live(led, clock, _fc(hand, SA, 20, 0, 1))
        b = _issue_live(led, clock, _fc(hand, SA, 21, 0, 1, reference_price=1.0))       # will be refused at settlement
        clock.now = _end(hand)
        led.settle(a.forecast_id, hand)
        with pytest.raises(SettleRejected):
            led.settle(b.forecast_id, hand)
    before = _dump(path)
    assert len(before["forecasts"]) == 2 and len(before["outcomes"]) == 1 and len(before["rejections"]) == 1
    statements = []
    for t, col in (("forecasts", "model_id"), ("outcomes", "realized_log_return"), ("rejections", "reason"),
                   ("ledger_meta", "value")):
        statements += [f"UPDATE {t} SET {col} = 0", f"DELETE FROM {t}", f"INSERT OR REPLACE INTO {t} SELECT * FROM {t}",
                       f"REPLACE INTO {t} SELECT * FROM {t}"]
    statements += [
        "INSERT INTO ledger_meta VALUES ('schema_version', 'x') ON CONFLICT(key) DO UPDATE SET value = 'x'",
        f"UPDATE outcomes SET realized_log_return = 0.5 WHERE forecast_id = '{a.forecast_id}'",
        f"DELETE FROM forecasts WHERE forecast_id = '{b.forecast_id}'",
    ]
    con = sqlite3.connect(str(path))                       # a plain connection: the rule lives in the file, not in rmf code
    try:
        for sql in statements:
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                con.execute(sql)
            con.rollback()
        ghost = "'ghost'" if schema == "v1" else "'k:ghost', 'ghost'"          # v2: row_key, forecast_id
        with pytest.raises(sqlite3.IntegrityError, match="never issued"):       # an outcome needs its forecast
            con.execute(f"INSERT INTO outcomes SELECT {ghost}, evidence_kind, evidence_source, evidence_data_version, "
                        "same_data_version, bar_seconds, ref_k, ref_bar_close_ns, ref_close, entry_bar_close_ns, "
                        "entry_available_ns, entry_close, exit_bar_close_ns, exit_available_ns, exit_due_ns, exit_close, "
                        "realized_log_return, standardiser, standardiser_rule, received_at_ns, recorded_at_ns FROM outcomes")
        con.rollback()
    finally:
        con.close()
    assert _dump(path) == before
    with Ledger(path, clock=clock) as led:                 # ... and the ledger's own connection is bound by the same rule
        for sql in ("UPDATE forecasts SET d = 3", "DELETE FROM outcomes"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                led._con.execute(sql)
    assert _dump(path) == before


# ------------------------------------------------------------------------------------------------- issue
def test_issue_stores_the_canonical_forecast_exactly(ledger, clock, hand):
    f = _fc(hand, SB, 30, 1, 2, weights=[0.2, 0.5, 0.3], loc=[1e-3, -0.123456789012345678, 0.0], scale=[0.011, 0.02, 1 / 3])
    f = _issue_live(ledger, clock, f)
    got = ledger.forecast(f.forecast_id)
    assert got.forecast == f and got.forecast.weights == [0.2, 0.5, 0.3] and got.forecast.scale[2] == 1 / 3     # bit-exact
    assert got.issued_mode == "live" and got.extra_warnings == () and got.recorded_at == clock.now
    assert ledger.pending() == [f.forecast_id] and ledger.outcome(f.forecast_id) is None
    assert ledger.forecast("nope") is None


def test_only_ok_forecasts_with_a_distribution_are_issued(ledger, clock, hand):
    clock.now = _end(hand)
    ok = _fc(hand, SA, 20, 0, 1)
    blank = dict(weights=None, loc=None, scale=None)
    cases = [
        (dataclasses.replace(ok, status="UNKNOWN_TARGET", **blank), "live", "status_not_ok"),
        (dataclasses.replace(ok, status="INSUFFICIENT_HISTORY", **blank), "retrospective", "status_not_ok"),
        (dataclasses.replace(ok, **blank), "live", "invalid_forecast"),                          # OK without distribution
        (dataclasses.replace(ok, weights=[0.7, 0.2]), "live", "invalid_forecast"),               # weights do not sum to 1
        (dataclasses.replace(ok, scale=[0.01, 0.0]), "live", "invalid_forecast"),
        (dataclasses.replace(ok, loc=[0.0]), "live", "invalid_forecast"),
        (dataclasses.replace(ok, reference_price=float("nan")), "live", "invalid_forecast"),
        (dataclasses.replace(ok, h=0), "live", "invalid_forecast"),
        (dataclasses.replace(ok, d=-1), "live", "invalid_forecast"),
        (dataclasses.replace(ok, forecast_id=""), "live", "invalid_forecast"),
        (ok, None, "issued_mode"),                                                               # a bare Forecast has no mode
        (ok, "paper", "issued_mode"),
        (dataclasses.replace(ok, issued_at=ok.asof - 1), "live", "issue_time"),
        (dataclasses.replace(ok, issued_at=clock.now + 1), "live", "issue_time"),               # dated after the ledger clock
        (dataclasses.replace(ok, reference_time=ok.asof + 1, last_target_event_time=ok.asof + 1), "live", "issue_time"),
        ({"forecast_id": "x"}, "live", "invalid_forecast"),
    ]
    for obj, mode, reason in cases:
        with pytest.raises(IssueRejected) as exc:
            ledger.issue(obj, issued_mode=mode)
        assert exc.value.reason == reason
    assert ledger.pending() == [] and ledger.metrics()["counts"]["issued"] == {"live": 0, "retrospective": 0}
    assert ledger.issue(ok, issued_mode="retrospective") == ok.forecast_id


def test_a_duplicate_forecast_id_is_always_refused_and_the_first_row_stands(ledger, clock, hand):
    f = _issue_live(ledger, clock, _fc(hand, SA, 20, 0, 1))
    first = ledger.forecast(f.forecast_id)
    clock.now += DAY_NS
    for again in (f, dataclasses.replace(f, loc=[0.5, 0.5]), dataclasses.replace(f, issued_at=clock.now)):
        for mode in ("live", "retrospective"):
            with pytest.raises(IssueRejected) as exc:
                ledger.issue(again, issued_mode=mode)
            assert exc.value.reason == "duplicate_forecast_id"
    assert ledger.forecast(f.forecast_id) == first and ledger.pending() == [f.forecast_id]


# ------------------------------------------------------------------------------------------------- keyed rows (1.1)
def _key(tag: str, d: int = 0, h: int = 1) -> str:
    return FK.key_of(FK.digest_hex("test", tag), d, h)


def test_legacy_pit_mass_drift_row_reissues_without_replacing_its_bytes(tmp_path, hand):
    a = CalibratedMixture([[1.]], [[-.02]], [[.01]], [0., .5, 1.], [[0., .2, 1.]])
    b = CalibratedMixture([[1.]], [[.035]], [[.02]])
    pool = PITPool([a, b], [.25, .75])
    # Create the kind of persisted wire a previous reader could yield.
    pool.weights = tuple(weight * 1.000001 for weight in pool.weights)
    f = _fc(hand, SA, 20, 0, 1, forecast_key=_key("PIT-mass"), weights=None, loc=None,
            scale=None, pit_pool=pool)
    path = tmp_path / "legacy-pit-mass.sqlite"
    with Ledger(path, clock=lambda: f.issued_at) as first:
        assert first.issue(f, issued_mode="retrospective") == f.forecast_key
    before = _dump(path)
    with Ledger(path, clock=lambda: f.issued_at, must_exist=True) as ledger:
        loaded = ledger.forecast(f.forecast_key).forecast
        assert loaded.pit_pool.cdf(np.array([100.]))[0] == pytest.approx(1., abs=2e-15, rel=0.)
        assert ledger.issue(loaded, issued_mode="retrospective") == f.forecast_key
        changed = dataclasses.replace(loaded, pit_pool=PITPool([a, b], [.4, .6]))
        with pytest.raises(ForecastKeyConflict):
            ledger.issue(changed, issued_mode="retrospective")
    assert _dump(path) == before


def test_keyed_rows_are_idempotent_on_the_key_and_a_conflict_is_typed(ledger, clock, hand):
    f = _fc(hand, SA, 20, 0, 1, forecast_key=_key("a"))
    clock.now = f.asof + MINUTE
    f = dataclasses.replace(f, issued_at=clock.now)
    assert ledger.issue(f, issued_mode="live") == f.forecast_key
    first = ledger.forecast(f.forecast_key)
    assert first.forecast == f and first.ref == f.forecast_key and ledger.forecast(f.forecast_id) == first
    # the same key and distribution again (later, other mode): nothing is written, the first record stands
    clock.now += DAY_NS
    for mode in ("live", "retrospective"):
        assert ledger.issue(dataclasses.replace(f, issued_at=clock.now), issued_mode=mode) == f.forecast_key
    assert ledger.forecast(f.forecast_key) == first and ledger.pending() == [f.forecast_key]
    permuted = dataclasses.replace(f, weights=f.weights[::-1], loc=f.loc[::-1], scale=f.scale[::-1])
    assert ledger.issue(permuted, issued_mode="live") == f.forecast_key
    # the same key with another distribution, or under another forecast_id: refused, typed, nothing written
    for bad in (dataclasses.replace(f, loc=[0.5, 0.5]), dataclasses.replace(f, scale=[0.02, 0.03]),
                dataclasses.replace(f, forecast_id="another-id")):
        with pytest.raises(ForecastKeyConflict) as exc:
            ledger.issue(bad, issued_mode="live")
        assert exc.value.reason == "forecast_key_conflict" and isinstance(exc.value, IssueRejected)
    assert ledger.forecast(f.forecast_key) == first and len(ledger.pending()) == 1
    with pytest.raises(IssueRejected) as exc:
        ledger.issue(dataclasses.replace(f, forecast_key="not-a-key"), issued_mode="live")
    assert exc.value.reason == "invalid_forecast"


def test_another_key_under_the_same_forecast_id_is_another_row_and_settles_on_its_key(ledger, clock, hand):
    a = _fc(hand, SA, 20, 0, 1, forecast_key=_key("info-1"))
    b = dataclasses.replace(a, forecast_key=_key("info-2"), loc=[0.002, -0.001])      # other information, one id
    for f in (a, b):
        clock.now = f.asof + MINUTE
        assert ledger.issue(dataclasses.replace(f, issued_at=clock.now), issued_mode="live") == f.forecast_key
    assert a.forecast_id == b.forecast_id and sorted(ledger.pending()) == sorted([a.forecast_key, b.forecast_key])
    # an unkeyed forecast under that id is refused (the v1 rule: its id does not say which information it used)
    with pytest.raises(IssueRejected) as exc:
        ledger.issue(dataclasses.replace(a, forecast_key=None, issued_at=clock.now), issued_mode="live")
    assert exc.value.reason == "duplicate_forecast_id"
    clock.now = _end(hand)
    # the forecast_id names two rows: refused with its reason; each key settles its own row
    with pytest.raises(SettleRejected) as exc:
        ledger.settle(a.forecast_id, hand)
    assert exc.value.reason == "ambiguous_forecast_id"
    with pytest.raises(SettleRejected):
        ledger.forecast(a.forecast_id)
    oa, ob = ledger.settle(a.forecast_key, hand), ledger.settle(b.forecast_key, hand)
    assert oa.forecast_key == a.forecast_key and ob.forecast_key == b.forecast_key and oa.ref == a.forecast_key
    assert oa.forecast_id == ob.forecast_id == a.forecast_id and oa.truth() == ob.truth()
    assert ledger.outcome(a.forecast_key) == oa and ledger.pending() == []
    feed = ledger.settled_rows(evidence="live")[(0, 1)]
    assert sorted(feed["forecast_key"]) == sorted([a.forecast_key, b.forecast_key]) == sorted(feed["ref"])
    assert list(feed["forecast_id"]) == [a.forecast_id] * 2 and feed["loc"].tolist() != [a.loc, a.loc]
    assert ledger.metrics()["classes"]["live"]["overall"]["n"] == 2


def test_an_unkeyed_row_cannot_be_shadowed_by_a_keyed_issue(ledger, clock, hand):
    f = _fc(hand, SA, 20, 0, 1)
    clock.now = f.asof + MINUTE
    f = dataclasses.replace(f, issued_at=clock.now)
    ledger.issue(f, issued_mode="live")
    with pytest.raises(IssueRejected, match="without a forecast_key"):
        ledger.issue(dataclasses.replace(f, forecast_key=_key("shadow")), issued_mode="live")
    assert ledger.pending() == [f.forecast_id]
    clock.now = _end(hand)
    assert ledger.settle(f.forecast_id, hand).forecast_id == f.forecast_id


def test_a_ledger_written_by_release_1_0_0_opens_and_keeps_the_v1_rules(tmp_path, clock, hand):
    # the v1 schema objects are exactly those of release 1.0.0 (digest of their normalised SQL, taken from 1.0.0's code)
    norm = {k: " ".join(v.split()) for k, v in _ddl(LEDGER_SCHEMA_V1).items()}
    assert hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest() == \
        "add07eb9f9792c1961d07bb1cc44f4e304c6e2734937ed60cf1d573b97683150"
    path = tmp_path / "v1.sqlite"
    v1_ledger_file(path)

    def names():
        con = sqlite3.connect(str(path))
        try:
            return sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master").fetchall())
        finally:
            con.close()

    objects = names()
    keyed = _fc(hand, SA, 20, 0, 1, forecast_key=_key("v1"))
    plain = _fc(hand, SB, 21, 0, 1)
    with Ledger(path, clock=clock) as led:
        assert led.schema_version == LEDGER_SCHEMA_V1 and not led.keyed
        for f in (keyed, plain):
            clock.now = f.asof + MINUTE
            assert led.issue(dataclasses.replace(f, issued_at=clock.now), issued_mode="live") == f.forecast_id
        with pytest.raises(IssueRejected) as exc:               # v1: an id already recorded is refused, keyed or not
            led.issue(dataclasses.replace(keyed, issued_at=clock.now), issued_mode="live")
        assert exc.value.reason == "duplicate_forecast_id"
        assert led.forecast(keyed.forecast_id).forecast.forecast_key is None        # a v1 file stores no key
        clock.now = _end(hand)
        assert sorted(led.settle_due(hand)["settled"]) == sorted([keyed.forecast_id, plain.forecast_id])
        assert led.outcome(keyed.forecast_id).forecast_key is None
        feed = led.settled_rows()[(0, 1)]
        assert list(feed["forecast_key"]) == [None, None] and sorted(feed["ref"]) == sorted(feed["forecast_id"])
        assert led.metrics()["counts"]["settled"]["live"] == 2
    with Ledger(path, clock=clock, must_exist=True) as led:     # reopened: still v1, nothing was added to the file
        assert led.schema_version == LEDGER_SCHEMA_V1 and len(led.settled_rows()[(0, 1)]["y"]) == 2
    assert names() == objects
    new = tmp_path / "new.sqlite"                                # a new file is v2
    with Ledger(new, clock=clock) as led:
        assert led.schema_version == LEDGER_SCHEMA and led.keyed


# ------------------------------------------------------------------------------------------------- due rule / settle
def test_settle_derives_the_label_from_verified_store_bars(ledger, clock, hand, hand_prep, cfg_default):
    lcfg = LabelConfig.from_config(cfg_default)
    fs = [_issue_live(ledger, clock, _fc(hand, sid, k, d, h))
          for sid, k, d, h in ((SA, 5, 0, 1), (SA, 20, 0, 1), (SA, 21, 1, 1), (SB, 22, 0, 3), (SB, 23, 2, 5))]
    clock.now = _end(hand)
    for f in fs:
        o = ledger.settle(f.forecast_id, hand)
        ps, sd = hand_prep.streams[f.target_stream], hand.data(f.target_stream)
        k = int(np.searchsorted(sd.available, f.asof, side="right") - 1)
        y, valid, exit_av = label(ps, k, f.d, f.h, lcfg)                       # the label code path of training / scoring
        assert valid and o.realized_log_return == y
        assert o.realized_log_return == pytest.approx(np.log(sd.ohlcv[k + f.d + f.h, 3] / sd.ohlcv[k + f.d, 3]), abs=1e-15)
        assert (o.ref_k, o.ref_bar_close, o.ref_close) == (k, int(sd.close_time[k]), f.reference_price)
        assert (o.entry_bar_close, o.entry_close) == (int(sd.close_time[k + f.d]), float(sd.ohlcv[k + f.d, 3]))
        assert (o.exit_bar_close, o.exit_close) == (int(sd.close_time[k + f.d + f.h]), float(sd.ohlcv[k + f.d + f.h, 3]))
        assert o.exit_due == o.exit_available == exit_av == int(sd.available[k + f.d + f.h])
        assert o.entry_available == int(sd.available[k + f.d]) and o.bar_seconds == DAY
        assert (o.evidence_kind, o.evidence_source, o.evidence_data_version) == ("store", "hand", hand.data_version)
        assert o.same_data_version and o.received_at == o.recorded_at == clock.now
        if k >= cfg_default["feature"]["vol_warmup_bars"]:                     # the volatility standardiser vol_k sqrt(h)
            assert o.standardiser == pytest.approx(float(ps.vol[k]) * np.sqrt(f.h), rel=1e-6)
        else:
            assert o.standardiser is None and not np.isfinite(ps.vol[k])
        assert ledger.outcome(f.forecast_id) == o
    assert ledger.pending() == [] and ledger.rejections() == []


def test_the_caller_cannot_supply_a_return_or_settle_without_a_store(ledger, clock, hand):
    f = _issue_live(ledger, clock, _fc(hand, SA, 20, 0, 1))
    clock.now = _end(hand)
    with pytest.raises(TypeError):
        ledger.settle(f.forecast_id, hand, realized_log_return=0.5)
    with pytest.raises(TypeError):
        ledger.settle(f.forecast_id, hand, None, 0.5)
    sd = hand.data(SA)
    bars = {"source": "me", "data_version": hand.data_version, "bars": [(int(sd.close_time[21]), int(sd.available[21]), 1.0)]}
    for evidence in (None, bars, 0.5, "store"):
        with pytest.raises(SettleRejected) as exc:
            ledger.settle(f.forecast_id, evidence)
        assert exc.value.reason == "unsupported_evidence"
    with pytest.raises(SettleRejected) as exc:
        ledger.settle("never-issued", hand)
    assert exc.value.reason == "unknown_forecast"
    assert ledger.outcome(f.forecast_id) is None and ledger.pending() == [f.forecast_id]
    assert [r["reason"] for r in ledger.rejections()] == ["unsupported_evidence", "unknown_forecast"]   # one record per reason


def test_due_is_the_availability_of_the_exit_bar_not_a_nominal_time(ledger, clock):
    idx = np.arange(N, dtype=np.int64)
    ct = T0 + (idx + 1) * DAY_NS + np.where(idx >= 30, 4 * DAY_NS, 0)          # the market is closed for four days after bar 29
    closes = _closes(5)
    gap = _store([_frame("GAP", closes, ct)], name="gap")
    sid = stream_id("GAP", DAY)
    f = _issue_live(ledger, clock, _fc(gap, sid, 29, 0, 1))
    exit_av = int(gap.data(sid).available[30])
    assert exit_av - f.asof == 5 * DAY_NS and f.horizon_nominal_seconds == DAY
    assert ledger.due_at(f.forecast_id, gap) == exit_av
    short = _store([_frame("GAP", closes[:30], ct[:30])], name="gap-short")     # evidence that ends at the reference bar
    assert ledger.due_at(f.forecast_id, short) is None
    clock.now = exit_av + DAY_NS
    for evidence, when in ((gap, f.asof + 2 * DAY_NS),       # twice the nominal horizon has passed: the bar does not exist yet
                           (gap, exit_av - 1),               # one nanosecond before the exit bar is available
                           (short, None)):                   # the evidence does not contain the exit bar at all
        with pytest.raises(SettleRejected) as exc:
            ledger.settle(f.forecast_id, evidence, when)
        assert exc.value.reason == "not_due"
        assert ledger.settle_due(evidence, when) == {"settled": [], "not_due": [f.forecast_id], "no_evidence": [],
                                                     "rejected": {}}
    with pytest.raises(SettleRejected) as exc:                # nobody can have received evidence after "now"
        ledger.settle(f.forecast_id, gap, clock.now + 1)
    assert exc.value.reason == "received_at_after_ledger_clock"
    with pytest.raises(SettleRejected):
        ledger.settle_due(gap, clock.now + 1)
    assert ledger.outcome(f.forecast_id) is None
    o = ledger.settle(f.forecast_id, gap, exit_av)            # exactly at the availability instant: due
    assert o.exit_due == o.received_at == exit_av and o.recorded_at == clock.now
    assert o.realized_log_return == pytest.approx(np.log(closes[30] / closes[29]), abs=1e-15)


def test_settlement_waits_for_the_received_exit_bar(ledger, clock):
    frame = _frame("LATE", _closes(5))
    published = int(frame.iloc[21].available_at)
    frame.loc[21, "received_at"] = receipt = published + MINUTE
    store = _store([frame], name="late-exit")
    sid = stream_id("LATE", DAY)
    f = _issue_live(ledger, clock, _fc(store, sid, 20, 0, 1))
    clock.now = receipt
    assert ledger.due_at(f.forecast_id, store) == receipt
    with pytest.raises(SettleRejected) as exc:
        ledger.settle(f.forecast_id, store, published)
    assert exc.value.reason == "not_due"
    assert ledger.settle(f.forecast_id, store, receipt).exit_available == receipt


def test_settling_twice_never_writes_and_a_different_truth_is_refused(ledger, clock, hand):
    f = _issue_live(ledger, clock, _fc(hand, SA, 20, 0, 2))
    clock.now = _end(hand)
    first = ledger.settle(f.forecast_id, hand)
    before = _dump(ledger.path)
    clock.now += 30 * DAY_NS
    assert ledger.settle(f.forecast_id, hand) == first                 # same truth: the stored record, nothing written
    assert ledger.settle(f.forecast_id, hand, first.received_at + 1) == first
    assert ledger.settle_due(hand)["settled"] == [] and _dump(ledger.path) == before
    c = _closes(1)
    c[22] *= 1.01                                                      # the exit bar's close was rewritten
    rewritten = _store([_frame("AAA", c), _frame("BBB", _closes(2))], name="rewritten")
    for _ in range(2):
        with pytest.raises(SettleRejected) as exc:
            ledger.settle(f.forecast_id, rewritten)
        assert exc.value.reason == "conflicting_outcome"
    assert ledger.outcome(f.forecast_id) == first and first.recorded_at == _end(hand)
    rej = ledger.rejections()
    assert len(rej) == 1 and rej[0]["reason"] == "conflicting_outcome" and rej[0]["evidence_data_version"] == rewritten.data_version
    after = _dump(ledger.path)
    assert after["outcomes"] == before["outcomes"] and after["forecasts"] == before["forecasts"]


def test_changing_future_data_after_settlement_does_not_change_the_outcome(ledger, clock, hand):
    fs = [_issue_live(ledger, clock, _fc(hand, SA, k, 0, 1)) for k in (20, 21, 22)]
    exit_av = int(hand.data(SA).available[23])
    clock.now = exit_av
    early = _store([_frame("AAA", _closes(1)[:24]), _frame("BBB", _closes(2)[:24])], name="early")   # what was known then
    assert ledger.settle_due(early)["settled"] == [f.forecast_id for f in fs]
    stored = [ledger.outcome(f.forecast_id) for f in fs]
    m0 = ledger.metrics(asof=exit_av)
    # later the feed delivers the following bars with DIFFERENT prices than the ones `hand` holds, and more of them
    c = _closes(1, N + 20)
    assert np.array_equal(c[:24], _closes(1)[:24])
    c[24:] *= 1.37
    later = _store([_frame("AAA", c), _frame("BBB", _closes(2, N + 20))], name="later")
    clock.now = _end(later)
    assert later.data_version != early.data_version
    assert ledger.settle_due(later) == {"settled": [], "not_due": [], "no_evidence": [], "rejected": {}}
    for f, o in zip(fs, stored):
        assert ledger.settle(f.forecast_id, later) == o and ledger.outcome(f.forecast_id) == o
        assert o.evidence_data_version == early.data_version
    assert ledger.metrics(asof=exit_av) == m0
    live = ledger.metrics()["classes"]["live"]["overall"]
    assert live["n"] == 3 and live["crps"] == m0["classes"]["live"]["overall"]["crps"]


def test_a_revision_published_after_settlement_is_not_used_and_cannot_overwrite(tmp_path, clock):
    closes = _closes(9)
    base = _frame("REV", closes)
    rev = base.iloc[[21]].copy()                                        # bar 21 is restated three days later
    rev["revision_id"], rev["close"] = 1, closes[21] * 1.02
    rev["high"] = np.maximum(rev["high"], rev["close"])
    rev["available_at"] = rev["available_at"] + 3 * DAY_NS
    rev["received_at"] = rev["available_at"]
    store = _store([base, rev], name="vintage")
    sid = stream_id("REV", DAY)
    sd = store.data(sid)
    assert sd.has_revisions
    asof = int(base["available_at"].iloc[20])
    f = Forecast(forecast_id="rev", model_id="m", data_version=store.data_version, label_version="lv", scope_version="sv",
                 calibration_version="cv", target_stream=sid, asof=asof, issued_at=asof + MINUTE,
                 last_target_event_time=int(base["bar_close"].iloc[20]), reference_price=float(closes[20]),
                 reference_time=int(base["bar_close"].iloc[20]), currency="USD", return_start=return_start_text(0), d=0, h=1,
                 horizon_nominal_seconds=DAY, clock="target_bars", status="OK", weights=[1.0], loc=[0.0], scale=[0.01])
    restated_at = int(rev["available_at"].iloc[0])
    with Ledger(tmp_path / "a.sqlite", clock=clock) as led:             # settled before the restatement exists
        clock.now = asof + MINUTE
        led.issue(f, issued_mode="live")
        clock.now = restated_at + DAY_NS
        o = led.settle("rev", store, restated_at - 1)
        assert o.exit_close == closes[21] and o.realized_log_return == pytest.approx(np.log(closes[21] / closes[20]), abs=1e-15)
        assert led.settle("rev", store, restated_at - 1) == o
        with pytest.raises(SettleRejected) as exc:                      # the restated close is a different truth
            led.settle("rev", store)
        assert exc.value.reason == "conflicting_outcome" and led.outcome("rev") == o
    with Ledger(tmp_path / "b.sqlite", clock=clock) as led:             # first settled after the restatement
        clock.now = asof + MINUTE
        led.issue(f, issued_mode="live")
        clock.now = restated_at
        o2 = led.settle("rev", store)
        assert o2.exit_close == closes[21] * 1.02 and o2.exit_available == restated_at
        assert o2.exit_due == int(base["available_at"].iloc[21])        # due since the bar FIRST became available


def test_a_wrong_reference_price_or_a_wrong_stream_in_the_evidence_is_refused(ledger, clock, hand):
    good = _issue_live(ledger, clock, _fc(hand, SA, 20, 0, 1))
    price = _issue_live(ledger, clock, _fc(hand, SA, 21, 0, 1, reference_price=float(hand.data(SA).ohlcv[21, 3]) * 1.001))
    sd = hand.data(SA)
    bar = _issue_live(ledger, clock, _fc(hand, SA, 22, 0, 1, reference_time=int(sd.close_time[21]),
                                         last_target_event_time=int(sd.close_time[21]), reference_price=float(sd.ohlcv[21, 3])))
    clock.now = _end(hand)
    with pytest.raises(SettleRejected) as exc:
        ledger.settle(price.forecast_id, hand)
    assert exc.value.reason == "reference_price_mismatch"
    with pytest.raises(SettleRejected) as exc:                 # the named reference bar is not the last bar known at asof
        ledger.settle(bar.forecast_id, hand)
    assert exc.value.reason == "reference_time_mismatch"
    only_b = _store([_frame("BBB", _closes(2))], name="only-b")
    with pytest.raises(SettleRejected) as exc:                 # the evidence does not carry the target stream
        ledger.settle(good.forecast_id, only_b)
    assert exc.value.reason == "unknown_stream"
    swapped = _store([_frame("AAA", _closes(2)), _frame("BBB", _closes(1))], name="swapped")     # another series under the id
    with pytest.raises(SettleRejected) as exc:
        ledger.settle(good.forecast_id, swapped)
    assert exc.value.reason == "reference_price_mismatch"
    shifted = _store([_frame("AAA", _closes(1), T0 + (np.arange(N, dtype=np.int64) + 1) * DAY_NS + 3600 * 10**9)],
                     name="shifted")                           # same prices, other bars (closing one hour later)
    with pytest.raises(SettleRejected) as exc:
        ledger.settle(good.forecast_id, shifted)
    assert exc.value.reason == "reference_time_mismatch"
    rep = ledger.settle_due(swapped)
    assert rep["settled"] == [] and rep["rejected"] == {good.forecast_id: "reference_price_mismatch",
                                                        price.forecast_id: "reference_price_mismatch",
                                                        bar.forecast_id: "reference_time_mismatch"}
    assert ledger.settle_due(only_b)["no_evidence"] == [x.forecast_id for x in (good, price, bar)]
    assert all(ledger.outcome(x.forecast_id) is None for x in (good, price, bar))
    reasons = sorted((r["forecast_id"], r["reason"], r["evidence_data_version"]) for r in ledger.rejections())
    assert len(reasons) == len(set(reasons)) == 7              # every refusal has one reason record; repeats add none
    assert ledger.settle_due(hand) == {"settled": [good.forecast_id], "not_due": [], "no_evidence": [], "rejected": {
        price.forecast_id: "reference_price_mismatch", bar.forecast_id: "reference_time_mismatch"}}
    assert ledger.outcome(good.forecast_id).realized_log_return == pytest.approx(np.log(sd.ohlcv[21, 3] / sd.ohlcv[20, 3]),
                                                                                abs=1e-15)


# ------------------------------------------------------------------------------------------------- metrics
def test_metrics_per_dh_and_pooled_equal_an_independent_computation(ledger, clock, hand, hand_prep):
    rng = np.random.default_rng(3)
    plan = [(sid, k, d, h) for k in range(8, 40, 3) for sid, d, h in ((SA, 0, 1), (SB, 0, 1), (SA, 1, 2))]
    fs = []
    for sid, k, d, h in sorted(plan, key=lambda x: (x[1], x[0])):
        w = rng.dirichlet(np.ones(3 if k % 2 else 2))                    # rows with two and with three components
        f = _fc(hand, sid, k, d, h, weights=w.tolist(), loc=(0.01 * rng.standard_normal(len(w))).tolist(),
                scale=(0.005 + 0.02 * rng.random(len(w))).tolist())
        fs.append(_issue_live(ledger, clock, f))
    clock.now = _end(hand)
    assert sorted(ledger.settle_due(hand)["settled"]) == sorted(f.forecast_id for f in fs)
    m = ledger.metrics()
    assert json.loads(json.dumps(m)) == json.loads(json.dumps(ledger.metrics()))             # plain JSON, deterministic
    assert m["coverage_levels"] == LEVELS == [0.5, 0.8, 0.95] and m["span_rule"] is None and m["asof"] == clock.now
    assert m["counts"] == {"issued": {"live": len(fs), "retrospective": 0},
                           "settled": {"live": len(fs), "live_unverified": 0, "retrospective": 0}, "unsettled_or_excluded": 0}

    def rows(sel):
        out = []
        for f in fs:
            if sel(f):
                o = ledger.outcome(f.forecast_id)
                ps = hand_prep.streams[f.target_stream]
                vol = float(ps.vol[o.ref_k])
                out.append((f, o.realized_log_return, vol * np.sqrt(f.h) if np.isfinite(vol) else None))
        return out

    live = m["classes"]["live"]
    assert [(c["d"], c["h"]) for c in live["by_dh"]] == [(0, 1), (1, 2)]
    _check_cell(live["by_dh"][0], rows(lambda f: (f.d, f.h) == (0, 1)))
    _check_cell(live["by_dh"][1], rows(lambda f: (f.d, f.h) == (1, 2)))
    _check_cell(live["overall"], rows(lambda f: True))
    assert live["by_dh"][0]["n"] == 22 and live["by_dh"][1]["n"] == 11 and live["overall"]["n_scrps"] == 30    # k = 8 is warm-up
    assert 0.0 <= live["overall"]["pit_ks"] <= 1.0
    for other in (CLASS_RETRO, CLASS_LIVE_UNVERIFIED):
        empty = m["classes"][other]
        assert empty["by_dh"] == [] and empty["overall"]["n"] == 0 and empty["overall"]["crps"] is None
        assert empty["overall"]["pit"] == [] and empty["overall"]["coverage"] == {"0.5": None, "0.8": None, "0.95": None}
    custom = ledger.metrics(coverage_levels=[0.9])
    assert list(custom["classes"]["live"]["overall"]["coverage"]) == ["0.9"]
    _check_cell(custom["classes"]["live"]["overall"], rows(lambda f: True), levels=[0.9])
    with pytest.raises(LedgerError):
        ledger.metrics(coverage_levels=[1.0])


def test_live_and_retrospective_rows_are_reported_separately(ledger, clock, hand):
    live = [_issue_live(ledger, clock, _fc(hand, SA, k, 0, 1, tag="live")) for k in (20, 21, 22, 23)]
    clock.now = _end(hand)                                               # everything below is recorded after the outcomes exist
    retro = [_fc(hand, SA, k, 0, 1, tag="retro", loc=[0.02, 0.03]) for k in (20, 21, 22)]
    claimed = [_fc(hand, SA, k, 0, 1, tag="claimed", loc=[-0.02, -0.03], issued_at=clock.now) for k in (20, 21)]
    for f in retro:
        ledger.issue(f, issued_mode="retrospective")
    for f in claimed:
        ledger.issue(f, issued_mode="live")                              # says "live", but the ledger saw it too late
    assert len(ledger.settle_due(hand)["settled"]) == 9
    m = ledger.metrics()
    assert m["counts"]["issued"] == {"live": 6, "retrospective": 3}
    assert m["counts"]["settled"] == {"live": 4, "live_unverified": 2, "retrospective": 3}
    groups = {CLASS_LIVE: live, CLASS_RETRO: retro, CLASS_LIVE_UNVERIFIED: claimed}
    for name, fs in groups.items():
        rows = [(f, ledger.outcome(f.forecast_id).realized_log_return, ledger.outcome(f.forecast_id).standardiser) for f in fs]
        _check_cell(m["classes"][name]["overall"], rows)
        _check_cell(m["classes"][name]["by_dh"][0], rows)
        feed = ledger.settled_rows(evidence=name)
        assert list(feed) == [(0, 1)] and sorted(feed[(0, 1)]["forecast_id"]) == sorted(f.forecast_id for f in fs)
    means = [m["classes"][c]["overall"]["mean_pred_log_return"] for c in (CLASS_LIVE, CLASS_RETRO, CLASS_LIVE_UNVERIFIED)]
    assert means[1] > means[0] > means[2]                                # three different forecasters, never pooled
    assert sorted(ledger.settled_rows()[(0, 1)]["forecast_id"]) == sorted(f.forecast_id for f in live)   # default = live only
    with pytest.raises(LedgerError):
        ledger.settled_rows(evidence="all")


def test_metrics_at_a_past_asof_are_reproducible_after_later_settlements(ledger, clock, hand):
    sd = hand.data(SA)
    fs = [_issue_live(ledger, clock, _fc(hand, SA, k, 0, 1)) for k in range(20, 26)]
    t1 = int(sd.available[25]) + 2 * MINUTE                              # the exit bars of k = 20..24 are available
    clock.now = t1
    rep = ledger.settle_due(hand)
    assert rep["settled"] == [f.forecast_id for f in fs[:5]] and rep["not_due"] == [fs[5].forecast_id]
    m1 = ledger.metrics()
    assert m1["asof"] == t1 and m1["classes"]["live"]["overall"]["n"] == 5
    assert m1["counts"] == {"issued": {"live": 6, "retrospective": 0},
                            "settled": {"live": 5, "live_unverified": 0, "retrospective": 0}, "unsettled_or_excluded": 1}
    assert ledger.metrics(asof=t1) == m1
    fs += [_issue_live(ledger, clock, _fc(hand, SA, k, 0, 1)) for k in range(26, 30)]
    clock.now = _end(hand)
    assert ledger.settle_due(hand)["settled"] == [f.forecast_id for f in fs[5:]]
    assert ledger.metrics(asof=t1) == m1                                 # later forecasts and settlements do not leak back
    assert ledger.metrics()["classes"]["live"]["overall"]["n"] == 10
    # an outcome whose exit bar was available at t2 but which the ledger recorded later does not count at t2
    t2 = int(sd.available[28]) + 2 * MINUTE
    m2 = ledger.metrics(asof=t2)
    assert m2["classes"]["live"]["overall"]["n"] == 5 and m2["counts"]["issued"]["live"] == 9
    assert ledger.metrics(asof=sd.available[20])["classes"]["live"]["overall"]["n"] == 0
    assert ledger.metrics(asof="2021-03-27T00:07:00+00:00") == m1        # the same instant as an ISO string


def test_the_label_span_rule_is_applied_and_counted_when_a_label_config_is_given(ledger, clock, cfg_default):
    idx = np.arange(N, dtype=np.int64)
    ct = T0 + (idx + 1) * DAY_NS + np.where(idx >= 30, 4 * DAY_NS, 0)
    gap = _store([_frame("GAP", _closes(5), ct)], name="gap")
    sid = stream_id("GAP", DAY)
    fs = [_issue_live(ledger, clock, _fc(gap, sid, k, 0, 1)) for k in (27, 28, 29)]      # k = 29 spans the closed days
    clock.now = _end(gap)
    assert len(ledger.settle_due(gap)["settled"]) == 3
    lcfg = LabelConfig.from_config(cfg_default)
    ps = prepare(gap, FeatureConfig.from_config(cfg_default)).streams[sid]
    assert [label(ps, k, 0, 1, lcfg)[1] for k in (27, 28, 29)] == [True, True, False]
    plain, ruled = ledger.metrics(), ledger.metrics(label_cfg=lcfg)
    assert plain["classes"]["live"]["overall"]["n"] == 3 and plain["span_rule"] is None
    assert ruled["classes"]["live"]["overall"]["n"] == 2 and ruled["counts"]["unsettled_or_excluded"] == 1
    assert ruled["span_rule"] == {"max_span_factor": 3.0, "span_slack_seconds": 0.0,
                                  "excluded": {"live": 1, "live_unverified": 0, "retrospective": 0}}
    assert list(ledger.settled_rows(label_cfg=lcfg)[(0, 1)]["forecast_id"]) == [f.forecast_id for f in fs[:2]]


def test_settled_rows_give_a_recalibration_step_the_matured_rows_per_dh(ledger, clock, hand):
    three = {"weights": [0.5, 0.25, 0.25], "loc": [0.0, 0.01, -0.01], "scale": [0.01, 0.02, 0.04]}
    one = {"weights": [1.0], "loc": [0.0], "scale": [0.02]}
    plan = [(SA, k, 0, 1, three if k % 2 else {}) for k in range(20, 26)] + [(SB, k, 1, 3, one) for k in range(20, 26)]
    plan.sort(key=lambda x: (x[1], x[0]))
    sd = hand.data(SA)
    t1 = int(sd.available[24]) + 2 * MINUTE
    fs = [_issue_live(ledger, clock, _fc(hand, sid, k, d, h, **kw)) for sid, k, d, h, kw in plan if k <= 24]
    clock.now = t1
    assert len(ledger.settle_due(hand)["settled"]) == 5                  # (0, 1): k = 20..23; (1, 3): k = 20
    fs += [_issue_live(ledger, clock, _fc(hand, sid, k, d, h, **kw)) for sid, k, d, h, kw in plan if k > 24]
    clock.now = _end(hand)
    assert len(ledger.settle_due(hand)["settled"]) == 7
    feed = ledger.settled_rows()
    assert sorted(feed) == [(0, 1), (1, 3)]
    assert feed[(0, 1)]["weights"].shape == (6, 3) and feed[(1, 3)]["weights"].shape == (6, 1)
    for (d, h), a in feed.items():
        want = [f for f in fs if (f.d, f.h) == (d, h)]
        assert list(a["forecast_id"]) == [f.forecast_id for f in want]                 # ordered by exit availability
        assert (np.diff(a["exit_due"]) > 0).all() and "d" not in a and set(a["target_stream"]) == {want[0].target_stream}
        for i, f in enumerate(want):
            o = ledger.outcome(f.forecast_id)
            s = _row_scores(f, o.realized_log_return)
            n = len(f.weights)
            assert a["y"][i] == o.realized_log_return and a["asof"][i] == f.asof and a["recorded_at"][i] == o.recorded_at
            assert a["model_id"][i] == f.model_id and a["calibration_version"][i] == f.calibration_version
            assert a["pit"][i] == pytest.approx(s["pit"], rel=1e-12) and a["crps"][i] == pytest.approx(s["crps"], rel=1e-12)
            assert a["nll"][i] == pytest.approx(s["nll"], rel=1e-12) and a["p_up"][i] == pytest.approx(s["p_up"], rel=1e-12)
            assert a["z"][i] == pytest.approx((o.realized_log_return - s["mean"]) / s["std"], rel=1e-9)
            assert a["standardiser"][i] == o.standardiser and a["scrps"][i] == pytest.approx(s["crps"] / o.standardiser)
            assert a["n_components"][i] == n
            np.testing.assert_array_equal(a["weights"][i, :n], f.weights)
            np.testing.assert_array_equal(a["loc"][i, :n], f.loc)
            np.testing.assert_array_equal(a["scale"][i, :n], f.scale)
            assert (a["weights"][i, n:] == 0).all() and (a["scale"][i, n:] == 1).all()   # padding carries no mass
    early = ledger.settled_rows(asof=t1)                                               # only what had matured by t1
    assert {k: list(v["forecast_id"]) for k, v in early.items()} == {
        (0, 1): [f.forecast_id for f in fs if f.d == 0][:4], (1, 3): [f.forecast_id for f in fs if f.d == 1][:1]}
    assert ledger.settled_rows(asof=fs[0].asof) == {}
    before = _dump(ledger.path)
    ledger.settled_rows(), ledger.metrics()
    assert _dump(ledger.path) == before                                                # reading changes nothing


# ------------------------------------------------------------------------------------------------- with api.predict
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ledger")
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="ledger-world")
    cfg = _train_cfg(epochs=1)
    trainer.train(cfg, root / "rel", device="cpu", weights=WEIGHTS, store=store)
    members = api.load_members(root / "rel" / "model.rmf", "cpu")
    return store, inst["truth"], members, prepare(store, FeatureConfig.from_config(cfg)), cfg


def test_issue_settle_metrics_round_trip_with_api_predictions(world, tmp_path, monkeypatch):
    store, truth, members, prep, cfg = world
    sids, qs = truth["sids"][:2], [Query(0, 1), Query(0, 3), Query(1, 1)]
    lcfg = LabelConfig.from_config(cfg)
    clock = Clock(0)
    first = iso_to_ns("2015-11-18T00:00:00+00:00")
    issued: dict = {}
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        for day in range(6):                                 # a live loop: forecast, record, settle what has become due
            asof = first + day * DAY_NS
            clock.now = asof + MINUTE
            with monkeypatch.context() as mp:
                mp.setattr(time, "time_ns", clock)           # the forecaster's wall clock is the simulated clock
                preds = predict(members, store, sids, None, asof=asof, queries=qs, device="cpu")
            for p in preds:
                assert p.status == "OK" and p.issued_mode == "live" and p.forecast.issued_at == clock.now
                issued[led.issue(p)] = p
            rep = led.settle_due(store)
            assert rep["rejected"] == {} and rep["no_evidence"] == []
            for fid in rep["settled"]:
                assert led.outcome(fid).exit_due <= clock.now
            for fid in rep["not_due"]:                       # refused early: the exit bar is not available yet
                due = led.due_at(fid, store)
                assert due is not None and due > clock.now and led.outcome(fid) is None
                with pytest.raises(SettleRejected) as exc:
                    led.settle(fid, store)
                assert exc.value.reason == "not_due"
            assert set(led.pending()) == set(rep["not_due"])
        assert len(issued) == 36 and 0 < len(led.pending()) < 36
        clock.now = _end(store)
        waiting = led.pending()
        assert sorted(led.settle_due(store)["settled"]) == sorted(waiting) and led.pending() == []

        rows: dict = {}
        for fid, p in issued.items():
            f, o = p.forecast, led.outcome(fid)
            got = led.forecast(fid)
            assert got.forecast == f and got.issued_mode == "live" and list(got.extra_warnings) == p.extra_warnings
            ps = prep.streams[f.target_stream]
            k = int(np.searchsorted(ps.available, f.asof, side="right") - 1)
            y, valid, exit_av = label(ps, k, f.d, f.h, lcfg)                 # the label of training and scoring
            assert valid and o.realized_log_return == y and o.exit_due == exit_av and o.ref_k == k
            assert o.ref_close == pytest.approx(f.reference_price, rel=1e-12) and o.evidence_data_version == store.data_version
            assert got.recorded_at < o.exit_due <= o.recorded_at            # recorded before the outcome was knowable
            z = float(ps.vol_ref[k]) * np.sqrt(f.h)                          # the volatility standardiser (close EWMA)
            assert o.standardiser == pytest.approx(z, rel=1e-6)
            rows.setdefault((f.d, f.h), []).append((f, y, z))
        m = led.metrics()
        live = m["classes"]["live"]
        assert [(c["d"], c["h"], c["n"]) for c in live["by_dh"]] == [(0, 1, 12), (0, 3, 12), (1, 1, 12)]
        for c in live["by_dh"]:
            _check_cell(c, rows[(c["d"], c["h"])])
        _check_cell(live["overall"], [r for v in rows.values() for r in v])
        assert m["counts"]["settled"] == {"live": 36, "live_unverified": 0, "retrospective": 0}
        assert all(np.isfinite(live["overall"][k]) for k in ("crps", "scrps", "nll", "pit_ks", "dir_hit_rate"))
        feed = led.settled_rows()
        assert sorted(feed) == [(0, 1), (0, 3), (1, 1)] and all(len(a["z"]) == 12 for a in feed.values())


def test_api_rows_recorded_after_the_outcome_are_not_live_evidence_and_non_ok_rows_are_refused(world, tmp_path):
    store, truth, members, prep, cfg = world
    sid, asof = truth["sids"][0], "2015-11-20T00:00:00+00:00"
    with Ledger(tmp_path / "l.sqlite") as led:               # the real clock: these 2015 bars are long in the past
        claimed = predict(members, store, [sid], None, asof=asof, queries=[Query(0, 1)], device="cpu")[0]
        retro = predict(members, store, [sid], None, asof=asof, queries=[Query(0, 3)], device="cpu", issued_at=asof)[0]
        assert claimed.issued_mode == "live" and retro.issued_mode == "retrospective"
        for bad in (predict(members, store, ["NOPE@86400.0"], None, asof=asof, queries=[Query(0, 1)], device="cpu")[0],
                    predict(members, store, [sid], None, asof=asof, queries=[Query(0, 7)], device="cpu")[0]):
            assert bad.status != "OK"
            with pytest.raises(IssueRejected) as exc:
                led.issue(bad)
            assert exc.value.reason == "status_not_ok"
        with pytest.raises(IssueRejected):
            led.issue(retro, issued_mode="live")             # the mode is the prediction's, it cannot be relabelled
        assert led.issue(claimed) == claimed.forecast.forecast_key and led.issue(retro) == retro.forecast.forecast_key
        first = led.forecast(claimed.forecast.forecast_key)
        # keyed rows (1.1): the same key and distribution again writes nothing; another distribution under it is refused
        assert led.issue(claimed) == claimed.forecast.forecast_key and led.forecast(claimed.forecast.forecast_key) == first
        bent = dataclasses.replace(claimed.forecast, loc=[x + 1e-3 for x in claimed.forecast.loc])
        with pytest.raises(IssueRejected) as exc:
            led.issue(bent, issued_mode="live")
        assert exc.value.reason == "forecast_key_conflict"
        assert len(led.pending()) == 2
        assert sorted(led.settle_due(store)["settled"]) == sorted([claimed.forecast.forecast_key,
                                                                  retro.forecast.forecast_key])
        m = led.metrics()
        assert m["counts"]["settled"] == {"live": 0, "live_unverified": 1, "retrospective": 1}
        assert m["classes"]["live"]["overall"]["n"] == 0 and led.settled_rows() == {}
        assert m["classes"]["retrospective"]["by_dh"][0]["h"] == 3 and m["classes"]["live_unverified"]["by_dh"][0]["h"] == 1


def test_concurrent_initial_openers_share_the_one_verified_schema(tmp_path, monkeypatch):
    path = tmp_path / "first-open.sqlite"
    original_connect = sqlite3.connect
    gate = Barrier(2, timeout=8)

    def connect(*args, **kwargs):
        gate.wait()
        return original_connect(*args, **kwargs)

    def open_first():
        with Ledger(path) as ledger:
            return ledger.schema_version

    with monkeypatch.context() as patch:
        patch.setattr("rmf.ledger.sqlite3.connect", connect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(open_first) for _ in range(2)]
            assert [job.result(timeout=12) for job in jobs] == [LEDGER_SCHEMA, LEDGER_SCHEMA]
    with Ledger(path, must_exist=True) as ledger:
        assert ledger.schema_version == LEDGER_SCHEMA
    dump = _dump(path)
    assert len(dump["ledger_meta"]) == 2 and not dump["forecasts"] and not dump["outcomes"]


@pytest.mark.parametrize("second_h", [1, 2])
def test_reopening_and_mixed_standardiser_rules_preserve_historical_scores(tmp_path, hand, clock, monkeypatch, second_h):
    from rmf import monitor

    cfg1, cfg2 = load_defaults(), load_defaults()
    cfg1["feature"]["vol_floor"] = .01
    cfg2["feature"]["vol_floor"] = .1
    path = tmp_path / "mixed.sqlite"
    stream = hand.data(SA)
    with Ledger(path, config=cfg1, clock=clock) as ledger:
        first = _issue_live(ledger, clock, _fc(hand, SA, 25, 0, 1))
        clock.now = int(stream.available[26]) + 1
        old = ledger.settle(first.forecast_id, hand)
        base = ledger.metrics()
    with Ledger(path, config=cfg2, clock=clock) as ledger:
        single = ledger.metrics()
        assert single["standardiser_rule"] == base["standardiser_rule"] == old.standardiser_rule
        assert single["settlement_standardiser_rule"] != old.standardiser_rule
        assert single["classes"] == base["classes"]
        second = _issue_live(ledger, clock, _fc(hand, SA, 30, 0, second_h))
        clock.now = int(stream.available[30 + second_h]) + 1
        new = ledger.settle(second.forecast_id, hand)
        details = ledger.metrics()
        classes = details["classes"]["live"]
        assert details["standardiser_rule"] is None
        assert len(details["standardiser_rules"]) == 2
        cell = classes["overall"]
        assert cell["standardiser_rule"] is None and cell["scrps"] is None and cell["n_scrps"] == 2
        by_rule = {item["standardiser_rule"]: item for item in cell["scrps_by_standardiser_rule"]}
        for outcome, forecast in ((old, first), (new, second)):
            expected = _row_scores(forecast, outcome.realized_log_return)["crps"] / outcome.standardiser
            assert by_rule[outcome.standardiser_rule]["scrps"] == pytest.approx(expected)
        assert np.isfinite(cell["crps"]) and np.isfinite(cell["nll"])
        cells = ledger.settled_rows()
        if second_h == 1:
            assert classes["by_dh"][0]["scrps"] is None
            assert cells[(0, 1)]["standardiser_rule"].tolist() == [old.standardiser_rule, new.standardiser_rule]
        else:
            assert [row["standardiser_rule"] for row in classes["by_dh"]] == [old.standardiser_rule, new.standardiser_rule]
            assert cells[(0, 1)]["standardiser_rule"].tolist() == [old.standardiser_rule]
            assert cells[(0, 2)]["standardiser_rule"].tolist() == [new.standardiser_rule]
        past = ledger.metrics(asof=old.recorded_at)
        assert past["standardiser_rule"] == old.standardiser_rule and past["classes"] == base["classes"]
        observe = monitor.drift_report
        def without_mixed_scores(pit, scrps, **kwargs):
            assert scrps is None and len(pit) == 2
            return observe(pit, scrps, **kwargs)
        monkeypatch.setattr(monitor, "drift_report", without_mixed_scores)
        drift = monitor.monitor_ledger(ledger, first.model_id)
        assert (drift["by_dh"][0]["scrps"] is None) == (second_h == 1)
        assert len(drift["scrps_by_standardiser_rule"]) == 2
