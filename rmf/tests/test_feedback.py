"""Feedback step (rmf/feedback.py): recalibration of an artifact from its matured ledger rows.

Hand-made stores with a KNOWN volatility and hand-made artifacts (no network pass is needed to re-fit a calibration) for the
rules; one tiny CPU net for the round trip ``api.predict -> ledger -> recalibrate -> api.predict``.  Every clock is simulated.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import meta_for, mk_bars
from rmf import api, feedback, trainer
from rmf.api import Query, predict
from rmf.artifact import KIND_NET, file_sha256, load_artifact, make_scope, save_artifact
from rmf.bars import validate_bars
from rmf.calibration import calibration_version, fit_sigma_scale, identity_calibration
from rmf.config import iso_to_ns
from rmf.features import FeatureConfig, prepare
from rmf.feedback import (KEPT, PARENT_KEPT, RECALIBRATED, SHRUNK, UPDATE_KIND, UPDATED, FeedbackError, independent_blocks,
                          issued_calibration_version, recalibrate_from_ledger)
from rmf.forecast import Forecast, return_start_text
from rmf.ids import MetaTable, stream_id
from rmf.ledger import CLASS_LIVE, CLASS_LIVE_UNVERIFIED, CLASS_RETRO, Ledger, LedgerError
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_latvora_v2 import DAY, DAY_NS, WEIGHTS, _train_cfg

T0 = iso_to_ns("2021-03-01T00:00:00+00:00")
MINUTE = 60 * 10**9
LAG = 5 * MINUTE                               # hand-made bars become available five minutes after they close
SIG = 0.01                                     # true per-bar volatility of the hand-made streams
WARM = 12                                      # first reference bar used (the sCRPS standardiser needs its warm-up)
SA, SB = stream_id("AAA", DAY), stream_id("BBB", DAY)
BOUNDS = [0.5, 2.0]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "feedback.py"


class Clock:
    def __init__(self, now: int):
        self.now = int(now)

    def __call__(self) -> int:
        return self.now


# ------------------------------------------------------------------------------------------------- hand-made world
def _store(n: int, seed: int, vol=None, name: str = "hand") -> Store:
    """Two independent random walks; ``vol`` (per bar, default SIG everywhere) is the true volatility of each bar's return."""
    rng = np.random.default_rng(seed)
    vol = np.full(n, SIG) if vol is None else np.asarray(vol, dtype=float)
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * DAY_NS
    frames = [mk_bars(100.0 * np.exp(np.cumsum(vol * rng.standard_normal(n))), ct, bar_seconds=DAY, iid=iid,
                      available_lag_ns=LAG) for iid in ("AAA", "BBB")]
    return Store.build(pd.concat(frames, ignore_index=True), meta_for("AAA", "BBB"), name=name)


def _end(store: Store) -> int:
    return max(int(store.data(s).available[-1]) for s in store.streams)


def _parent(path, cells: dict, *, method: str = "sigma_scale", bounds=BOUNDS, extra_cal: dict | None = None):
    """A complete artifact (two small tensors) whose calibration has the knots ``{(d, h): multiplier}``."""
    rng = np.random.default_rng(5)
    if method == "none":
        cal = identity_calibration(sorted(cells), method="none", fit_span=[0, 1], data_version="dv")
    else:
        cal = {"method": method, "bounds": list(bounds), "weights_version": "protocol_weights_v1", "fit_span": [0, 1],
               "data_version": "dv", "knots": [{"d": d, "h": h, "scale": c, "n": 100, "nll_before": 1.0, "nll_after": 0.9}
                                               for (d, h), c in sorted(cells.items())]}
    cal.update(extra_cal or {})
    configs = {"calibration": {"method": method, "bounds": list(bounds)},
               "label": {"max_span_factor": 3.0, "span_slack_seconds": 0.0, "horizon_clock": "target_bars"}}
    scope = make_scope(target_bar_seconds=DAY, history_bars=16, dh=sorted(cells), context_contract="ctx-v1:86400.0;pair=anchor",
                       train_span=[0, 1], selection_span=[0, 1], available_from=T0, seen_economic_ids=["AAA", "BBB"],
                       data_version="dv", versions={"calibration": calibration_version(cal), "label": "lv"})
    scope["validated"] = [{"target_bar_seconds": DAY, "history_bars": 16, "dh": [[0, 1]], "context_contract": "x"}]
    save_artifact(path, kind=KIND_NET, tensors={"w": rng.standard_normal((3, 4)).astype(np.float32),
                                                "b": np.arange(5, dtype=np.int64)},
                  configs=configs, scope=scope, calibration=cal, meta={"system": "hand"})
    return load_artifact(path)


def _fc(store: Store, art, sid: str, k: int, d: int, h: int, scale: float, *, tag: str = "p", model_id: str | None = None,
        cal_version: str | None = None) -> Forecast:
    """A forecast N(0, scale^2) of ``art`` for the label (d, h) of reference bar ``k`` -- what ``api.predict`` would hand the
    ledger for a model whose issued (already calibrated) sigma is ``scale``."""
    sd = store.data(sid)
    asof = int(sd.available[k])
    return Forecast(
        forecast_id=f"{tag}:{sid}:{asof}:{d}:{h}", model_id=art.model_id if model_id is None else model_id,
        data_version=store.data_version, label_version="lv", scope_version="sv",
        calibration_version=issued_calibration_version(art.calibration) if cal_version is None else cal_version,
        target_stream=sid, asof=asof, issued_at=asof, last_target_event_time=int(sd.close_time[k]),
        reference_price=float(sd.ohlcv[k, 3]), reference_time=int(sd.close_time[k]), currency="USD",
        return_start=return_start_text(d), d=d, h=h, horizon_nominal_seconds=DAY * h, clock="target_bars", status="OK",
        n_context_pooled=1, n_context_attended=1, selection_method="all", selection_hash="abc",
        context_contract="ctx-v1:86400.0;pair=anchor", weights=[1.0], loc=[0.0], scale=[float(scale)], warnings=[])


def _live_loop(led: Ledger, clock: Clock, store: Store, forecasts: list, *, final_settle: bool = True) -> None:
    """A live operation: at every as-of the forecasts are recorded one minute later and whatever has become due is settled."""
    by_asof: dict = {}
    for f in forecasts:
        by_asof.setdefault(f.asof, []).append(f)
    for asof in sorted(by_asof):
        clock.now = asof + MINUTE
        for f in by_asof[asof]:
            led.issue(dataclasses.replace(f, issued_at=clock.now), issued_mode="live")
        rep = led.settle_due(store)
        assert rep["rejected"] == {} and rep["no_evidence"] == []
    if final_settle:
        clock.now = _end(store)
        led.settle_due(store)


def _closed_form(led: Ledger, art, dh, asof=None, evidence: str = CLASS_LIVE) -> tuple[float, int]:
    """For N(0, s^2) forecasts the NLL-optimal sigma ratio is sqrt(mean((y / s)^2)) -- independent of rmf.calibration."""
    a = led.settled_rows(asof, evidence=evidence)[dh]
    m = a["model_id"] == art.model_id
    assert (a["n_components"][m] == 1).all() and (a["loc"][m] == 0).all()
    return float(np.sqrt(np.mean((a["y"][m] / a["scale"][m, 0]) ** 2))), int(m.sum())


def _cell(rep: dict, d: int, h: int) -> dict:
    return next(c for c in rep["cells"] if (c["d"], c["h"]) == (d, h))


def _dump(path) -> dict:
    con = sqlite3.connect(str(path))
    try:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                for t in ("ledger_meta", "forecasts", "outcomes", "rejections")}
    finally:
        con.close()


# ------------------------------------------------------------------------------------------------- the main scenario
N_MAIN = 220
# knot -> (parent multiplier, mis-scale g of the RAW model: raw sigma = g * true sigma).  The right multiplier is 1 / g.
MAIN = {(0, 1): (1.5, 1.25), (1, 1): (2.0, 1.5), (2, 1): (0.6, 3.0), (0, 3): (1.0, 1.0), (0, 5): (1.2, 1.0)}
FULL_BLOCKS = 60


@pytest.fixture(scope="module")
def main_world(tmp_path_factory):
    """One ledger of a model whose every knot is wrong by a known factor, recalibrated once.

    (0, 1): both streams, every bar -> many rows and blocks                        -> updated in full
    (1, 1): 90 consecutive bars of one stream (45 disjoint label windows)          -> shrunk (blocks < FULL_BLOCKS)
    (2, 1): one stream, every bar; the right multiplier 1/3 is below the bound 0.5 -> updated, clipped at the bound
    (0, 3): 12 rows                                                                -> kept (too few rows)
    (0, 5): 40 rows in 20 consecutive bars (4 disjoint label windows)              -> kept (too few blocks)
    (3, 1): rows of this model outside the knots; rows of another model in (0, 1)  -> never used
    """
    root = tmp_path_factory.mktemp("feedback-main")
    store = _store(N_MAIN, seed=11)
    art = _parent(root / "parent.rmf", {dh: c for dh, (c, _) in MAIN.items()})

    def issued(d, h):
        c, g = MAIN[(d, h)]
        return SIG * np.sqrt(h) * g * c                      # raw sigma * the parent's multiplier

    fs = [_fc(store, art, sid, k, 0, 1, issued(0, 1)) for k in range(WARM, N_MAIN - 1) for sid in (SA, SB)]
    fs += [_fc(store, art, SA, k, 1, 1, issued(1, 1)) for k in range(WARM, WARM + 90)]
    fs += [_fc(store, art, SB, k, 2, 1, issued(2, 1)) for k in range(WARM, N_MAIN - 3)]
    fs += [_fc(store, art, SA, k, 0, 3, issued(0, 3)) for k in range(WARM, WARM + 12)]
    fs += [_fc(store, art, sid, k, 0, 5, issued(0, 5)) for k in range(WARM, WARM + 20) for sid in (SA, SB)]
    fs += [_fc(store, art, SA, k, 3, 1, SIG) for k in range(WARM, WARM + 5)]
    fs += [_fc(store, art, SA, k, 0, 1, 50 * SIG, tag="other", model_id="another-model") for k in range(WARM, WARM + 40)]
    clock = Clock(T0)
    led = Ledger(root / "ledger.sqlite", clock=clock)
    _live_loop(led, clock, store, fs)
    parent_sha = file_sha256(root / "parent.rmf")
    db_before = _dump(led.path)
    rep = recalibrate_from_ledger(root / "parent.rmf", led, root / "child.rmf", asof=None, full_blocks=FULL_BLOCKS)
    yield {"root": root, "store": store, "art": art, "led": led, "clock": clock, "rep": rep, "parent_sha": parent_sha,
           "db_before": db_before, "n_issued": len(fs), "fs": fs}
    led.close()


def test_a_known_mis_scaled_model_gets_the_right_multiplier_composed_with_the_parents(main_world):
    w = main_world
    rep, led, art = w["rep"], w["led"], w["art"]
    assert rep["decision"] == RECALIBRATED and rep["evidence_class"] == "live" and rep["forward_evidence"] is True
    c = _cell(rep, 0, 1)
    ratio, n = _closed_form(led, art, (0, 1))
    c_parent, g = MAIN[(0, 1)]
    assert c["decision"] == UPDATED and c["reason"] is None and c["shrink_weight"] == 1.0
    assert c["n"] == n == 2 * (N_MAIN - 1 - WARM) and c["blocks"] == N_MAIN - 1 - WARM      # two targets share a time block
    assert c["old_multiplier"] == c_parent
    # the ledger rows carry sigma_raw * c_parent, so the fit returns a RATIO; the child's knot is parent * ratio ...
    assert c["ratio"] == pytest.approx(ratio, rel=1e-5)
    assert c["new_multiplier"] == pytest.approx(c_parent * ratio, rel=1e-5)
    # ... which is the multiplier the raw model needs (1 / g, up to sampling error: sd of the estimate = 1 / sqrt(2 n)),
    # not the bare ratio (1 / (g * c_parent): what "fit and overwrite" would store) and not parent * parent * ratio
    se = 1.0 / np.sqrt(2 * n)
    assert abs(c["new_multiplier"] * g - 1.0) < 3.5 * se
    assert abs(ratio * g - 1.0) > 0.25 and abs(c_parent * c_parent * ratio * g - 1.0) > 0.25
    assert BOUNDS[0] < c["new_multiplier"] < BOUNDS[1]
    # forward validation: the later blocks were scored with multipliers fitted on earlier, matured rows only
    f = c["forward"]
    assert f["rule"] == "rolling_origin_k3" and f["metric"] == "scrps" and f["passed"] and len(f["folds"]) == 2
    assert c["forward_before"] == f["scrps_before"] > f["scrps_after"] == c["forward_after"] and f["nll_after"] < f["nll_before"]
    assert f["gain"] == pytest.approx(f["scrps_before"] - f["scrps_after"]) and f["n_scored"] == f["n_scrps"]
    for fold in f["folds"]:
        assert fold["abstained"] is None and fold["fit_max_label_available_at"] < fold["score_min_asof"]
        assert fold["n_purged"] == 2 and fold["candidate_multiplier"] == pytest.approx(1.0 / g, rel=0.2)
    assert f["folds"][0]["n_fit"] < f["folds"][1]["n_fit"] and sum(x["n_score"] for x in f["folds"]) == f["n_scored"]
    assert c["nll_after"] < c["nll_before"]


def test_scale_feedback_keeps_parent_location_shrinkage(tmp_path):
    store = _store(120, seed=11)
    parent_path = tmp_path / "parent.rmf"
    parent = _parent(parent_path, {(0, 1): 1.5}, extra_cal={
        "knots": [{"d": 0, "h": 1, "scale": 1.5, "loc_scale": 0.25}]
    })
    issued = [_fc(store, parent, SA, k, 0, 1, SIG * 2.0) for k in range(WARM, 119)]
    clock = Clock(T0)
    with Ledger(tmp_path / "ledger.sqlite", clock=clock) as ledger:
        _live_loop(ledger, clock, store, issued)
        child_path = tmp_path / "child.rmf"
        report = recalibrate_from_ledger(parent_path, ledger, child_path, asof=None, full_blocks=40)
    assert report["decision"] == RECALIBRATED
    knot = load_artifact(child_path).calibration["knots"][0]
    assert knot["scale"] != 1.5
    assert knot["loc_scale"] == 0.25


def test_scale_feedback_scales_the_calendar_overrides_with_the_cell(tmp_path):
    """1.36.0: a group_by parent is recalibrated; every group's knot moves by the cell's factor (inside the bounds)."""
    store = _store(120, seed=11)
    parent_path = tmp_path / "parent.rmf"
    parent = _parent(parent_path, {(0, 1): 1.5}, extra_cal={
        "group_by": "calendar",
        "groups": {"24/7": {"method": "sigma_scale", "knots": [{"d": 0, "h": 1, "scale": 1.1}]}},
    })
    issued = [_fc(store, parent, SA, k, 0, 1, SIG * 2.0) for k in range(WARM, 119)]
    clock = Clock(T0)
    child = tmp_path / "child.rmf"
    with Ledger(tmp_path / "ledger.sqlite", clock=clock) as ledger:
        _live_loop(ledger, clock, store, issued)
        rep = recalibrate_from_ledger(parent_path, ledger, child, asof=None, full_blocks=40)
    if child.exists():
        cal = load_artifact(child).calibration
        base = {(k["d"], k["h"]): k for k in cal["knots"]}[(0, 1)]
        g = cal["groups"]["24/7"]["knots"][0]
        assert cal["group_by"] == "calendar" and g["parent_scale"] == 1.1
        lo, hi = cal["bounds"]
        assert g["scale"] == pytest.approx(min(max(1.1 * base["scale"] / 1.5, lo), hi))
    else:
        assert rep["decision"] == "parent_kept"


def test_cells_are_updated_shrunk_or_left_alone_by_their_evidence_and_bounds_hold(main_world):
    w = main_world
    rep, led, art = w["rep"], w["led"], w["art"]
    assert rep["summary"] == {"updated": [[0, 1], [2, 1]], "shrunk": [[1, 1]], "kept": [[0, 3], [0, 5]]}
    assert [(c["d"], c["h"]) for c in rep["cells"]] == sorted(MAIN)
    # shrunk: 45 independent blocks of the 60 asked for a full update -> the log-multiplier moves 45/60 of the way
    s = _cell(rep, 1, 1)
    ratio, n = _closed_form(led, art, (1, 1))
    assert s["decision"] == SHRUNK and (s["n"], s["blocks"]) == (n, 45) == (90, 45) and s["shrink_weight"] == 0.75
    assert s["ratio"] == pytest.approx(ratio, rel=1e-5)
    assert s["new_multiplier"] == pytest.approx(2.0 * ratio ** 0.75, rel=1e-5)
    assert 2.0 * ratio < s["new_multiplier"] < 2.0 and s["forward"]["passed"] and s["forward_after"] < s["forward_before"]
    assert all(f["shrink_weight"] < 0.75 for f in s["forward"]["folds"])          # the folds had fewer blocks: more shrinkage
    # the unconstrained optimum 0.6 * ratio (about 1/3) is below the bound: the knot stops at the bound
    b = _cell(rep, 2, 1)
    ratio_b, _ = _closed_form(led, art, (2, 1))
    assert 0.6 * ratio_b < BOUNDS[0] and b["decision"] == UPDATED and b["blocks"] >= FULL_BLOCKS
    assert b["new_multiplier"] == BOUNDS[0] and b["ratio"] == pytest.approx(BOUNDS[0] / 0.6, rel=1e-12)
    assert b["forward"]["passed"]
    # left alone
    few = _cell(rep, 0, 3)
    assert (few["decision"], few["reason"], few["n"]) == (KEPT, "too_few_rows", 12)
    assert few["new_multiplier"] == few["old_multiplier"] == 1.0 and few["forward"] is None and few["forward_before"] is None
    blk = _cell(rep, 0, 5)
    assert (blk["decision"], blk["reason"], blk["n"], blk["blocks"]) == (KEPT, "too_few_blocks", 40, 4)
    assert blk["new_multiplier"] == blk["old_multiplier"] == 1.2 and blk["forward"] is None
    # rows outside the knots and rows of another model are reported, never used
    assert rep["ignored_cells"] == [{"d": 3, "h": 1, "n": 5, "reason": "not_a_calibration_knot"}]
    ev = rep["evidence"]
    assert ev["model_rows"] == {"live": w["n_issued"] - 40, "live_unverified": 0, "retrospective": 0}
    assert ev["other_model_rows"]["live"] == 40 and ev["other_calibration_rows"]["live"] == 0
    assert ev["rows_used"] == w["n_issued"] - 40 - 5 == sum(c["n"] for c in rep["cells"])
    assert ev["ledger_counts"]["settled"] == {"live": w["n_issued"], "live_unverified": 0, "retrospective": 0}
    assert ev["cut"] == rep["asof"] == w["clock"].now and ev["fit_span"][1] == rep["asof"]
    fw = rep["forward"]
    assert fw["cells_validated"] == [[0, 1], [1, 1], [2, 1]] and fw["after_decided"] == fw["after_candidate"] < fw["before"]
    assert json.loads(json.dumps(rep)) == rep                                      # the report is plain JSON


def test_the_child_is_a_new_artifact_with_the_parents_tensors_and_the_parent_file_is_untouched(main_world):
    w = main_world
    rep, art, root = w["rep"], w["art"], w["root"]
    assert file_sha256(root / "parent.rmf") == w["parent_sha"] == rep["parent"]["file_sha256"]
    assert _dump(w["led"].path) == w["db_before"]                                  # the ledger was only read
    child = load_artifact(root / "child.rmf")                                      # digest and model id verified
    ch = rep["child"]
    assert child.model_id == ch["model_id"] != art.model_id and ch["file_sha256"] == file_sha256(root / "child.rmf")
    assert child.parent_model_id == art.model_id == rep["parent"]["model_id"] and child.update_kind == UPDATE_KIND
    assert art.parent_model_id is None and art.update_kind == "train"
    assert sorted(child.tensors) == sorted(art.tensors)
    for name, a in art.tensors.items():
        b = child.tensors[name]
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert child.configs == art.configs and child.kind == art.kind and child.scope["supported"] == art.scope["supported"]
    cal = child.calibration
    assert cal["method"] == "sigma_scale" and cal["bounds"] == BOUNDS and cal["weights_version"] == "protocol_weights_v1"
    assert cal["fit_span"] == rep["evidence"]["fit_span"] and cal["data_version"].startswith("ledger:")
    assert cal["selection_rule"] == "rolling_origin_k3"
    fb = cal["feedback"]
    assert fb["parent_model_id"] == art.model_id and fb["asof"] == rep["asof"] and fb["evidence_class"] == "live"
    assert fb["parent_calibration_version"] == calibration_version(art.calibration) and fb["params"] == rep["params"]
    assert fb["changed"] == [[0, 1], [1, 1], [2, 1]] and fb["rows_used"] == rep["evidence"]["rows_used"]
    parent_knots = {(k["d"], k["h"]): k for k in art.calibration["knots"]}
    for k in cal["knots"]:
        c = _cell(rep, k["d"], k["h"])
        assert k["scale"] == c["new_multiplier"] and BOUNDS[0] <= k["scale"] <= BOUNDS[1]
        if c["decision"] == KEPT:
            assert k == parent_knots[(k["d"], k["h"])]                             # the parent's record, verbatim
        else:
            assert k["source"] == "feedback" and k["parent_scale"] == c["old_multiplier"] and k["n"] == c["n"]
    assert calibration_version(cal) == ch["calibration_version"] == child.scope["versions"]["calibration"]
    assert calibration_version(cal) != calibration_version(art.calibration)
    assert ch["issued_calibration_version"] == issued_calibration_version(cal) != rep["parent"]["issued_calibration_version"]
    # scope: the parent's evidence is historical; the information cut moves forward
    assert child.scope["validated"] == [] and child.scope["parent_validated"] == art.scope["validated"] != []
    assert child.scope["available_from"] == ch["available_from"] == rep["evidence"]["last_information_used"] > T0
    assert child.scope["available_from"] <= rep["asof"] and child.scope["versions"]["label"] == "lv"
    from rmf import __version__ as running                                        # the code that wrote the child
    assert child.scope["versions"]["code"] == running
    assert child.scope["versions"]["parent_code"] == art.scope["versions"].get("code")       # kept in the lineage
    assert child.meta["system"] == "hand" and child.meta["feedback"]["parent_file_sha256"] == w["parent_sha"]


def test_an_existing_out_path_is_refused_and_nothing_is_written(main_world, tmp_path):
    w = main_world
    root = w["root"]
    child_sha = file_sha256(root / "child.rmf")
    other = tmp_path / "notes.txt"
    other.write_text("keep me", encoding="utf-8")
    for out in (root / "child.rmf", root / "parent.rmf", other):
        with pytest.raises(FileExistsError):
            recalibrate_from_ledger(root / "parent.rmf", w["led"], out, asof=None, full_blocks=FULL_BLOCKS)
    assert file_sha256(root / "child.rmf") == child_sha and file_sha256(root / "parent.rmf") == w["parent_sha"]
    assert other.read_text(encoding="utf-8") == "keep me"
    # a second run to a fresh path reproduces the same model (the id does not depend on the path or the wall clock)
    again = recalibrate_from_ledger(root / "parent.rmf", w["led"], tmp_path / "again.rmf", asof=w["rep"]["asof"],
                                    full_blocks=FULL_BLOCKS)
    assert again["child"]["model_id"] == w["rep"]["child"]["model_id"] and again["cells"] == w["rep"]["cells"]


def test_the_fit_is_tied_to_the_ledger_references_and_a_1_0_0_ledger_gives_the_same_result(main_world, tmp_path):
    """Keyed rows (1.1): a learning example is a row of its forecast_key; the same rows in a ledger written by release
    1.0.0 (rmf-ledger/v1, no keys) give exactly the earlier result, the identity of the fit included."""
    from test_ledger import v1_ledger_file

    w = main_world
    root, fs = w["root"], w["fs"]
    base = w["rep"]
    base_cal = load_artifact(root / "child.rmf").calibration
    # (1) the 1.0.0 file: the same report (cells, decisions), the same child calibration, the data_version of 1.0.0
    v1 = tmp_path / "v1.sqlite"
    v1_ledger_file(v1)
    clock = Clock(T0)
    with Ledger(v1, clock=clock) as led:
        assert not led.keyed
        _live_loop(led, clock, w["store"], fs)
        rep1 = recalibrate_from_ledger(root / "parent.rmf", led, tmp_path / "c1.rmf", asof=base["asof"],
                                       full_blocks=FULL_BLOCKS)
    cal1 = load_artifact(tmp_path / "c1.rmf").calibration
    assert rep1["cells"] == base["cells"] and rep1["child"]["model_id"] == base["child"]["model_id"]
    assert cal1["data_version"] == base_cal["data_version"]
    # (2) the same forecasts KEYED (each its own information set): the same fit; its data_version hashes the keys
    keyed = [dataclasses.replace(f, forecast_key=f"fk1-{i:040x}:{f.d}:{f.h}") for i, f in enumerate(fs)]
    clock = Clock(T0)
    with Ledger(tmp_path / "v2.sqlite", clock=clock) as led:
        assert led.keyed
        _live_loop(led, clock, w["store"], keyed)
        feed = led.settled_rows(asof=base["asof"])
        assert all(list(a["ref"]) == list(a["forecast_key"]) for a in feed.values())
        rep2 = recalibrate_from_ledger(root / "parent.rmf", led, tmp_path / "c2.rmf", asof=base["asof"],
                                       full_blocks=FULL_BLOCKS)
    cal2 = load_artifact(tmp_path / "c2.rmf").calibration
    assert rep2["cells"] == base["cells"] and [k["scale"] for k in cal2["knots"]] == [k["scale"] for k in base_cal["knots"]]
    assert cal2["data_version"] != cal1["data_version"] and cal2["data_version"].startswith("ledger:")


def test_malformed_requests_are_refused(main_world, tmp_path):
    w = main_world
    parent, led = w["root"] / "parent.rmf", w["led"]
    bad = [dict(evidence="all"), dict(metric="crps"), dict(min_rows=0), dict(min_blocks=0), dict(forward_blocks=1),
           dict(min_blocks=20, full_blocks=10), dict(min_gain=-1.0), dict(min_rows=2.5), dict(asof=w["clock"].now + 1),
           dict(asof=1.5)]
    for kw in bad:
        with pytest.raises(FeedbackError):
            recalibrate_from_ledger(parent, led, tmp_path / "x.rmf", **{"asof": None, **kw})
    conformal = _parent(tmp_path / "conformal.rmf", {(0, 1): 1.0}, method="conformal_quantile")
    assert conformal.calibration["method"] == "conformal_quantile"
    with pytest.raises(FeedbackError, match="not supported"):
        recalibrate_from_ledger(tmp_path / "conformal.rmf", led, tmp_path / "x.rmf", asof=None)
    outside = _parent(tmp_path / "outside.rmf", {(0, 1): 3.0})                      # a knot outside its own bounds
    assert outside.calibration["knots"][0]["scale"] == 3.0
    with pytest.raises(FeedbackError, match="outside"):
        recalibrate_from_ledger(tmp_path / "outside.rmf", led, tmp_path / "x.rmf", asof=None)
    with pytest.raises(LedgerError):
        recalibrate_from_ledger(parent, tmp_path / "no-ledger.sqlite", tmp_path / "x.rmf", asof=None)
    assert not (tmp_path / "x.rmf").exists() and not (tmp_path / "no-ledger.sqlite").exists()


def test_independent_blocks_counts_disjoint_label_windows():
    assert independent_blocks([], []) == 0
    assert independent_blocks([0, 10, 20], [10, 20, 30]) == 3                      # back to back: disjoint
    assert independent_blocks([0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]) == 2          # h = 3 issued every bar
    assert independent_blocks([0, 0, 0, 10, 10], [10, 10, 5, 20, 15]) == 2          # several targets at one time count once
    assert independent_blocks([5, 0], [6, 100]) == 1                               # the short window is the one kept


# ------------------------------------------------------------------------------------------------- too little evidence
def test_no_settled_rows_or_too_few_rows_keep_the_parent_calibration(tmp_path):
    store = _store(70, seed=3)
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.5, (0, 3): 0.9})
    sha = file_sha256(tmp_path / "parent.rmf")
    clock = Clock(T0)
    out = tmp_path / "child.rmf"
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        def run(**kw):
            rep = recalibrate_from_ledger(tmp_path / "parent.rmf", led, out, **{"asof": None, **kw})
            assert rep["decision"] == PARENT_KEPT and rep["child"] is None and not out.exists()
            assert rep["summary"] == {"updated": [], "shrunk": [], "kept": [[0, 1], [0, 3]]}
            assert all(c["new_multiplier"] == c["old_multiplier"] and c["decision"] == KEPT for c in rep["cells"])
            assert any("no artifact was written" in x for x in rep["notes"]) and json.dumps(rep)
            return rep

        rep = run()                                                              # an empty ledger
        assert [c["reason"] for c in rep["cells"]] == ["no_rows", "no_rows"] and rep["evidence"]["rows_used"] == 0
        assert rep["evidence"]["fit_span"] is None and rep["forward"]["before"] is None
        fs = [_fc(store, art, SA, k, 0, 1, 3.0 * SIG) for k in range(WARM, WARM + 20)]       # sigma three times too wide
        _live_loop(led, clock, store, fs, final_settle=False)
        rep = run(asof=fs[0].asof + MINUTE)                                      # ... but as known before any outcome
        assert _cell(rep, 0, 1)["reason"] == "no_rows" and rep["evidence"]["ledger_counts"]["settled"]["live"] == 0
        clock.now = _end(store)
        led.settle_due(store)
        rep = run()                                                              # 20 matured rows: below min_rows = 30
        c = _cell(rep, 0, 1)
        assert (c["n"], c["blocks"], c["reason"], c["ratio"]) == (20, 20, "too_few_rows", None) and c["forward"] is None
        assert _cell(rep, 0, 3)["reason"] == "no_rows" and rep["evidence"]["rows_used"] == 20
        rep = run(min_rows=10, min_blocks=25, full_blocks=25)                    # enough rows, too few independent blocks
        assert _cell(rep, 0, 1)["reason"] == "too_few_blocks"
        rep = run(min_rows=14, min_blocks=10, full_blocks=10)                    # fit allowed; no forward fold can be fitted
        c = _cell(rep, 0, 1)
        assert c["reason"] == "forward_fit_slices_too_small" and c["ratio"] < 0.6 and c["forward"]["passed"] is False
        assert [f["abstained"] for f in c["forward"]["folds"]] == ["too_few_rows", "too_few_rows"]
        rep = run(min_rows=10, min_blocks=5, forward_blocks=30)                  # more forward blocks than time stamps
        assert _cell(rep, 0, 1)["reason"] == "too_few_forward_blocks"
    assert file_sha256(tmp_path / "parent.rmf") == sha


# ------------------------------------------------------------------------------------------------- forward validation
def test_forward_validation_rejects_a_recalibration_that_does_not_help_later(tmp_path):
    n = 200
    vol = np.where(np.arange(n) < 75, 0.5 * SIG, SIG)          # a calm first third, then the volatility the model expects
    store = _store(n, seed=4, vol=vol)
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.0})
    fs = [_fc(store, art, sid, k, 0, 1, SIG) for k in range(WARM, n - 1) for sid in (SA, SB)]
    clock = Clock(T0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        _live_loop(led, clock, store, fs)
        a = led.settled_rows()[(0, 1)]
        # fitted on ALL rows (in sample) a narrower sigma looks better: a fit-and-overwrite step would change the model
        naive = fit_sigma_scale(a["weights"], a["loc"], a["scale"], a["y"], np.zeros(len(a["y"]), dtype=int),
                                np.ones(len(a["y"]), dtype=int), [(0, 1)], bounds=(0.5, 2.0))["knots"][0]
        assert naive["scale"] < 0.92 and naive["nll_after"] < naive["nll_before"] - 0.01
        for metric in ("scrps", "nll"):
            rep = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "child.rmf", asof=None, metric=metric)
            c = _cell(rep, 0, 1)
            assert rep["decision"] == PARENT_KEPT and rep["child"] is None and not (tmp_path / "child.rmf").exists()
            assert (c["decision"], c["reason"]) == (KEPT, "no_forward_gain") and c["new_multiplier"] == 1.0
            assert c["ratio"] == pytest.approx(naive["scale"], rel=1e-9) and c["blocks"] >= 30    # evidence was not the problem
            f = c["forward"]
            assert f["passed"] is False and f["metric"] == metric and f["gain"] < 0
            assert f["scrps_after"] > f["scrps_before"] and f["nll_after"] > f["nll_before"]     # worse on the later blocks
            assert c["forward_after"] > c["forward_before"]
            assert [x["abstained"] for x in f["folds"]] == [None, None]
            assert f["folds"][0]["candidate_multiplier"] < f["folds"][1]["candidate_multiplier"] < 1.0
            assert rep["forward"]["after_decided"] == rep["forward"]["before"] < rep["forward"]["after_candidate"]
    # the acceptance margin is an argument: a real but small gain can be asked to clear it
    wide = _parent(tmp_path / "wide.rmf", {(0, 1): 1.0})
    store2 = _store(n, seed=6)
    fs2 = [_fc(store2, wide, sid, k, 0, 1, 1.3 * SIG) for k in range(WARM, n - 1) for sid in (SA, SB)]
    clock2 = Clock(T0)
    with Ledger(tmp_path / "l2.sqlite", clock=clock2) as led:
        _live_loop(led, clock2, store2, fs2)
        rep = recalibrate_from_ledger(tmp_path / "wide.rmf", led, tmp_path / "c1.rmf", asof=None, min_gain=0.5)
        c = _cell(rep, 0, 1)
        assert rep["decision"] == PARENT_KEPT and c["reason"] == "no_forward_gain" and 0 < c["forward"]["gain"] < 0.5
        rep = recalibrate_from_ledger(tmp_path / "wide.rmf", led, tmp_path / "c2.rmf", asof=None)
        assert rep["decision"] == RECALIBRATED and _cell(rep, 0, 1)["new_multiplier"] == pytest.approx(1 / 1.3, rel=0.15)


# ------------------------------------------------------------------------------------------------- evidence classes
def test_retrospective_unverified_and_foreign_rows_are_not_used_by_default(tmp_path):
    n = 130
    store = _store(n, seed=8)
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.5})
    ks = range(WARM, n - 1)
    clock = Clock(T0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        # live, but not this model's forecasts: another model id, and this model id under another calibration version
        live_other = [_fc(store, art, SA, k, 0, 1, 2 * SIG, tag="m2", model_id="another-model") for k in ks]
        live_cal = [_fc(store, art, SB, k, 0, 1, 2 * SIG, tag="c2", cal_version="0123456789ab") for k in ks]
        _live_loop(led, clock, store, live_other + live_cal)
        assert clock.now == _end(store)                           # everything below is recorded after the outcomes exist
        for k in ks:
            led.issue(_fc(store, art, SA, k, 0, 1, 2 * SIG, tag="retro"), issued_mode="retrospective")
            led.issue(dataclasses.replace(_fc(store, art, SB, k, 0, 1, 2 * SIG, tag="claimed"), issued_at=clock.now),
                      issued_mode="live")                         # says "live", recorded when the outcome was knowable
        assert len(led.settle_due(store)["settled"]) == 2 * len(ks)
        rep = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "child.rmf", asof=None)
        c = _cell(rep, 0, 1)
        assert rep["decision"] == PARENT_KEPT and not (tmp_path / "child.rmf").exists()
        assert (c["n"], c["reason"], c["new_multiplier"]) == (0, "no_rows", 1.5)
        ev = rep["evidence"]
        assert ev["model_rows"] == {"live": 0, "live_unverified": len(ks), "retrospective": len(ks)}
        assert ev["other_model_rows"]["live"] == len(ks) and ev["other_calibration_rows"]["live"] == len(ks)
        assert ev["ledger_counts"]["settled"] == {"live": 2 * len(ks), "live_unverified": len(ks), "retrospective": len(ks)}
        assert any("another calibration_version" in x for x in rep["notes"])
        # Recorded together after all score folds: explicit analysis may fit the full-sample ratio, but no historical
        # fold could have used any of these ledger outcomes.
        for cls, out in ((CLASS_RETRO, "retro.rmf"), (CLASS_LIVE_UNVERIFIED, "unverified.rmf")):
            rep = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / out, asof=None, evidence=cls)
            c = _cell(rep, 0, 1)
            ratio, m = _closed_form(led, art, (0, 1), evidence=cls)
            assert rep["decision"] == PARENT_KEPT and rep["evidence_class"] == cls and rep["forward_evidence"] is False
            assert c["n"] == m == len(ks) and c["ratio"] == pytest.approx(ratio, rel=1e-5)
            assert c["new_multiplier"] == 1.5 and c["reason"] == feedback.R_NO_FORWARD_FIT
            assert any("not forward evidence" in x for x in rep["notes"])
            assert not (tmp_path / out).exists()


# ------------------------------------------------------------------------------------------------- the as-of cut
@pytest.mark.parametrize("record_delay,n_fit", [(0, 1), (DAY_NS, 0), (DAY_NS + DAY_NS // 2, 0)])
def test_rolling_feedback_uses_only_recorded_outcomes_and_the_settled_revision(tmp_path, record_delay, n_fit):
    closes = T0 + np.arange(5, dtype=np.int64) * DAY_NS
    t0, t1, t2, t3, _ = map(int, closes)
    revision_time = t2 + DAY_NS // 2
    bars = mk_bars([100., 101., 100., 101., 105.], closes, bar_seconds=DAY, iid="AAA")
    revision = bars.iloc[[1]].copy()
    revision.loc[:, ["available_at", "received_at"]] = revision_time
    revision.loc[:, "revision_id"] = 1
    revision.loc[:, ["open", "high", "low", "close"]] = 200.
    store = Store.build(pd.concat([bars, revision], ignore_index=True), meta_for("AAA"), name="revised-exit")
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.0})
    first, check = (_fc(store, art, SA, index, 0, 1, .01) for index in (0, 2))
    assert first.asof == t0 and check.asof == t2
    clock = Clock(t0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        led.issue(first, issued_mode="live")
        first_record_at = t1 + record_delay
        early = first_record_at < t2
        if early:
            clock.now = first_record_at
            outcome = led.settle(first.forecast_id, store)
        clock.now = t2
        led.issue(check, issued_mode="live")
        if not early:
            clock.now = first_record_at
            outcome = led.settle(first.forecast_id, store)
        clock.now = t3
        led.settle(check.forecast_id, store)
        rows = led.settled_rows()[(0, 1)]
    assert outcome.exit_due == t1 and outcome.recorded_at == first_record_at
    assert rows["exit_available"][0] == outcome.exit_available == (revision_time if first_record_at >= revision_time else t1)
    forecast = feedback._forward(rows, 1., .5, 2., dict(forward_blocks=2, min_rows=1, min_blocks=1,
                                                        full_blocks=1, metric="nll", min_gain=0.))
    fold = forecast["folds"][0]
    assert fold["n_fit"] == n_fit and fold["n_purged"] == 1 - n_fit
    assert fold["fit_max_information_at"] == (first_record_at if n_fit else None)
    assert fold["fit_max_label_available_at"] == (t1 if n_fit else None)


def test_late_entry_revision_extends_the_complete_label_window(tmp_path):
    closes = T0 + np.arange(5, dtype=np.int64) * DAY_NS
    t0, _, t2, t3, t4 = map(int, closes)
    revision_time = t3 + DAY_NS // 2
    bars = mk_bars([100., 100., 110., 105., 108.], closes, bar_seconds=DAY, iid="AAA")
    revision = bars.iloc[[1]].copy()
    revision.loc[:, ["available_at", "received_at"]] = revision_time
    revision.loc[:, "revision_id"] = 1
    revision.loc[:, ["open", "high", "low", "close"]] = 200.
    store = Store.build(pd.concat([bars, revision], ignore_index=True), meta_for("AAA"), name="revised-entry")
    art = _parent(tmp_path / "parent.rmf", {(1, 1): 1.0})
    first, second = (_fc(store, art, SA, index, 1, 1, .01) for index in (0, 2))
    clock = Clock(t0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        led.issue(first, issued_mode="live")
        clock.now = t2
        led.issue(second, issued_mode="live")
        clock.now = revision_time + 1
        settled = led.settle(first.forecast_id, store)
        clock.now = t4
        led.settle(second.forecast_id, store)
        rows = led.settled_rows()[(1, 1)]
    assert rows["entry_available"][0] == settled.entry_available == revision_time
    assert rows["exit_available"][0] == settled.exit_available == t2
    assert settled.realized_log_return == pytest.approx(np.log(110. / 200.))
    proposal = feedback._propose(rows, np.arange(2), 1., .5, 2., dict(min_rows=1, min_blocks=1, full_blocks=2))
    assert proposal["n"] == 2 and proposal["blocks"] == 1 and proposal["weight"] == .5


def test_outcomes_recorded_after_asof_do_not_change_the_result(tmp_path):
    n, k_cut = 230, 130
    vol = np.where(np.arange(n) <= k_cut + 2, SIG, 4.0 * SIG)   # after the cut the market becomes four times as volatile
    store = _store(n, seed=9, vol=vol)
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.5, (0, 3): 1.0})
    scale = {1: 1.25 * 1.5 * SIG, 3: 1.6 * SIG * np.sqrt(3)}
    fs = [_fc(store, art, sid, k, 0, h, scale[h]) for k in range(WARM, n - 3) for sid in (SA, SB) for h in (1, 3)]
    t_cut = int(store.data(SA).available[k_cut]) + 2 * MINUTE
    early, late = [f for f in fs if f.asof < t_cut], [f for f in fs if f.asof >= t_cut]
    clock = Clock(T0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        _live_loop(led, clock, store, early, final_settle=False)
        clock.now = t_cut
        pending = led.pending()                                   # issued before the cut, outcome not yet knowable
        assert len(pending) == 2 * 1 + 2 * 3 and len(early) == 4 * (k_cut + 1 - WARM)
        first = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "first.rmf", asof=None)
        assert first["decision"] == RECALIBRATED and first["asof"] == t_cut
        c1 = _cell(first, 0, 1)
        assert c1["n"] == 2 * (k_cut - WARM) and c1["new_multiplier"] == pytest.approx(0.8, rel=0.15)
        assert all(c["last_label_available_at"] <= t_cut for c in first["cells"])
        assert first["evidence"]["ledger_counts"]["unsettled_or_excluded"] == len(pending)

        _live_loop(led, clock, store, late)                       # life goes on: the pending rows mature, new ones follow
        assert led.pending() == [] and clock.now == _end(store)
        again = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "again.rmf", asof=t_cut)
        iso = datetime.fromtimestamp(t_cut // 10**9, tz=timezone.utc).isoformat()
        as_iso = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "iso.rmf", asof=iso)
        for rep, name in ((again, "again.rmf"), (as_iso, "iso.rmf")):
            assert rep["asof"] == t_cut and rep["cells"] == first["cells"] and rep["evidence"] == first["evidence"]
            assert rep["forward"] == first["forward"] and rep["child"]["model_id"] == first["child"]["model_id"]
            assert load_artifact(tmp_path / name).calibration == load_artifact(tmp_path / "first.rmf").calibration
        # ... although the later outcomes would have told a very different story
        now = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "now.rmf", asof=None)
        c_now = _cell(now, 0, 1)
        assert c_now["n"] == 2 * (n - 3 - WARM) and c_now["ratio"] > 1.5 * c1["ratio"]
        assert now["evidence"]["last_information_used"] > t_cut >= first["evidence"]["last_information_used"]
        if now["child"] is not None:
            assert now["child"]["model_id"] != first["child"]["model_id"]
        with pytest.raises(FeedbackError, match="after the ledger clock"):
            recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "future.rmf", asof=clock.now + 1)


# ------------------------------------------------------------------------------------------------- a parent without calibration
def test_a_parent_without_calibration_gets_sigma_scale_knots(tmp_path):
    n = 150
    store = _store(n, seed=10)
    art = _parent(tmp_path / "parent.rmf", {(0, 1): 1.0, (0, 3): 1.0}, method="none")
    assert art.calibration["method"] == "none" and art.calibration["bounds"] == [1.0, 1.0]
    fs = [_fc(store, art, sid, k, 0, 1, 1.6 * SIG) for k in range(WARM, n - 1) for sid in (SA, SB)]
    clock = Clock(T0)
    with Ledger(tmp_path / "l.sqlite", clock=clock) as led:
        _live_loop(led, clock, store, fs)
        rep = recalibrate_from_ledger(tmp_path / "parent.rmf", led, tmp_path / "child.rmf", asof=None)
        ratio, _ = _closed_form(led, art, (0, 1))
    assert rep["decision"] == RECALIBRATED and rep["bounds"] == BOUNDS            # the bounds of the artifact's config
    cal = load_artifact(tmp_path / "child.rmf").calibration
    assert cal["method"] == "sigma_scale" and cal["feedback"]["parent_method"] == "none"
    k01, k03 = cal["knots"]
    assert (k01["d"], k01["h"]) == (0, 1) and k01["scale"] == pytest.approx(ratio, rel=1e-5)
    assert k01["scale"] == pytest.approx(1 / 1.6, rel=0.15) and k01["parent_scale"] == 1.0
    assert k03 == {"d": 0, "h": 3, "scale": 1.0, "n": 0, "nll_before": None, "nll_after": None}


# ------------------------------------------------------------------------------------------------- command line
def test_the_command_line_wrapper_writes_the_child_and_the_report(main_world, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("feedback_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = main_world
    cut = w["rep"]["asof"]
    iso = datetime.fromtimestamp(cut // 10**9, tz=timezone.utc).isoformat()
    assert iso_to_ns(iso) == cut
    args = ["--artifact", str(w["root"] / "parent.rmf"), "--ledger", str(w["led"].path), "--asof", iso,
            "--full-blocks", str(FULL_BLOCKS)]
    out, js = tmp_path / "cli" / "child.rmf", tmp_path / "cli" / "report.json"
    assert mod.main(args + ["--out", str(out), "--json", str(js)]) == 0
    text = capsys.readouterr().out
    assert "decision: recalibrated" in text and "d=0 h=1" in text and "updated" in text and "too_few_rows" in text
    rep = json.loads(js.read_text(encoding="utf-8"))
    assert rep["cells"] == w["rep"]["cells"] and rep["child"]["model_id"] == w["rep"]["child"]["model_id"]
    assert load_artifact(out).model_id == rep["child"]["model_id"]
    assert mod.main(args + ["--out", str(out)]) == 2                              # the child exists
    assert mod.main(args + ["--out", str(tmp_path / "cli" / "c2.rmf"), "--json", str(js)]) == 2     # the report exists
    assert not (tmp_path / "cli" / "c2.rmf").exists()
    assert mod.main(args + ["--out", str(tmp_path / "cli" / "c3.rmf"), "--min-rows", "100000"]) == 0
    assert "decision: parent_kept (no artifact written)" in capsys.readouterr().out
    assert not (tmp_path / "cli" / "c3.rmf").exists() and file_sha256(w["root"] / "parent.rmf") == w["parent_sha"]


# ------------------------------------------------------------------------------------------------- with api.predict
N_DAYS = 60
QS = [Query(0, 1), Query(0, 3), Query(1, 1)]
FIRST = iso_to_ns("2015-11-18T00:00:00+00:00")


@pytest.fixture(scope="module")
def net_world(tmp_path_factory):
    """A tiny trained net whose calibration is then made deliberately too wide (every knot at 2.0), run live for N_DAYS."""
    root = tmp_path_factory.mktemp("feedback-net")
    bars, inst = make_async_bars(4, 440, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="feedback-world")
    cfg = _train_cfg(epochs=1)
    trainer.train(cfg, root / "trained", device="cpu", weights=WEIGHTS, store=store)
    trained = load_artifact(root / "trained" / "model.rmf")
    wide_cal = json.loads(json.dumps(trained.calibration))
    for k in wide_cal["knots"]:
        k["scale"] = 2.0
    save_artifact(root / "wide.rmf", kind=trained.kind, tensors=trained.tensors, configs=trained.configs, scope=trained.scope,
                  calibration=wide_cal, meta=trained.meta)
    wide = api.load_members(root / "wide.rmf", "cpu")
    prep = prepare(store, FeatureConfig.from_config(cfg))
    sids = inst["truth"]["sids"]
    clock = Clock(0)
    led = Ledger(root / "ledger.sqlite", clock=clock)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(time, "time_ns", clock)                       # the forecaster's wall clock is the simulated clock
        for day in range(N_DAYS):
            asof = FIRST + day * DAY_NS
            clock.now = asof + MINUTE
            for p in predict(wide, None, sids, None, asof=asof, queries=QS, device="cpu", prepared=prep):
                assert p.status == "OK" and p.issued_mode == "live"
                led.issue(p)
            assert led.settle_due(store)["rejected"] == {}
    finally:
        mp.undo()
    clock.now = FIRST + N_DAYS * DAY_NS
    sha = file_sha256(root / "wide.rmf")
    rep = recalibrate_from_ledger(root / "wide.rmf", led, root / "child.rmf", asof=None)
    yield {"root": root, "store": store, "prep": prep, "sids": sids, "trained": trained, "wide": wide, "led": led,
           "clock": clock, "rep": rep, "sha": sha}
    led.close()


def test_the_ledger_rows_of_a_real_model_recover_its_own_calibration(net_world):
    w = net_world
    rep, led, trained = w["rep"], w["led"], w["trained"]
    parent = w["wide"][0].art
    assert rep["decision"] == RECALIBRATED and file_sha256(w["root"] / "wide.rmf") == w["sha"]
    feed = led.settled_rows()
    assert sorted(feed) == [(0, 1), (0, 3), (1, 1)]
    for dh, a in feed.items():
        # the forecasts carry the version this module expects for the parent's calibration (the formula lives in rmf.api)
        assert set(a["calibration_version"]) == {issued_calibration_version(parent.calibration)}
        assert set(a["model_id"]) == {parent.model_id}
    trained_knots = {(k["d"], k["h"]): k["scale"] for k in trained.calibration["knots"]}
    assert rep["summary"]["kept"] == [] and rep["summary"]["updated"] != []
    for c in rep["cells"]:
        dh = (c["d"], c["h"])
        a = feed[dh]
        n = len(a["y"])
        assert c["n"] == n and c["old_multiplier"] == 2.0 and c["decision"] in (UPDATED, SHRUNK) and c["forward"]["passed"]
        assert c["shrink_weight"] == min(1.0, c["blocks"] / 30)
        # independent route to the same number: strip the parent's multiplier from the issued sigmas and fit the ABSOLUTE
        # multiplier of the raw model -> it must equal parent * ratio (no double scaling)
        raw = fit_sigma_scale(a["weights"], a["loc"], a["scale"] / 2.0, a["y"], np.zeros(n, dtype=int), np.ones(n, dtype=int),
                              [(0, 1)], bounds=(0.5, 2.0), min_rows=1)["knots"][0]["scale"]
        assert 2.0 * c["ratio"] == pytest.approx(raw, rel=1e-6)
        assert c["new_multiplier"] == pytest.approx(2.0 * (raw / 2.0) ** c["shrink_weight"], rel=1e-6)
        # the parent was the trained model made too wide by the factor 2.0 / c_trained: the feedback step finds its way
        # back to (about) the multiplier training had fitted on other data
        assert 2.0 * c["ratio"] == pytest.approx(trained_knots[dh], rel=0.2)
        assert c["forward_after"] < c["forward_before"]


def test_the_child_predicts_through_the_unchanged_api_with_parent_scales_times_the_ratio(net_world, monkeypatch):
    w = net_world
    rep, root, prep, sids = w["rep"], w["root"], w["prep"], w["sids"]
    parent_art = w["wide"][0].art
    child_art = load_artifact(root / "child.rmf")
    for name, a in parent_art.tensors.items():
        assert child_art.tensors[name].tobytes() == a.tobytes() and child_art.tensors[name].dtype == a.dtype
    assert child_art.parent_model_id == parent_art.model_id and child_art.update_kind == UPDATE_KIND
    factor = {(c["d"], c["h"]): c["new_multiplier"] / c["old_multiplier"] for c in rep["cells"]}
    assert all(f < 0.75 for f in factor.values())
    asof = FIRST + N_DAYS * DAY_NS                                 # the first day after the information cut
    args = dict(asof=asof, queries=QS, device="cpu", prepared=prep)
    p_parent = predict(root / "wide.rmf", None, sids, None, **args)
    p_child = predict(root / "child.rmf", None, sids, None, **args)
    assert len(p_child) == len(p_parent) == len(sids) * len(QS)
    for a, b in zip(p_parent, p_child):
        fa, fb = a.forecast, b.forecast
        assert a.status == b.status == "OK" and (fa.target_stream, fa.d, fa.h) == (fb.target_stream, fb.d, fb.h)
        assert fb.weights == fa.weights and fb.loc == fa.loc                       # only the sigmas move
        np.testing.assert_allclose(fb.scale, np.asarray(fa.scale) * factor[(fa.d, fa.h)], rtol=1e-12)
        assert fa.model_id == parent_art.model_id and fb.model_id == child_art.model_id == rep["child"]["model_id"]
        assert fb.calibration_version == rep["child"]["issued_calibration_version"] != fa.calibration_version
        assert fb.forecast_id != fa.forecast_id and fb.scope_version == fa.scope_version
        wa, wb = a.numbers["interval"], b.numbers["interval"]
        assert wb["upper_bps"] - wb["lower_bps"] < wa["upper_bps"] - wa["lower_bps"]
        assert b.numbers["return_std_bps"] < a.numbers["return_std_bps"]
        assert "RETROSPECTIVE" not in b.warnings and "UNVALIDATED_COMBINATION" in b.warnings
    # before its information cut the child is retrospective (its calibration has seen those outcomes); the parent is not
    early = FIRST + 10 * DAY_NS
    assert "RETROSPECTIVE" in predict(root / "child.rmf", None, sids[:1], None, asof=early, queries=QS[:1], device="cpu",
                                      prepared=prep)[0].warnings
    assert "RETROSPECTIVE" not in predict(root / "wide.rmf", None, sids[:1], None, asof=early, queries=QS[:1], device="cpu",
                                          prepared=prep)[0].warnings
    # the child's forecasts enter the same ledger as a model of their own; the parent's rows stay what they were
    led, clock = w["led"], w["clock"]
    before = led.metrics()["counts"]["issued"]["live"]
    clock.now = asof + MINUTE
    monkeypatch.setattr(time, "time_ns", clock)
    for p in predict(root / "child.rmf", None, sids, None, **args):
        led.issue(p)
    assert led.metrics()["counts"]["issued"]["live"] == before + len(sids) * len(QS)
    again = recalibrate_from_ledger(root / "wide.rmf", led, root / "again.rmf", asof=rep["asof"])
    assert again["cells"] == rep["cells"] and again["child"]["model_id"] == rep["child"]["model_id"]


def test_feedback_cycle_integrates_real_ledger_recalibration_without_promotion(main_world, tmp_path, monkeypatch):
    """The drift gate and native feedback write a valid candidate, never modify the parent."""
    from rmf import latvora, monitor

    w = main_world
    parent = w["root"] / "parent.rmf"
    candidate = tmp_path / "feedback_candidate.rmf"
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_REFIT, "evidence": kw["evidence"]})
    result = latvora.feedback_cycle(
        parent, w["led"], candidate,
        calibration_thresholds={"full_blocks": FULL_BLOCKS})
    assert result["decision"] == "candidate_created"
    assert result["candidate_path"] == str(candidate)
    assert result["calibration"]["decision"] == RECALIBRATED
    assert load_artifact(candidate).parent_model_id == w["art"].model_id
    assert file_sha256(parent) == w["parent_sha"]
    assert not result["promoted"] and not result["parent_weights_changed"]


def test_mixed_rules_cannot_fit_or_promote_a_standardised_feedback_knot(monkeypatch):
    monkeypatch.setattr(feedback, "_propose", lambda *_: pytest.fail("mixed standardisers reached proposal"))
    rows = {"y": np.array([0., .1]), "standardiser_rule": np.array(["floor=.01", "floor=.1"], dtype=object)}
    cell = feedback._cell(rows, 0, 1, 1., .5, 2., {"metric": "scrps"})
    assert cell["decision"] == feedback.KEPT and cell["forward"] is None and cell["n"] == 2
    assert cell["reason"] == "mixed_standardiser_rules"
