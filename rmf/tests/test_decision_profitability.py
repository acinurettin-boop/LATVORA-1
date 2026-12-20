"""Public decision contracts with known synthetic outcomes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rmf import decision

DAY_NS = 86_400_000_000_000
COST = 27.0


def _rows():
    days = np.repeat(np.arange(350), 2)
    long = np.arange(days.size) % 2 == 0
    returns = np.where(long, 80., -80.)
    forecast = decision.surface(np.where(long, .85, .10), np.where(long, .10, .85), returns, COST)
    issue = days * DAY_NS
    return forecast, returns, long, days, issue, issue + DAY_NS // 2


def _later(cal, issue):
    return np.full_like(issue, cal.available_from_ns + 1)


def test_informative_tails_enable_and_execute_both_sides():
    forecast, realised, long, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    doc = cal.as_document()
    assert doc["sides"] == "BOTH"
    assert doc["block_days"] == 7
    assert doc["bootstrap_draws"] == 2_000
    for side in ("long", "short"):
        report = doc["profitability"][side]
        assert report["status"] == "ENABLED"
        assert report["rows"] == 117
        assert report["mean_net_bps"] == 53.
        assert report["ci95_bps"] == [53., 53.]
    restored = decision.DecisionCalibration.from_document(json.loads(json.dumps(doc)))
    np.testing.assert_array_equal(decision.decide(restored.apply(forecast), asof=_later(restored, issue)), np.where(long, 1, -1))


@pytest.mark.parametrize("missing", [np.iinfo(np.int64).min, np.iinfo(np.int64).max])
def test_missing_evidence_cutoff_cannot_authorize_historical_decisions(missing):
    from dataclasses import replace

    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    assert cal.profitability["long"]["status"] == "ENABLED"
    with pytest.raises(decision.DecisionError) as err:
        replace(cal, available_from_ns=missing)
    assert err.value.code == "DECISION_CALIBRATION_INVALID"
    doc = cal.as_document()
    del doc["revision"]
    doc["available_from_ns"] = missing
    doc["revision"] = decision._canonical(doc)
    with pytest.raises(decision.DecisionError) as err:
        decision.decide({**cal.apply(forecast), "calibration": doc}, asof=issue)
    assert err.value.code == "DECISION_CALIBRATION_INVALID"


def test_unknown_exit_on_a_hold_row_cannot_poison_the_shared_evidence_cutoff():
    from types import SimpleNamespace

    from rmf.calibration import stack_label_available

    _, realised, long, _, issue, maturity = _rows()
    p_long, p_short = np.where(long, .85, .10), np.where(long, .10, .85)
    p_long[-1] = p_short[-1] = .2
    realised[-1] = 0.
    surface = decision.surface(p_long, p_short, realised, COST)
    cal = decision.DecisionCalibration.fit(surface, realised, issue, label_available=maturity, sides="BOTH")
    assert [cal.profitability[side]["status"] for side in ("long", "short")] == ["ENABLED", "ENABLED"]
    prepared = SimpleNamespace(streams={"last": SimpleNamespace(available=issue[-1:])})
    missing, = stack_label_available(prepared, ["last"], issue[-1:], [0], [1])
    assert missing == np.iinfo(np.int64).max

    maturity[-1] = missing - 1
    near = decision.DecisionCalibration.fit(surface, realised, issue, label_available=maturity, sides="BOTH")
    assert near.available_from_ns == missing - 1
    maturity[-1] = missing
    with pytest.raises(decision.DecisionError) as err:
        decision.DecisionCalibration.fit(surface, realised, issue, label_available=maturity, sides="BOTH")
    assert err.value.code == "DECISION_VALUE_INVALID"

    later = issue + cal.available_from_ns + DAY_NS
    later_maturity = later + DAY_NS // 2
    later_maturity[-1] = missing - 1
    receipt = cal.evaluate_profitability(surface, realised, later, label_available=later_maturity)
    assert receipt["available_from_ns"] == missing - 1
    later_maturity[-1] = missing
    with pytest.raises(decision.DecisionError) as err:
        cal.evaluate_profitability(surface, realised, later, label_available=later_maturity)
    assert err.value.code == "DECISION_VALUE_INVALID"


@pytest.mark.parametrize("kind", ["probability", "return"])
def test_standalone_calibrators_reject_unknown_exits_and_keep_the_neighboring_time(kind):
    _, realised, long, _, issue, maturity = _rows()
    hi = np.iinfo(np.int64).max
    maturity[-1] = hi - 1

    def fit():
        if kind == "probability":
            return decision.NetProbabilityCalibration.fit(
                "long", np.where(long, .85, .10), long, issue, cost_bps=COST, label_available=maturity,
            )
        return decision.ExpectedReturnCalibration.fit(
            realised, realised, issue, cost_bps=COST, label_available=maturity,
        )

    assert fit().rows == len(issue)
    maturity[-1] = hi
    with pytest.raises(decision.DecisionError) as err:
        fit()
    assert err.value.code == "DECISION_VALUE_INVALID"


def test_decision_at_maximum_int64_can_follow_the_last_usable_cutoff():
    from dataclasses import replace

    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    hi = np.iinfo(np.int64).max
    near = replace(cal, available_from_ns=hi - 1)
    restored = decision.DecisionCalibration.from_document(json.loads(json.dumps(near.as_document())))
    surface = restored.apply(decision.surface([.85, .85, .85], [.10, .10, .10], [80., 80., 80.], COST))
    times = [np.iinfo(np.int64).min + 1, hi - 1, hi]
    np.testing.assert_array_equal(decision.decide(surface, asof=times), [0, 0, 1])


def test_brier_selection_cannot_hide_the_negative_short_payoff():
    forecast, realised, long, days, issue, maturity = _rows()
    baseline = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    # These later returns reverse the economics without ever entering the mapping fit.
    losing_tail = ~long & (days >= 245)
    realised[losing_tail] = np.where(days[losing_tail] % 5 == 0, 800., -65.)
    gated = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    assert gated.short.revision == baseline.short.revision
    assert gated.long.revision == baseline.long.revision
    assert gated.expected.revision == baseline.expected.revision
    report = gated.as_document()["profitability"]["short"]
    assert report["status"] == "DISABLED"
    assert report["mean_net_bps"] < 0 and report["ci95_bps"][1] < 0
    assert report["reason"] == "NON_POSITIVE_LOWER_BOUND"
    np.testing.assert_array_equal(decision.decide(gated.apply(forecast), asof=_later(gated, issue)), long.astype(np.int8))


@pytest.mark.parametrize("field,value,code", [
    ("p_long", np.nan, "DECISION_VALUE_INVALID"),
    ("p_short", .99, "DECISION_VALUE_INVALID"),
    ("excess_bps", np.inf, "DECISION_VALUE_INVALID"),
    ("excess_bps", "bad", "DECISION_VALUE_INVALID"),
])
def test_malformed_rows_in_final_gate_are_refused_at_fit_and_apply(field, value, code):
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    if isinstance(value, str):
        forecast[field] = forecast[field].astype(object)
    forecast[field][-2] = value
    for call in (lambda: cal.apply(forecast),
                 lambda: decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)):
        with pytest.raises(decision.DecisionError) as err:
            call()
        assert err.value.code == code


def test_singleton_side_cannot_broadcast_across_an_entire_calibration_surface():
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    forecast["p_short"] = forecast["p_short"][:1]
    for call in (lambda: cal.apply(forecast),
                 lambda: decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)):
        with pytest.raises(decision.DecisionError) as err:
            call()
        assert err.value.code == "DECISION_SHAPE_INVALID"


@pytest.mark.parametrize("clock", ["asof", "label_available"])
def test_unusable_clocks_are_typed_and_cannot_enter_calibration(clock):
    forecast, realised, _, _, issue, maturity = _rows()
    missing = (issue if clock == "asof" else maturity).copy()
    missing[0] = np.datetime64("NaT", "ns").view(np.int64)
    for bad, code in ((missing, "DECISION_VALUE_INVALID"), ([[0], [1, 2]], "DECISION_SHAPE_INVALID")):
        args = {"asof": issue, "label_available": maturity, clock: bad}
        with pytest.raises(decision.DecisionError) as err:
            decision.DecisionCalibration.fit(forecast, realised, **args)
        assert err.value.code == code


@pytest.mark.parametrize("sides", ["LONG_ONLY", "BOTH"])
def test_serving_checks_eligible_rows_without_broadcasting_and_accepts_json_arrays(sides):
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity, sides=sides)
    surf = cal.apply({k: v[:2] if isinstance(v, np.ndarray) else v for k, v in forecast.items()})
    times = _later(cal, issue[:2])
    expected = [1, -1] if sides == "BOTH" else [1, 0]
    for field, val, code in [
        ("e_long_bps", np.asarray([[3.], [-3.]]), "DECISION_SHAPE_INVALID"),
        ("p_long", np.array([1.01, .1]), "DECISION_VALUE_INVALID"),
        ("e_long_bps", np.array([np.inf, 2.]), "DECISION_VALUE_INVALID"),
        ("cost_bps", "bad", "DECISION_COST_INVALID"),
    ]:
        with pytest.raises(decision.DecisionError) as err:
            decision.decide({**surf, field: val}, asof=times, sides=sides)
        assert err.value.code == code
    if sides == "BOTH":
        for field, val, code in [
            ("p_short", [.9, .9], "DECISION_VALUE_INVALID"),
            ("e_short_bps", surf["e_short_bps"][:1], "DECISION_SHAPE_INVALID"),
        ]:
            with pytest.raises(decision.DecisionError) as err:
                decision.decide({**surf, field: val}, asof=times, sides=sides)
            assert err.value.code == code
    serial = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in surf.items()}
    np.testing.assert_array_equal(decision.decide(serial, asof=times, sides=sides), expected)


def test_long_only_fits_and_records_long_only_and_never_sells():
    forecast, realised, long, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(
        forecast, realised, issue, label_available=maturity, sides="LONG_ONLY",
    )
    doc = cal.as_document()
    assert doc["sides"] == "LONG_ONLY" and "short" not in doc
    assert set(doc["profitability"]) == {"long"}
    restored = decision.DecisionCalibration.from_document(doc)
    np.testing.assert_array_equal(
        decision.decide(restored.apply(forecast), sides="LONG_ONLY", asof=_later(restored, issue)),
        long.astype(np.int8),
    )
    assert not decision.decide(restored.apply(forecast), asof=_later(restored, issue)).any()
    both = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    assert not decision.decide(both.apply(forecast), sides="LONG_ONLY", asof=_later(both, issue)).any()


def test_policy_without_maturity_rows_or_matching_threshold_cannot_trade():
    forecast, realised, _, _, issue, maturity = _rows()
    for extra, reason in (
        ({}, "MATURITY_UNAVAILABLE"),
        ({"label_available": maturity, "min_trade_rows": 118}, "INSUFFICIENT_ROWS"),
        ({"label_available": issue + 8 * DAY_NS}, "LABEL_SPAN_EXCEEDS_BLOCK"),
        ({"label_available": issue // 5 + DAY_NS // 2, "asof": issue // 5}, "INSUFFICIENT_ACTIVE_BLOCKS"),
    ):
        args = {"asof": issue, **extra}
        cal = decision.DecisionCalibration.fit(forecast, realised, **args)
        assert all(part["reason"] == reason for part in cal.profitability.values())
        assert not decision.decide(cal.apply(forecast)).any()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    surface = cal.apply(forecast)
    assert not decision.decide(surface).any()
    assert not decision.decide(surface, asof=issue).any()
    assert not decision.decide(surface, p_min=.55, asof=_later(cal, issue)).any()
    assert not decision.decide({**surface, "cost_bps": COST - 1}, asof=_later(cal, issue)).any()
    with pytest.raises(decision.DecisionError, match="DECISION_SIDES_INVALID"):
        decision.decide(surface, sides="SHORT_ONLY")


def test_a_rare_label_beyond_the_weekly_block_leaves_the_evidence_without_disabling_the_side():
    forecast, realised, _, _, issue, maturity = _rows()
    maturity = maturity.copy()
    maturity[-2:] = issue[-2:] + 8 * DAY_NS               # one long and one short trade mature after a week
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    for part in cal.profitability.values():
        assert part["status"] == "ENABLED" and part["reason"] is None


def test_legacy_document_cannot_trade_and_tampered_evidence_is_refused():
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity)
    doc = cal.as_document()
    legacy = decision.DecisionCalibration.from_document({key: doc[key] for key in ("long", "short", "expected")})
    assert not decision.decide(legacy.apply(forecast)).any()
    doc["profitability"]["long"]["ci95_bps"][0] = 1.
    with pytest.raises(decision.DecisionError, match="DECISION_CALIBRATION_HASH_MISMATCH"):
        decision.DecisionCalibration.from_document(doc)


def test_evaluate_profitability_checks_the_frozen_policy_on_a_later_period():
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(
        forecast, realised, issue, label_available=maturity, sides="LONG_ONLY",
    )
    later = issue + 360 * DAY_NS
    evaluation = cal.evaluate_profitability(forecast, -realised, later, label_available=later + DAY_NS // 2)
    assert evaluation["calibration_revision"] == cal.as_document()["revision"]
    report = evaluation["profitability"]["long"]
    assert report["status"] == "DISABLED" and report["ci95_bps"] == [-107., -107.]
    with pytest.raises(decision.DecisionError, match="evaluation must follow"):
        cal.evaluate_profitability(forecast, realised, issue, label_available=maturity)
    unguarded = decision.DecisionCalibration.fit(forecast, realised, issue)
    with pytest.raises(decision.DecisionError, match="evaluation must follow"):
        unguarded.evaluate_profitability(forecast, realised, later, label_available=later + DAY_NS // 2)


@pytest.mark.parametrize("min_trade_rows,active", [(100, True), (118, False)])
def test_live_and_evaluated_decision_surfaces_use_the_same_calibration_once(min_trade_rows, active):
    _, _, long, _, issue, maturity = _rows()
    realised = np.where(long, 60., -60.)
    raw = decision.surface(np.where(long, .85, .10), np.where(long, .10, .85), np.where(long, 100., -100.), COST)
    cal = decision.DecisionCalibration.fit(raw, realised, issue, label_available=maturity, min_trade_rows=min_trade_rows,
                                           expected_methods=decision.EXPECTED_METHODS)   # the legacy candidates
    assert cal.expected.method == "linear"
    serving = decision.DecisionCalibration.from_document(json.loads(json.dumps(cal.as_document())))
    served = serving.apply(raw)
    # The row ridge (decision.EXPECTED_RIDGE_ROWS) keeps nearly the full slope 0.6 on a few hundred rows
    # (the former fixed half shrink served +-30).
    magnitude = served["excess_bps"][long][0]
    assert 55. < magnitude < 60.
    np.testing.assert_allclose(served["excess_bps"], np.where(long, magnitude, -magnitude))
    serial = json.loads(json.dumps(
        {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in served.items()},
        allow_nan=False,
    ))
    later = issue + 360 * DAY_NS
    expected_actions = np.where(long, 1, -1) if active else np.zeros_like(issue)
    np.testing.assert_array_equal(decision.decide(served, asof=later), expected_actions)
    nets = ("e_long_bps", "e_short_bps")
    without_nets = {key: value for key, value in serial.items() if key not in nets}
    native_json = {**raw, "calibrated": False, "calibration": None}
    for again in (cal.apply(serial), cal.apply(without_nets), cal.apply(native_json)):
        assert again["calibration"] == served["calibration"]
        for key in ("p_long", "p_short", "excess_bps", *nets):
            np.testing.assert_array_equal(again[key], served[key])
    receipt = cal.evaluate_profitability(raw, realised, later, label_available=later + DAY_NS // 2)
    assert receipt == cal.evaluate_profitability(serial, realised, later, label_available=later + DAY_NS // 2)
    for side in ("long", "short"):
        report = receipt["profitability"][side]
        assert report["status"] == ("ENABLED" if active else "DISABLED")
        assert report["rows"] == (350 if active else 0)
        assert report["mean_net_bps"] == (33. if active else None)


def test_calibrated_surface_must_match_the_frozen_revision_and_its_values():
    from dataclasses import replace

    raw, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(raw, realised, issue, label_available=maturity)
    served = cal.apply(raw)
    other = replace(cal, p_min=.55)
    tampered = {**served["calibration"], "p_min": .55}
    cases = (
        ({**served, "cost_bps": COST - 1.}, "DECISION_COST_MISMATCH"),
        (other.apply(raw), "DECISION_CALIBRATION_INVALID"),
        ({**served, "calibration": tampered}, "DECISION_CALIBRATION_HASH_MISMATCH"),
        ({**served, "calibration": None}, "DECISION_CALIBRATION_INVALID"),
        ({**served, "calibrated": False}, "DECISION_CALIBRATION_INVALID"),
        ({key: value for key, value in served.items() if key != "calibrated"}, "DECISION_CALIBRATION_INVALID"),
        ({**raw, "calibrated": True}, "DECISION_CALIBRATION_INVALID"),
        ({**served, "p_long": np.full(issue.size, np.nan)}, "DECISION_VALUE_INVALID"),
        ({**served, "p_long": np.full(issue.size, .5), "p_short": np.full(issue.size, .500001)},
         "DECISION_VALUE_INVALID"),
        ({**served, "excess_bps": -served["excess_bps"]}, "DECISION_VALUE_INVALID"),
        ({**served, "e_short_bps": served["e_short_bps"][:1]}, "DECISION_SHAPE_INVALID"),
    )
    later = issue + 360 * DAY_NS
    for bad, code in cases:
        with pytest.raises(decision.DecisionError) as err:
            cal.evaluate_profitability(bad, realised, later, label_available=later + DAY_NS // 2)
        assert err.value.code == code


def test_legacy_v191_document_verifies_each_original_nested_body():
    # Captured from 8ac8127 on 30 synthetic weekly rows using its own fit and writer.
    path = Path(__file__).with_name("fixtures") / "decision_calibration_1_9_1.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    cal = decision.DecisionCalibration.from_document(doc)
    assert {k: cal.as_document()[k] for k in doc} == doc
    surface = cal.apply(decision.surface([.85], [.1], [80.], 1.))
    np.testing.assert_array_equal(decision.decide(surface, asof=[10 * decision.WEEK_NS]), [0])
    restored_surface = cal.apply({**surface, "calibration": doc})
    for key in ("p_long", "p_short", "excess_bps", "e_long_bps", "e_short_bps"):
        np.testing.assert_array_equal(restored_surface[key], surface[key])
    assert restored_surface["calibration"] == surface["calibration"]
    np.testing.assert_array_equal(decision.decide(restored_surface, asof=[10 * decision.WEEK_NS]), [0])
    doc["expected"]["cost_bps"] = True  # Equal to 1.0 in Python, distinct in canonical JSON.
    with pytest.raises(decision.DecisionError, match="DECISION_CALIBRATION_HASH_MISMATCH"):
        decision.DecisionCalibration.from_document(doc)


def test_standalone_probability_checks_revision_before_coercing_rows():
    path = Path(__file__).with_name("fixtures") / "decision_calibration_1_9_1.json"
    doc = json.loads(path.read_text(encoding="utf-8"))["long"]
    assert decision.NetProbabilityCalibration.from_document(doc).as_document() == doc
    doc["rows"] = str(doc["rows"])
    with pytest.raises(decision.DecisionError, match="DECISION_CALIBRATION_HASH_MISMATCH"):
        decision.NetProbabilityCalibration.from_document(doc)


def _weekly_receipt_inputs():
    weeks = np.arange(30, dtype=np.int64)
    issue = weeks * decision.WEEK_NS
    surf = decision.surface(np.full(weeks.size, .85), np.full(weeks.size, .1), np.full(weeks.size, 80.), 1.)
    opts = dict(sides="LONG_ONLY", min_rows=5, min_trade_rows=10, label_available=issue + 1)
    return weeks, issue, surf, opts


@pytest.mark.parametrize("bad", [
    None, [], "100", np.nan, -np.inf, .99, 0, -1, True, np.bool_(True),
    np.timedelta64(2, "D"), np.timedelta64(2, "ns"), np.timedelta64("NaT", "ns"),
])
def test_all_decision_fitters_require_a_positive_integer_support_floor(bad):
    _, issue, surf, opts = _weekly_receipt_inputs()
    y = np.full(issue.size, 80.)
    standalone = {"cost_bps": 1., "label_available": opts["label_available"], "min_rows": bad}
    for fit in (
        lambda: decision.DecisionCalibration.fit(surf, y, issue, **{**opts, "min_rows": bad}),
        lambda: decision.NetProbabilityCalibration.fit("long", surf["p_long"], np.ones(issue.size), issue, **standalone),
        lambda: decision.ExpectedReturnCalibration.fit(surf["excess_bps"], y, issue, **standalone),
    ):
        with pytest.raises(decision.DecisionError, match="min_rows must be a positive integer") as err:
            fit()
        assert err.value.code == "DECISION_CALIBRATION_INVALID"


def test_explicit_low_support_floor_can_authorize_but_default_evidence_cannot():
    _, issue, surf, opts = _weekly_receipt_inputs()
    y = np.full(issue.size, 80.)
    unset = {key: value for key, value in opts.items() if key != "min_rows"}
    default = decision.DecisionCalibration.fit(surf, y, issue, **unset)
    assert default.profitability["long"]["reason"] == "CALIBRATION_MAPPING_UNVERIFIED"
    for threshold, expected in ((100, 0), (np.int64(1), 1)):
        fit = decision.DecisionCalibration.fit(surf, y, issue, **unset, min_rows=threshold)
        restored = decision.DecisionCalibration.from_document(json.loads(json.dumps(fit.as_document(), allow_nan=False)))
        assert restored.profitability["long"]["status"] == ("ENABLED" if expected else "DISABLED")
        np.testing.assert_array_equal(
            decision.decide(restored.apply(surf), asof=_later(restored, issue), sides="LONG_ONLY"),
            np.full(issue.size, expected),
        )


@pytest.mark.parametrize("marker", [[False], np.array([False, False]), 1, "", "false", np.nan])
def test_live_decide_rejects_non_boolean_calibration_markers_before_authorizing(marker):
    _, issue, surf, opts = _weekly_receipt_inputs()
    fit = decision.DecisionCalibration.fit(surf, np.full(issue.size, 80.), issue, **opts)
    served = fit.apply(surf)
    times = _later(fit, issue)
    assert decision.decide(served, asof=times, sides="LONG_ONLY").all()
    assert not decision.decide(surf, asof=times, sides="LONG_ONLY").any()
    assert not decision.decide({**served, "calibrated": False}, asof=times, sides="LONG_ONLY").any()
    for use in (fit.apply, lambda surface: decision.decide(surface, asof=times, sides="LONG_ONLY")):
        with pytest.raises(decision.DecisionError, match="marker must be boolean") as err:
            use({**served, "calibrated": marker})
        assert err.value.code == "DECISION_CALIBRATION_INVALID"


def test_live_decide_distinguishes_missing_from_malformed_calibration_documents():
    for absent in ({}, {"calibration": None}):
        result = decision.decide({"p_long": [.85], "calibrated": True, **absent}, asof=[0])
        np.testing.assert_array_equal(result, [0])
    for malformed in ({}, [], np.array([False, False])):
        with pytest.raises(decision.DecisionError) as err:
            decision.decide({"p_long": [.85], "calibrated": np.bool_(True), "calibration": malformed}, asof=[0])
        assert err.value.code == "DECISION_CALIBRATION_INVALID"


def test_serving_checks_revision_before_normalizing_clock_policy_metadata():
    _, issue, surf, opts = _weekly_receipt_inputs()
    cal = decision.DecisionCalibration.fit(surf, np.full(issue.size, 80.), issue, **opts)
    served = cal.apply(surf)
    assert decision.decide(served, sides="LONG_ONLY", asof=_later(cal, issue)).all()
    served["calibration"]["block_days"] = 7.0
    with pytest.raises(decision.DecisionError, match="DECISION_CALIBRATION_HASH_MISMATCH"):
        decision.decide(served, sides="LONG_ONLY", asof=_later(cal, issue))


def test_finite_large_net_profitability_survives_fit_evaluation_and_json():
    weeks, issue, surf, opts = _weekly_receipt_inputs()
    gain = np.finfo(np.float64).max
    y = np.where(weeks >= 20, gain, 80.)
    with np.errstate(over="raise", invalid="raise"):
        cal = decision.DecisionCalibration.fit(surf, y, issue, **opts)
        later = issue + 31 * decision.WEEK_NS
        receipt = cal.evaluate_profitability(surf, np.full(weeks.size, gain), later, label_available=later + 1)
    for report in (cal.profitability["long"], receipt["profitability"]["long"]):
        assert report["status"] == "ENABLED"
        assert report["mean_net_bps"] == gain
        assert list(report["ci95_bps"]) == [gain, gain]
    json.dumps(receipt, allow_nan=False)
    doc = json.loads(json.dumps(cal.as_document(), allow_nan=False))
    loaded = decision.DecisionCalibration.from_document(doc)
    cutoff = loaded.available_from_ns
    assert cutoff == issue[-1] + 1
    subset = {k: v[:3] if isinstance(v, np.ndarray) else v for k, v in surf.items()}
    result = decision.decide(loaded.apply(subset), sides="LONG_ONLY", asof=[cutoff - 1, cutoff, cutoff + 1])
    np.testing.assert_array_equal(result, [0, 0, 1])


def test_bootstrap_scales_a_repeated_large_block_even_if_the_observed_total_fits():
    _, issue, surf, opts = _weekly_receipt_inputs()
    cal = decision.DecisionCalibration.fit(surf, np.full(issue.size, 80.), issue, **opts)
    later = np.repeat(issue[:10] + 31 * decision.WEEK_NS, [12, *([1] * 9)])
    gains = np.where(later == later[0], 8e306, 80.)
    with np.errstate(over="raise", invalid="raise"):
        assert np.isfinite(gains.sum())
        receipt = cal.evaluate_profitability(
            decision.surface(np.full(later.size, .85), np.full(later.size, .1), np.full(later.size, 80.), 1.),
            gains, later, label_available=later + 1,
        )
    report = receipt["profitability"]["long"]
    assert report["status"] == "ENABLED"
    assert report["ci95_bps"][0] <= report["mean_net_bps"] <= report["ci95_bps"][1]
    json.dumps(receipt, allow_nan=False)


def test_ordinary_profitability_matches_the_previous_receipt_bits():
    weeks, issue, surf, opts = _weekly_receipt_inputs()
    y = np.where(weeks >= 20, 80. + weeks**2 / 7., 80.)
    cal = decision.DecisionCalibration.fit(surf, y, issue, **opts)
    later = issue + 31 * decision.WEEK_NS
    receipt = cal.evaluate_profitability(surf, 80. + weeks**2 / 7., later, label_available=later + 1)
    expected = (
        ("0x1.4bdb6db6db6dap+7", "0x1.333a83a83a83bp+7", "0x1.653ae147ae147p+7"),
        ("0x1.def3cf3cf3cf4p+6", "0x1.a9cc30c30c30cp+6", "0x1.09a28f5c28f5bp+7"),
    )
    for report, old in zip((cal.profitability["long"], receipt["profitability"]["long"]), expected, strict=True):
        actual = (report["mean_net_bps"], *report["ci95_bps"])
        assert tuple(x.hex() for x in actual) == old
    json.dumps(receipt, allow_nan=False)
