"""The frozen public surface (``PUBLIC_API.md``; ``rmf.public_api``; committed snapshot ``rmf/_data/public_api.json``) and
the deprecation helper (``rmf.deprecation``).

The snapshot test fails when a public name, a signature (parameter names, kinds, defaults), a constant, a schema name or
a refusal / reason code changes and the committed snapshot was not regenerated with it
(``python rmf/scripts/public_api.py --write``, after checking the change against the release rule of ``PUBLIC_API.md``).
"""
from __future__ import annotations

import sys
import types
import warnings

import pytest

from rmf import deprecation as DEP
from rmf import public_api as PA

# schema names are frozen: a new version is a new name, an existing name never changes meaning
FROZEN_SCHEMAS = {
    "input": "latvora-bars/v1", "output_quantiles": "latvora-return-quantiles-bps/v1", "forecast": "latvora-forecast/v1",
    "payload": "LATVORA-V2ADAPTER/2", "payload_format_1": "LATVORA-V2ADAPTER/1", "evidence": "latvora-evidence/v1",
    "target_semantics": "TERMINAL_LOG_RETURN", "bars_contract": "latvora-bars/v1", "facade_report": "latvora1-facade/v1",
    "profile": "latvora1-profile/v1", "hpo_space": "latvora1-hpo-space/v1",
    "fine_tune_space": "latvora1-fine-tune-space/v1", "quantile_calibration": "quantile-calibration/v1",
    "quantile_calibration_method": "PER_LEVEL_RESIDUAL_QUANTILE_OFFSET.v1", "recalibration_method": "QUANTILE_OFFSET_SHIFT",
    "feedback": "rmf-feedback/v1", "progress": "latvora-progress/v1", "public_api": "latvora-public-api/v1",
    "artifact_schema_external": "v2",
    "decision_calibration": "latvora-decision-calibration/v1",
}


@pytest.mark.parametrize("cost", [None, "bad", 10**400])
def test_decision_surface_reports_invalid_cost_with_a_public_code(cost):
    from rmf import decision

    with pytest.raises(decision.DecisionError) as exc:
        decision.surface([.4], [.4], [0.], cost)
    assert exc.value.code == "DECISION_COST_INVALID"


def test_pooled_surface_refuses_unrepresentable_centered_mean_with_public_code():
    import numpy as np
    from rmf import decision
    from rmf._mapped_moments import UnresolvedMoment
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    # E[exp(R)] is exp(-200), but E[exp(R-E[R])] is exp(800).
    pool = PITPool([CalibratedMixture([[1.]], [[-1000.]], [[40.]])])
    with np.errstate(all="raise"), pytest.raises(decision.DecisionError) as exc:
        decision.surface_from_pool(pool, 27.)
    assert exc.value.code == "DECISION_VALUE_INVALID"
    assert isinstance(exc.value.__cause__, UnresolvedMoment)
    assert exc.value.__cause__.reason == "ARITHMETIC_MEAN_NOT_REPRESENTED"


def test_empty_calibration_fold_and_bad_prediction_have_distinct_error_codes():
    from rmf import api, calibration

    for span, blocks in (([1, 1], 3), ([1, 3], 0)):
        with pytest.raises(calibration.CalibrationError) as err:
            calibration.forward_block_edges(span, blocks)
        assert err.value.code == "LATVORA_CALIBRATION_EMPTY_FOLD"
    with pytest.raises(api.ApiError) as err:
        api.predict(None, None, [], [], asof=0, queries=[], device="cpu")
    assert err.value.code == "LATVORA_PREDICTION_INVALID"
    with pytest.raises(api.ApiError) as err:
        api.predict(None, None, ["a"], [], asof=0, queries=[{"h": 1}], device="cpu")
    assert err.value.code == "LATVORA_PREDICTION_INVALID"


@pytest.mark.parametrize("entry", ["single", "pool"])
@pytest.mark.parametrize("field", ["asof", "issued_at"])
def test_invalid_iso_prediction_request_has_a_code_and_preserves_config_error(entry, field):
    from rmf import api
    from rmf.config import ConfigError

    times = {"asof": 0, field: "not-a-time"}
    with pytest.raises(api.ApiError) as err:
        if entry == "single":
            api.predict(None, None, ["a"], None, queries=[api.Query(0, 1)], device="cpu", **times)
        else:
            api.predict_pool([(None, None)], ["a"], horizon_seconds=[1], device="cpu", **times)
    assert isinstance(err.value, ConfigError)
    assert err.value.code == "LATVORA_PREDICTION_INVALID"


def test_empty_and_nonfinite_scale_calibration_are_distinguishable():
    import numpy as np
    from rmf import calibration as cal

    for scales, code in ((np.full((2, 1), np.nan), "LATVORA_CALIBRATION_NONFINITE"),
                         (np.empty((0, 1)), "LATVORA_CALIBRATION_EMPTY_FOLD")):
        with pytest.raises(cal.CalibrationError) as err:
            cal._fit_scale(np.ones_like(scales), np.zeros_like(scales), scales, np.zeros(len(scales)), .5, 2.)
        assert err.value.code == code


def test_unrepresentable_expected_calibration_score_has_a_public_error_code():
    import numpy as np
    from rmf import decision

    y=np.tile([-1e250,1e250],100)
    with pytest.raises(decision.DecisionError) as err:
        decision.ExpectedReturnCalibration.fit(-y, y, np.arange(len(y)), cost_bps=27)
    assert err.value.code == "DECISION_CALIBRATION_NONFINITE"


def test_standalone_calibration_never_emits_an_invalid_probability_or_nonfinite_payoff():
    import numpy as np
    from rmf import decision

    with pytest.raises(decision.DecisionError) as err:
        decision.NetProbabilityCalibration("long", 27., "climatology", {"rate": 1.7}, 4, {})
    assert err.value.code == "DECISION_CALIBRATION_INVALID"
    good = decision.NetProbabilityCalibration("long", 27., "climatology", {"rate": .5}, 4, {})
    for value in (np.nan, -1., 2., "bad"):
        with pytest.raises(decision.DecisionError) as err:
            good.apply([value])
        assert err.value.code == "DECISION_VALUE_INVALID"
    reg = decision.ExpectedReturnCalibration(27., "linear", {"a": 0., "b": 2.}, 4, {})
    with pytest.raises(decision.DecisionError) as err:
        reg.apply([1e308])
    assert err.value.code == "DECISION_CALIBRATION_NONFINITE"


def test_reapplying_a_return_calibration_preserves_the_served_excess_over_baseline():
    from rmf import decision

    long = decision.NetProbabilityCalibration("long", 27., "identity", {}, 40, {})
    expected = decision.ExpectedReturnCalibration(27., "linear", {"a": 1., "b": .5}, 40, {})
    cal = decision.DecisionCalibration(long, None, expected, sides="LONG_ONLY")
    native = decision.surface([.7], [.2], [140.], 27., baseline_mean_bps=[40.])
    served = cal.apply(native)
    assert served["excess_bps"].tolist() == [51.]
    assert cal.apply(served)["e_long_bps"].tolist() == [24.]


def test_fitted_calibration_coefficients_and_diagnostics_are_immutable():
    import copy
    from rmf import decision

    for cal, scores in (
        (decision.NetProbabilityCalibration("long", 27., "climatology", {"rate": .5}, 4, {}), "held_out_brier"),
        (decision.ExpectedReturnCalibration(27., "climatology", {"mean": 50.}, 4, {}), "held_out_mse"),
    ):
        doc = cal.as_document()
        assert copy.deepcopy(cal).as_document() == doc
        with pytest.raises(TypeError):
            cal.params[next(iter(cal.params))] = 1.7
        with pytest.raises(TypeError):
            getattr(cal, scores)["identity"] = -5.
        doc["params"].clear()
        assert cal.as_document()["revision"] == cal.revision and cal.as_document()["params"]


@pytest.mark.parametrize("mean,baseline", [(["invalid"], None), ([10**400], None), ([1e308], [-1e308])])
def test_invalid_decision_surface_values_have_a_code(mean, baseline):
    from rmf import decision

    with pytest.raises(decision.DecisionError) as err:
        decision.surface([.4], [.4], mean, 27., baseline)
    assert err.value.code == "DECISION_VALUE_INVALID"


@pytest.mark.parametrize("doc", [None, [], {"schema_version": "latvora-net-probability-calibration/v1"}])
def test_probability_calibration_document_refuses_malformed_inputs_with_code(doc):
    from rmf import decision

    with pytest.raises(decision.DecisionError) as err:
        decision.NetProbabilityCalibration.from_document(doc)
    assert err.value.code == "DECISION_CALIBRATION_INVALID"


@pytest.mark.parametrize("bad", [None, "bad", 10**400])
def test_calibration_holdout_conversion_has_a_code(bad):
    from rmf import decision

    with pytest.raises(decision.DecisionError) as err:
        decision.NetProbabilityCalibration.fit("long", [.5], [1], [0], cost_bps=27, holdout=bad)
    assert err.value.code == "DECISION_HOLDOUT_INVALID"


def test_decision_json_options_and_served_marker_have_typed_failures():
    import json
    import numpy as np
    from rmf import decision

    n = 30
    issue = np.arange(n, dtype=np.int64) * 7 * 86_400_000_000_000
    y = np.full(n, 80.)
    raw = decision.surface(np.full(n, .85), np.full(n, .1), y, 1.)
    opts = json.loads('{"sides": "LONG_ONLY", "min_trade_rows": 10, "min_rows": null}')
    with pytest.raises(decision.DecisionError, match="min_rows") as err:
        decision.DecisionCalibration.fit(raw, y, issue, label_available=issue + 1, **opts)
    assert err.value.code == "DECISION_CALIBRATION_INVALID"
    opts["min_rows"] = 1
    fit = decision.DecisionCalibration.fit(raw, y, issue, label_available=issue + 1, **opts)
    served = json.loads(json.dumps({
        key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in fit.apply(raw).items()
    }, allow_nan=False))
    serving = {"asof": issue + fit.available_from_ns + 1, "sides": "LONG_ONLY"}
    assert decision.decide(served, **serving).all()
    served.update(json.loads('{"calibrated": [false]}'))
    with pytest.raises(decision.DecisionError, match="marker") as err:
        decision.decide(served, **serving)
    assert err.value.code == "DECISION_CALIBRATION_INVALID"


def test_the_committed_snapshot_is_the_code():
    committed, current = PA.load_committed(), PA.snapshot()
    d = PA.diff(committed, current)
    assert not d, ("the public surface changed without the snapshot: check the change against PUBLIC_API.md "
                   "'Compatibility', then run `python rmf/scripts/public_api.py --write`\n" + "\n".join(d[:40]))




def test_restored_platt_document_preserves_representable_tail_probabilities():
    from decimal import Decimal, localcontext
    from rmf.decision import NetProbabilityCalibration

    with localcontext() as ctx:
        ctx.prec = 80
        for logit in (-745., -100., -40., -37., 37.):
            fitted = NetProbabilityCalibration("long", 27., "platt", {"a": logit, "b": 1.}, 100, {})
            restored = NetProbabilityCalibration.from_document(fitted.as_document())
            expected = float(1 / (1 + (-Decimal(logit)).exp()))
            assert restored.apply([.5])[0] == pytest.approx(expected, rel=1e-15, abs=0.)
            if logit == 37.:
                assert restored.apply([.5])[0] < 1.




@pytest.fixture
def scratch_module():
    mod = types.ModuleType("rmf_test_deprecation_scratch")
    sys.modules[mod.__name__] = mod
    before = dict(DEP.REGISTRY)
    yield mod
    sys.modules.pop(mod.__name__, None)
    DEP.REGISTRY.clear()
    DEP.REGISTRY.update(before)


def test_a_deprecated_function_warns_keeps_its_signature_and_enters_the_snapshot(scratch_module):
    import inspect

    def old(a, b=2, *, c="x"):
        """Old name."""
        return a + b

    old.__module__ = scratch_module.__name__
    old.__qualname__ = "old"
    new = DEP.deprecated(since="1.1.0", remove_in="2.0.0", replacement="rmf.latvora.predict")(old)
    with pytest.warns(DeprecationWarning, match=r"deprecated since 1\.1\.0 and will be removed in 2\.0\.0; use rmf\.latvora\.predict"):
        assert new(1) == 3
    assert str(inspect.signature(new)) == "(a, b=2, *, c='x')" and new.__doc__ == "Old name."
    rec = DEP.REGISTRY["rmf_test_deprecation_scratch.old"]
    assert rec.kind == "function" and new.__deprecated__ is rec
    assert {"name": "rmf_test_deprecation_scratch.old", "kind": "function", "since": "1.1.0", "remove_in": "2.0.0",
            "replacement": "rmf.latvora.predict", "reason": ""} in PA.snapshot()["deprecations"]

    class Old:
        def __init__(self, x):
            self.x = x

    Old.__module__ = scratch_module.__name__
    DEP.deprecated(since="1.2.0", remove_in="2.0.0")(Old)
    with pytest.warns(DeprecationWarning, match="no replacement"):
        assert Old(5).x == 5


def test_a_deprecated_constant_warns_on_access_and_import(scratch_module):
    scratch_module.OLD = 41
    DEP.deprecate_name(scratch_module, "OLD", since="1.0.0", remove_in="2.0.0", replacement="NEW")
    assert "OLD" not in scratch_module.__dict__
    with pytest.warns(DeprecationWarning):
        assert scratch_module.OLD == 41
    with pytest.warns(DeprecationWarning):
        from rmf_test_deprecation_scratch import OLD  # noqa: F401
    with pytest.raises(AttributeError):
        scratch_module.MISSING  # noqa: B018
    with pytest.raises(AttributeError):
        DEP.deprecate_name(scratch_module, "NOPE", since="1.0.0", remove_in="2.0.0")


@pytest.mark.parametrize("kind", ["probability", "expected"])
def test_standalone_calibration_scores_use_only_labels_mature_at_the_check(kind):
    import numpy as np
    from rmf import decision

    issue = np.repeat(np.arange(8), 2)
    available = issue.copy()
    available[issue == 2] = 4
    available[issue == 3] = 5
    y = (issue >= 2).astype(float)
    if kind == "probability":
        def fit(**kw):
            return decision.NetProbabilityCalibration.fit(
                "long", np.full(len(y), .5), y, issue, cost_bps=27., min_rows=1, holdout=.5, **kw
            ).held_out_brier
    else:
        def fit(**kw):
            return decision.ExpectedReturnCalibration.fit(
                np.zeros(len(y)), y, issue, cost_bps=27., min_rows=1, holdout=.5, **kw
            ).held_out_mse
    assert fit()["climatology"] == .25
    assert fit(label_available=issue) == fit()
    assert fit(label_available=available)["climatology"] == 1.
    with pytest.raises(decision.DecisionError) as err:
        fit(label_available=issue-1)
    assert err.value.code == "DECISION_VALUE_INVALID"
    # A missing exit in the first fit cohort must also be refused before refitting.
    available[0] = np.iinfo(np.int64).max
    with pytest.raises(decision.DecisionError) as err:
        fit(label_available=available)
    assert err.value.code == "DECISION_VALUE_INVALID"


def test_the_release_rule_is_enforced_when_the_marker_is_applied(scratch_module):
    def f():
        return 1

    f.__module__ = scratch_module.__name__
    for since, remove in (("1.1.0", "1.2.0"), ("1.1.0", "1.1.5"), ("1.1.0", "2.1.0"), ("1.1", "2.0.0"), ("2.0.0", "2.0.0")):
        with pytest.raises(DEP.DeprecationRuleError):
            DEP.deprecated(since=since, remove_in=remove)(f)
    DEP.deprecated(since="1.1.0", remove_in="2.0.0")(f)
    with pytest.raises(DEP.DeprecationRuleError):                    # the same name with other terms
        DEP.deprecated(since="1.1.0", remove_in="3.0.0")(f)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert DEP.registry_snapshot() == sorted(DEP.registry_snapshot(), key=lambda r: r["name"])
