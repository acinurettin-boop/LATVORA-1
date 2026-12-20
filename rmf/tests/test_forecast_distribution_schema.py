"""Typed validation at the Gaussian and PIT distribution input boundaries."""

import json

import numpy as np
import pytest

from rmf.forecast import ForecastSchemaError, check_mixture
from rmf.forecast_distribution import PIT_POOL_TYPE, PITPool
from rmf.ledger import _same_pit_pool


def _wire():
    return {"type": PIT_POOL_TYPE, "members": [
        {"weight": 1., "weights": [1.], "loc": [0.], "scale": [1.]}
    ]}


def _assert_schema_error(error, code, field):
    assert error.value.code == f"FORECAST_DISTRIBUTION_{code}"
    assert isinstance(error.value, ValueError)
    assert field in str(error.value)


@pytest.mark.parametrize(("weights", "loc", "scale", "code", "field"), [
    (1., [0.], [1.], "SHAPE_INVALID", "weights"),
    ([[1.]], [0.], [1.], "SHAPE_INVALID", "weights"),
    ([1.], [[]], [1.], "SHAPE_INVALID", "loc"),
    ([.5, .5], [[0.], [0., 1.]], [1., 1.], "SHAPE_INVALID", "loc"),
    ([1.], [0., 1.], [1.], "SHAPE_INVALID", "equal length"),
    ([], [], [], "SHAPE_INVALID", "non-empty"),
    ([1.], [0.], None, "SHAPE_INVALID", "without distribution"),
    ([1.], [np.nan], [1.], "NONFINITE", "loc"),
    ([1.], [0.], [np.inf], "NONFINITE", "scale"),
    ([1.], [10**400], [1.], "UNREPRESENTABLE", "loc"),
    ([1.], np.array([0. + 2.j]), [1.], "VALUE_INVALID", "loc"),
    ([.5, .5], [np.complex128(2.j), "0"], [1., 1.], "VALUE_INVALID", "loc"),
    ([1.], [0.], [{}], "VALUE_INVALID", "scale"),
    ([1.], [0.], [0.], "VALUE_INVALID", "scales"),
    ([.5], [0.], [1.], "VALUE_INVALID", "weights sum"),
])
def test_check_mixture_reports_typed_errors(weights, loc, scale, code, field):
    with pytest.raises(ForecastSchemaError) as error:
        check_mixture(weights, loc, scale)
    _assert_schema_error(error, code, field)


@pytest.mark.parametrize(("value", "code", "field"), [
    ([], "SHAPE_INVALID", "distribution type"),
    ({"type": np.array([PIT_POOL_TYPE]), "members": _wire()["members"]}, "SHAPE_INVALID", "distribution type"),
    ({"type": np.array([PIT_POOL_TYPE, "other"]), "members": []}, "SHAPE_INVALID", "distribution type"),
    ({"type": "gmm_v1", "members": []}, "VALUE_INVALID", "distribution type"),
    ({"type": PIT_POOL_TYPE, "members": ()}, "SHAPE_INVALID", "member list"),
    ({"type": PIT_POOL_TYPE, "members": [None]}, "SHAPE_INVALID", "member 0"),
])
def test_pit_wire_rejects_invalid_container_and_tag_shapes(value, code, field):
    with pytest.raises(ForecastSchemaError) as error:
        PITPool.from_dict(value)
    _assert_schema_error(error, code, field)


@pytest.mark.parametrize(("changes", "code", "field"), [
    ({"weight": None}, "SHAPE_INVALID", "weight"),
    ({"weight": [1.]}, "SHAPE_INVALID", "weight"),
    ({"weight": np.array([1.])}, "SHAPE_INVALID", "weight"),
    ({"weight": 10**400}, "UNREPRESENTABLE", "weight"),
    ({"weight": np.complex128(1. + 1.j)}, "VALUE_INVALID", "weight"),
    ({"weight": np.inf}, "NONFINITE", "CDF pool weights must be positive and finite"),
    ({"weight": -1.}, "VALUE_INVALID", "CDF pool weights must be positive and finite"),
    ({"weight": .98}, "VALUE_INVALID", "PIT pool weights must sum to one"),
    ({"weights": [[1.]]}, "SHAPE_INVALID", "weights"),
    ({"loc": [10**400]}, "UNREPRESENTABLE", "loc"),
    ({"scale": ["not a number"]}, "VALUE_INVALID", "scale"),
    ({"pit_u": [0., 1.]}, "SHAPE_INVALID", "pit_g"),
    ({"pit_u": [0., 1.], "pit_g": [[0., 1.]]}, "SHAPE_INVALID", "pit_g"),
    ({"pit_u": [0., 10**400, 1.], "pit_g": [0., .5, 1.]}, "UNREPRESENTABLE", "pit_u"),
    ({"pit_u": [0., np.nan, 1.], "pit_g": [0., .4, 1.]}, "NONFINITE", "pit_u"),
    ({"pit_u": [0., .5, 1.], "pit_g": [0., 0., 1.]}, "VALUE_INVALID", "increase strictly"),
    ({"integration_sigmas": 10**400}, "UNREPRESENTABLE", "integration_sigmas"),
    ({"integration_sigmas": float("nan")}, "NONFINITE", "integration_sigmas"),
])
def test_pit_wire_reports_typed_member_errors(changes, code, field):
    wire = _wire()
    wire["members"][0].update(changes)
    with pytest.raises(ForecastSchemaError) as error:
        PITPool.from_dict(wire)
    _assert_schema_error(error, code, field)


def test_pit_wire_names_the_member_with_a_missing_field():
    wire = _wire()
    wire["members"][0]["weight"] = .5
    wire["members"].append({"weights": [1.], "loc": [0.], "scale": [1.]})
    with pytest.raises(ForecastSchemaError) as error:
        PITPool.from_dict(wire)
    _assert_schema_error(error, "SHAPE_INVALID", "member 1")
    assert "weight" in str(error.value)


def test_pit_wire_reports_integration_budget_separately():
    wire = _wire()
    wire["members"][0].update(pit_u=[0., .5, 1.], pit_g=[0., .4, 1.], integration_points=16)
    with pytest.raises(ForecastSchemaError) as error:
        PITPool.from_dict(wire, max_integration_cells=15)
    _assert_schema_error(error, "BUDGET_EXCEEDED", "max_integration_cells")
    assert PITPool.from_dict(wire, max_integration_cells=16).as_dict() == wire


def test_wire_accepts_legacy_numeric_coercion_and_preserves_canonical_json():
    wire = _wire()
    wire["members"][0].update(
        weight=str(np.nextafter(1., 0.)), weights=["1", "0"],
        loc=["0", "0.125"], scale=["1", "0.25"], pit_u=["0", ".5", "1"], pit_g=["0", ".4", "1"],
    )
    assert check_mixture(wire["members"][0]["weights"], (0., .125), np.array([1., .25])) is None
    decoded = PITPool.from_dict(json.loads(json.dumps(wire)))
    canonical = _wire()
    canonical["members"][0].update(
        weight=np.nextafter(1., 0.), weights=[1., 0.], loc=[0., .125],
        scale=[1., .25], pit_u=[0., .5, 1.], pit_g=[0., .4, 1.],
    )
    assert decoded.as_dict() == canonical
    canonical["members"][0]["weight"] = np.array(np.nextafter(1., 0.))
    assert PITPool.from_dict(canonical).as_dict() == decoded.as_dict()


def test_ledger_pool_comparison_preserves_weight_coercion_and_finite_validation():
    plain, legacy = _wire(), _wire()
    legacy["members"][0]["weight"] = "1.0"
    assert _same_pit_pool(json.dumps(plain), json.dumps(legacy))
    legacy["members"][0]["weight"] = "nan"
    assert not _same_pit_pool(json.dumps(plain), json.dumps(legacy))
    legacy["members"][0]["weight"] = 10**400
    assert not _same_pit_pool(json.dumps(plain), json.dumps(legacy))
