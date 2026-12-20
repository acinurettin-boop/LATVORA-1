"""Range scope of the prediction API (contract F10; ``forecast.scope_mode``).

``"grid"`` (default, and the only mode of a v1 artifact) serves exactly the evaluation grid.  ``"range"`` (schema-v2 artifact)
also serves every integer (d, h) of the trained range ``scope.dh_range``; an off-grid cell is OK with
``UNVALIDATED_COMBINATION``, a cell outside the range is ``UNSUPPORTED_SCOPE`` as before.  Synthetic data; CPU; tiny nets."""
from __future__ import annotations

import pytest

from rmf import api, trainer
from rmf import artifact as art
from rmf.api import ApiError, Query, predict
from rmf.calibration import sigma_multiplier
from rmf.evaluate import EvaluationError, load_member, write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from test_trainer import PANEL, WEIGHTS, make_cfg

ASOF = "2015-11-20T00:00:00+00:00"
GRID = [(1, 1), (1, 3), (0, 1)]                 # data.eval_dh of test_trainer.make_cfg; delays [0, 1], horizons 1..5
OFF_GRID = [(0, 2), (0, 3), (0, 5), (1, 2), (1, 4), (1, 5)]
OUTSIDE = [(0, 6), (1, 21), (2, 1), (2, 3)]     # beyond h_max, or a delay that was not trained


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    bars, inst = make_synthetic_bars("leadlag", 4, 360, 86400.0, 1)
    store = Store.build(bars, MetaTable.from_dict(inst), name="rng")
    root = tmp_path_factory.mktemp("range")
    runs = {"v1": {}, "v2grid": {"artifact__schema": "v2"},
            "v2range": {"artifact__schema": "v2", "forecast__scope_mode": "range"}}
    for name, extra in runs.items():
        trainer.train(make_cfg("<memory>", epochs=1, **extra), root / name, device="cpu", weights=WEIGHTS, store=store)
    return store, inst["truth"]["sids"], {n: root / n / "model.rmf" for n in runs}


def _run(world, name, cells, **kw):
    store, sids, arts = world
    return predict(arts[name], store, [sids[0]], None, asof=ASOF, queries=[Query(d, h) for d, h in cells], device="cpu", **kw)


def _mix(p):
    return p.status, p.forecast.weights, p.forecast.loc, p.forecast.scale, p.numbers, p.warnings


def test_the_artifacts_record_the_mode_and_the_trained_range(world):
    _, _, arts = world
    a1, ag, ar = (art.load_artifact(arts[n]) for n in ("v1", "v2grid", "v2range"))
    assert "dh_range" not in a1.scope and "scope_mode" not in a1.scope
    for a, mode in ((ag, "grid"), (ar, "range")):
        assert a.scope["dh_range"] == {"delays": [0, 1], "h_min": 1, "h_max": 5} and a.scope["scope_mode"] == mode
        assert [tuple(x) for x in a.scope["supported"][0]["dh"]] == GRID          # the evaluation grid is unchanged
    assert ag.model_id != ar.model_id                                             # the mode is part of the v2 id


def test_range_mode_serves_off_grid_cells_as_unvalidated_and_refuses_cells_outside_the_range(world):
    _, _, arts = world
    preds = _run(world, "v2range", GRID + OFF_GRID + OUTSIDE)
    rng = {"delays": [0, 1], "h_min": 1, "h_max": 5}
    for p, cell in zip(preds, GRID + OFF_GRID + OUTSIDE):
        assert (p.forecast.d, p.forecast.h) == cell
        if cell in OUTSIDE:
            assert p.status == "UNSUPPORTED_SCOPE" and p.reason == "dh" and p.numbers is None
            assert [e["dh_range"] for e in p.supported_ref] == [rng]              # the answer names the served range
            assert p.to_dict()["expected_return_bps"] is None
        else:
            assert p.status == "OK" and p.numbers is not None and "UNVALIDATED_COMBINATION" in p.warnings
            p.forecast.validate()
            assert p.forecast.horizon_nominal_seconds == 86400.0 * cell[1]
    # the standard deviation of the forecast grows with the horizon inside the range (a continuous query, not a lookup)
    by = {c: p.numbers["return_std_bps"] for p, c in zip(preds, GRID + OFF_GRID) if p.status == "OK"}
    assert by[(0, 1)] < by[(0, 2)] < by[(0, 3)] < by[(0, 5)] and by[(1, 1)] < by[(1, 2)] < by[(1, 3)] < by[(1, 4)] < by[(1, 5)]
    # an off-grid cell uses the calibration between its knots (sigma_scale: log-linear in h, nearest knot outside)
    cal = art.load_artifact(arts["v2range"]).calibration
    assert cal["method"] == "sigma_scale"
    lo, hi = sorted((sigma_multiplier(cal, 1, 1), sigma_multiplier(cal, 1, 3)))
    assert lo <= sigma_multiplier(cal, 1, 2) <= hi and sigma_multiplier(cal, 1, 5) == sigma_multiplier(cal, 1, 3)


def test_grid_mode_is_the_earlier_behaviour_bit_for_bit(world):
    _, _, arts = world
    cells = GRID + OFF_GRID[:2] + OUTSIDE[:2]
    v1 = _run(world, "v1", cells)
    vg = _run(world, "v2grid", cells)
    vr_as_grid = _run(world, "v2range", cells, scope_mode="grid")                 # the argument overrides the artifact
    sup = art.load_artifact(arts["v1"]).scope["supported"]
    for cell, a, b, c in zip(cells, v1, vg, vr_as_grid):
        if cell in GRID:
            assert a.status == "OK" and _mix(a) == _mix(b) == _mix(c)             # same numbers, same warnings
        else:
            assert a.status == b.status == c.status == "UNSUPPORTED_SCOPE" and a.reason == b.reason == c.reason == "dh"
            assert a.supported_ref == b.supported_ref == c.supported_ref == sup   # exactly the earlier reference
    # grid cells of the range artifact: the numbers of the grid artifact (the same weights), cell by cell
    vr = _run(world, "v2range", GRID)
    assert [_mix(p) for p in vr] == [_mix(p) for p in vg[:len(GRID)]]
    # a grid-trained v2 artifact serves the range on request; its grid cells do not change
    forced = _run(world, "v2grid", GRID + OFF_GRID[:1], scope_mode="range")
    assert [_mix(p) for p in forced[:len(GRID)]] == [_mix(p) for p in vg[:len(GRID)]]
    assert forced[-1].status == "OK" and "UNVALIDATED_COMBINATION" in forced[-1].warnings
    assert _mix(forced[-1]) == _mix(_run(world, "v2range", OFF_GRID[:1])[0])


def test_range_mode_needs_the_trained_range_and_a_calibration_defined_off_its_knots(world):
    store, sids, arts = world
    with pytest.raises(ApiError, match="dh_range"):                               # a v1 artifact has no trained range
        _run(world, "v1", [(0, 2)], scope_mode="range")
    with pytest.raises(ApiError, match="scope_mode"):
        _run(world, "v2range", [(0, 2)], scope_mode="everything")
    assert api.scope_mode_of([load_member(arts["v1"], "cpu")]) == ("grid", None)
    # exact-knot calibrations (stack_loglinear) cannot answer an off-grid cell: it stays outside the scope
    m = load_member(arts["v2range"], "cpu")
    m.art.calibration = {**m.art.calibration, "method": "stack_loglinear"}
    p = predict([m], store, [sids[0]], None, asof=ASOF, queries=[Query(0, 2)], device="cpu")[0]
    assert p.status == "UNSUPPORTED_SCOPE" and p.reason == "dh"
    # the record writer evaluates the grid only (records are protocol measurements)
    cfg = make_cfg("<memory>", epochs=1)
    with pytest.raises(EvaluationError, match="supported scope"):
        write_records([arts["v2range"]], None, None, start="2015-11-01T00:00:00+00:00", end="2015-11-20T00:00:00+00:00",
                      dh=[(0, 2)], out_parquet=arts["v2range"].parent / "off.parquet", system="B-rel",
                      variant="s11", seed=11, fold="T", panel=PANEL, device="cpu",
                      prepared=prepare(store, FeatureConfig.from_config(cfg)))
    assert not (arts["v2range"].parent / "off.parquet").exists()
