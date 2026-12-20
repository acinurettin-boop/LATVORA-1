"""``calibration.method="stack_loglinear"`` (rmf/calibration.py module docstring).  CPU, synthetic.

The identity start reproduces the uncalibrated mixture bit-exactly; on synthetic rows whose true scale is a known log-linear
function of log s_net and the inputs the fit recovers it; only allowed rows enter (rows outside the window, and in the forward
check rows whose label is not yet available at the block end, change nothing); the record survives the artifact round trip
and ``api.predict`` applies it (checked against an independent computation from the uncalibrated forecast and the
the volatility standardiser of the prepared data); ``evaluate.write_records`` uses the same calibrated law;
the default flow is unchanged (hash, artifact configs, rows, primary calibration).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from rmf import api, trainer
from rmf import calibration as cal
from rmf import config as C
from rmf import dist as D
from rmf.api import Query, predict
from rmf.artifact import load_artifact
from rmf.evaluate import load_member, write_records
from rmf.features import FeatureConfig, prepare
from test_latvora_v2 import DAY, DAY_NS, PANEL, SPLIT, WEIGHTS, _train_cfg, v2_store  # noqa: F401  (fixture)

ASOF = "2015-11-20T00:00:00+00:00"
SHAPE_W = np.array([0.5, 0.3, 0.2])
SHAPE_MU = np.array([0.05, -0.1, 0.1])
SHAPE_SG = np.array([0.7, 1.0, 1.8])
F = len(cal.STACK_FEATURES)


def _shape_rows(n: int, rng, lsn_sd: float = 0.4):
    """Rows of a fixed 3-component shape scaled by a varying s_net (protocol z units)."""
    s_net = np.exp(rng.normal(0.0, lsn_sd, n))
    base_sd = math.sqrt(float((SHAPE_W * ((SHAPE_MU - SHAPE_W @ SHAPE_MU) ** 2 + SHAPE_SG ** 2)).sum()))
    k = s_net / base_sd
    w = np.tile(SHAPE_W, (n, 1))
    return w, SHAPE_MU[None, :] * k[:, None], SHAPE_SG[None, :] * k[:, None], s_net


def _draw(w, mu, sg, mult, rng):
    comp = rng.choice(3, size=w.shape[0], p=w[0])
    i = np.arange(w.shape[0])
    return mult * (mu[i, comp] + sg[i, comp] * rng.standard_normal(w.shape[0]))


def _identity_record(eval_dh, season=False):
    n = len(cal.stack_feature_names(season))
    return {"method": cal.STACK, "knots": [cal._stack_identity_knot(d, h, 0, 0, n, None) for d, h in eval_dh],
            "bounds": [0.25, 4.0], "weights_version": "protocol_weights_v1", "fit_span": None, "data_version": None,
            "stack": {"features": cal.stack_feature_names(season), "season": season}}


# ----------------------------------------------------------------------------------------------------- identity
def test_identity_start_reproduces_the_uncalibrated_mixture_exactly():
    rng = np.random.default_rng(0)
    w, mu, sg, _ = _shape_rows(500, rng)
    d, h = np.repeat([0, 1], 250), np.ones(500, dtype=int)
    x = rng.normal(3.0, 2.0, (500, F))
    rec = _identity_record([(0, 1), (1, 1)])
    for lsn in (None, rng.normal(0, 1, 500), np.full(500, -np.inf)):       # b == 1: s_net never enters, even non-finite
        cm = cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d, "h": h, "stack_x": x,
                                    "stack_log_snet": lsn}, cal.STACK, rec)
        assert np.array_equal(cm.loc, mu) and np.array_equal(cm.scale, sg) and np.array_equal(cm.weights, w)
    # a fit that cannot run (too few rows) is the identity, flagged, and applies exactly as well
    z = rng.normal(0, 1, 500)
    fit = cal.fit_stack_loglinear(w, mu, sg, z, d, h, np.arange(500) * DAY_NS, x, np.arange(500) * DAY_NS + 1,
                                  [(0, 1), (1, 1)], season=False, min_rows=10_000)
    assert all(k["fallback"] == "too_few_rows" and k["a"] == 0.0 and k["b"] == 1.0 and not any(k["coef"]) for k in fit["knots"])
    cm = cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d, "h": h, "stack_x": x}, cal.STACK, fit)
    assert np.array_equal(cm.loc, mu) and np.array_equal(cm.scale, sg)
    # the inputs are required: a caller without them is refused, never silently uncalibrated
    with pytest.raises(cal.CalibrationError, match="stack_x"):
        cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d, "h": h}, cal.STACK, fit)
    with pytest.raises(cal.CalibrationError, match="no knot"):
        cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d + 5, "h": h, "stack_x": x}, cal.STACK, fit)


# ----------------------------------------------------------------------------------------------------- recovery
def test_fit_recovers_a_known_log_linear_scale():
    rng = np.random.default_rng(1)
    n = 30_000
    w, mu, sg, s_net = _shape_rows(n, rng)
    u = rng.standard_normal((n, F))
    x = 3.0 + 2.0 * u                                   # raw inputs; standardised they are ~ u
    x[:, 2] = 7.0                                       # a constant column: dropped (coefficient 0)
    a0, b0 = 0.15, 0.6
    c0 = np.zeros(F)
    c0[[0, 5, 10]] = [0.30, -0.20, 0.10]
    true_m = np.exp(a0 + (b0 - 1.0) * np.log(s_net) + u @ c0)       # true scale / s_net
    z = _draw(w, mu, sg, true_m, rng)
    d, h = np.zeros(n, dtype=int), np.ones(n, dtype=int)
    asof = np.sort(rng.integers(0, 200, n)) * DAY_NS
    rec = cal.fit_stack_loglinear(w, mu, sg, z, d, h, asof, x, asof + 1, [(0, 1)], season=False, min_rows=100,
                                  window_days=10_000.0)
    k = rec["knots"][0]
    assert k["fallback"] is None and k["n_window"] == n and k["features_used"][2] is False and k["coef"][2] == 0.0
    assert k["a"] == pytest.approx(a0, abs=0.03) and k["b"] == pytest.approx(b0, abs=0.03)
    np.testing.assert_allclose(k["coef"], c0, atol=0.03)
    assert k["crps_after"] < k["crps_before"]
    # the forward check sees the same gain out of sample
    assert k["holdout_crps_after"] < k["holdout_crps_before"] and k["n_check"] > 0
    # the stored record applies the fitted multiplier: loc and scale are rescaled together (shape unchanged)
    cm = cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d, "h": h, "stack_x": x}, cal.STACK, rec)
    m = cm.scale / sg
    np.testing.assert_allclose(cm.loc, mu * m, rtol=1e-12)
    assert np.corrcoef(np.log(m[:, 0]), np.log(true_m))[0, 1] > 0.99
    assert rec["stack"]["features"] == list(cal.STACK_FEATURES) and rec["stack"]["season"] is False


# ----------------------------------------------------------------------------------------------------- allowed rows
def test_rows_outside_the_window_and_unmatured_labels_change_nothing():
    rng = np.random.default_rng(2)
    n = 6000
    w, mu, sg, s_net = _shape_rows(n, rng)
    x = rng.normal(0, 1, (n, F))
    z = _draw(w, mu, sg, np.exp(0.2 * x[:, 0]), rng)
    d, h = np.zeros(n, dtype=int), np.ones(n, dtype=int)
    asof = np.sort(rng.integers(0, 400, n)) * DAY_NS                   # 400 days
    lab = asof + 3 * DAY_NS                                            # label available 3 days after the as-of
    kw = dict(season=False, min_rows=100, window_days=150.0, check_blocks=2, fit_span=[0, 400 * DAY_NS])
    base = cal.fit_stack_loglinear(w, mu, sg, z, d, h, asof, x, lab, [(0, 1)], **kw)
    keys = ("a", "b", "coef", "x_mean", "x_sd", "n_window", "holdout_crps_before", "holdout_crps_after")
    # (1) rows of day 0 lie before the 150-day window of the final fit (latest as-of ~399 d) and of the check's fit
    # (block [0, 200 d), latest as-of ~196 d): perturbing them changes nothing
    old = np.flatnonzero(asof < 1 * DAY_NS)
    assert old.size
    z1, x1 = z.copy(), x.copy()
    z1[old] *= 50.0
    x1[old] += 9.0
    p1 = cal.fit_stack_loglinear(w, mu, sg, z1, d, h, asof, x1, lab, [(0, 1)], **kw)
    for key in keys:
        assert p1["knots"][0][key] == base["knots"][0][key], key
    # (2) the check's fit block ends at 200 d: a row of that block whose label matures after 200 d is not a check-fit row
    # (with a window covering everything it is a final-fit row: the final knot changes, the held-out check must not)
    late = np.flatnonzero((asof < 200 * DAY_NS) & (lab >= 200 * DAY_NS))
    assert late.size
    kw2 = dict(kw, window_days=10_000.0)
    base2 = cal.fit_stack_loglinear(w, mu, sg, z, d, h, asof, x, lab, [(0, 1)], **kw2)
    z2 = z.copy()
    z2[late] *= 50.0
    p2 = cal.fit_stack_loglinear(w, mu, sg, z2, d, h, asof, x, lab, [(0, 1)], **kw2)
    assert p2["knots"][0]["holdout_crps_before"] == base2["knots"][0]["holdout_crps_before"]
    assert p2["knots"][0]["holdout_crps_after"] == base2["knots"][0]["holdout_crps_after"]
    assert p2["knots"][0]["check_folds"] == base2["knots"][0]["check_folds"]
    assert p2["knots"][0]["a"] != base2["knots"][0]["a"]                # ... while the final fit does see them


# ----------------------------------------------------------------------------------------------------- trainer / artifact / API
@pytest.fixture(scope="module")
def stack_run(v2_store, tmp_path_factory):
    store, truth = v2_store
    root = tmp_path_factory.mktemp("stack")
    cfg = _train_cfg(epochs=1, mode="self", calibration__method="stack_loglinear", calibration__stack_min_rows=20,
                     calibration__candidates=["sigma_scale"])
    rep = trainer.train(cfg, root / "stack", device="cpu", weights=WEIGHTS, store=store)
    base = trainer.train(_train_cfg(epochs=1, mode="self"), root / "base", device="cpu", weights=WEIGHTS, store=store)
    return store, truth, root, cfg, rep, base


def test_trainer_fits_on_the_selection_rows_and_the_artifact_round_trips(stack_run):
    store, truth, root, cfg, rep, base = stack_run
    c = rep["calibration"]
    assert c["method"] == cal.STACK and c["fit_span"] == [C.iso_to_ns(SPLIT["validation_start"]), C.iso_to_ns(SPLIT["validation_end"])]
    assert c["stack"]["season"] is False and c["stack"]["features"] == list(cal.STACK_FEATURES)
    counts = rep["selection"]["counts"]
    for k in c["knots"]:
        assert k["n"] == counts[f"{k['d']},{k['h']}"]                  # exactly the selection rows of the cell
    assert any(k["fallback"] is None for k in c["knots"])
    a = load_artifact(root / "stack" / "model.rmf")
    assert a.calibration == c and a.calibration["alternatives"]["sigma_scale"]["method"] == "sigma_scale"
    assert a.configs["calibration"]["stack_min_rows"] == 20 and "stack_window_days" not in a.configs["calibration"]
    comp = rep["calibration_comparison"]["methods"][cal.STACK]
    assert comp["heldout_check"]["balanced_before"] is not None and len(comp["stack_cells"]) == len(c["knots"])
    # the network weights are those of the default flow (calibration never touches training)
    b = load_artifact(root / "base" / "model.rmf")
    assert all(np.array_equal(a.tensors[n], b.tensors[n]) for n in b.tensors)


def test_api_predict_applies_the_stack_record(stack_run):
    store, truth, root, cfg, rep, base = stack_run
    sids = truth["sids"][:3]
    qs = [Query(0, 1), Query(0, 3), Query(1, 1)]
    mem = load_member(root / "stack" / "model.rmf", "cpu")
    none = copy.copy(mem)
    none.art = copy.copy(mem.art)
    none.art.calibration = cal.identity_calibration([tuple(x) for x in mem.art.configs["data"]["eval_dh"]], method="none")
    got = predict([mem], store, sids, None, asof=ASOF, queries=qs, device="cpu")
    ref = predict([none], store, sids, None, asof=ASOF, queries=qs, device="cpu")
    prep = prepare(store, FeatureConfig(**mem.art.configs["feature"]))
    t = C.iso_to_ns(ASOF)
    n_changed = 0
    for g, r in zip(got, ref):
        assert g.status == r.status == "OK"
        f = r.forecast
        ps = prep.streams[f.target_stream]
        k = int(np.searchsorted(ps.available, t, side="right") - 1)
        w, loc, sc = np.asarray(f.weights), np.asarray(f.loc), np.asarray(f.scale)
        # independent: s_net in the evaluation units = total std of the log-return mixture / (vol_ref_k sqrt(h))
        lsn = cal.mixture_log_std(w[None], loc[None], sc[None]) - math.log(float(ps.vol_ref[k]) * math.sqrt(f.h))
        x = cal.stack_feature_matrix(prep, [f.target_stream], [t], False)
        m = cal.stack_multiplier_array(mem.art.calibration, [f.d], [f.h], x, lsn)[0]
        np.testing.assert_allclose(g.forecast.scale, sc * m, rtol=1e-6)
        np.testing.assert_allclose(g.forecast.loc, loc * m, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(g.forecast.weights, w, rtol=1e-12)
        n_changed += abs(m - 1.0) > 1e-6
    assert n_changed > 0


def test_evaluate_stack_records_match_serving_distribution(stack_run, tmp_path):
    import pyarrow.parquet as pq
    from rmf.forecast import ns_column
    store, truth, root, cfg, rep, base = stack_run
    prep = prepare(store, FeatureConfig.from_config(cfg))
    path=root/"stack"/"model.rmf"
    write_records([path], None, None, start="2015-11-16T00:00:00+00:00",
                  end="2015-11-22T00:00:00+00:00", dh=None, out_parquet=tmp_path/"r.parquet", system="D-self",
                  variant="x", seed=11, fold="T", panel=PANEL, device="cpu", prepared=prep)
    table=pq.read_table(tmp_path/"r.parquet")
    mem=load_member(path,"cpu")
    raw=copy.copy(mem);raw.art=copy.copy(mem.art)
    raw.art.calibration=cal.identity_calibration([tuple(x) for x in mem.art.configs["data"]["eval_dh"]],method="none")
    changed=0
    for i in range(0,min(table.num_rows,18),3):
        sid=table.column("target_stream")[i].as_py()
        d,h=table.column("d")[i].as_py(),table.column("h")[i].as_py()
        t=int(ns_column(table,"asof")[i])
        args=dict(asof=t,queries=[Query(d,h)],device="cpu")
        a=predict(mem,store,[sid],None,**args)[0]
        b=predict(raw,store,[sid],None,**args)[0]
        assert a.status==b.status=="OK"
        for field in ("weights","loc","scale"):
            np.testing.assert_allclose(table.column(field)[i].as_py(),getattr(a.forecast,field),rtol=1e-5,atol=1e-9)
        changed+=not np.allclose(a.forecast.scale,b.forecast.scale,rtol=1e-5,atol=1e-9)
    assert changed>0


# ----------------------------------------------------------------------------------------------------- default flow
def test_default_flow_is_unchanged(stack_run):
    store, truth, root, cfg, rep, base = stack_run
    d = _train_cfg(epochs=1, mode="self")
    assert d["calibration"]["method"] == "sigma_scale" and d["calibration"]["candidates"] == []
    stripped = copy.deepcopy(d)
    for k in ("stack_window_days", "stack_min_rows", "stack_mult_bounds", "stack_check_blocks",
              "fit_rows", "fit_loss", "forward_gate", "group_by", "loc_shrink",
              "fit_stride", "conformal_shape", "conformal_guard_raw", "support_shrink",
              "sparse_interval_horizons", "pit_support_horizons", "issued_flat_pit", "flat_immediate_only", "flat_local", "flat_delayed",
              "flat_residual",
              "direction_confidence", "peer_reversal", "recent_interval", "forward_gate_brier", "forward_gate_brier_tol",
              "online_method", "preserve_zero_prob"):  # hash-neutral defaults
        assert d["calibration"][k] == C.HASH_NEUTRAL_DEFAULTS["calibration."+k]
        stripped["calibration"].pop(k)
    assert C.config_hash(d) == C.config_hash(stripped)                       # hash-neutral at the defaults
    assert trainer.artifact_calibration_config(d["calibration"]) == stripped["calibration"]
    residual = copy.deepcopy(d)
    residual["calibration"]["flat_residual"] = True
    assert C.config_hash(residual) != C.config_hash(d)
    assert trainer.artifact_calibration_config(residual["calibration"])["flat_residual"] is True
    intervals = copy.deepcopy(d)
    intervals["calibration"]["sparse_interval_horizons"] = [21]
    assert C.config_hash(intervals) != C.config_hash(d)
    assert trainer.artifact_calibration_config(intervals["calibration"])["sparse_interval_horizons"] == [21]
    grouped = copy.deepcopy(d)
    grouped["calibration"]["group_by"] = "calendar"
    assert trainer.artifact_calibration_config(grouped["calibration"])["group_by"] == "calendar"
    assert C.config_hash(grouped) != C.config_hash(d)
    b = load_artifact(root / "base" / "model.rmf")
    assert b.calibration["method"] == "sigma_scale" and "stack" not in b.calibration and "alternatives" not in b.calibration
    assert not any(k.startswith("stack_") for k in b.configs["calibration"])
    rows = {"sid": np.array(["a"], dtype=object), "asof": np.zeros(1, dtype=np.int64)}
    trainer.attach_stack_inputs(None, None, rows, d["calibration"])          # not configured: a no-op (no data is read)
    assert set(rows) == {"sid", "asof"}
    with pytest.raises(C.ConfigError):
        C.load_config({"schema_version": "rmf-config/v1", "calibration": {"stack_mult_bounds": [1.5, 2.0]}})
    assert C.load_config({"schema_version": "rmf-config/v1",
                          "calibration": {"method": "stack_loglinear"}})["calibration"]["method"] == "stack_loglinear"
    with pytest.raises(C.ConfigError):
        C.load_config({"schema_version": "rmf-config/v1", "calibration": {"method": "stack_loglinear_x"}})
