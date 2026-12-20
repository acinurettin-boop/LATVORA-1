"""sigma_scale fit options: ``calibration.fit_rows`` / ``fit_loss`` /
``forward_gate``.  CPU, synthetic.

The dense fit rows are exactly the dense selection slice of ``dense_diagnostic.py`` (every observed target bar of the
selection span as a close anchor, labels purged at the selection end) and nothing else; a CRPS fit recovers a planted
scale and moves far less than the NLL fit under a few planted outliers; the forward gate returns the identity when the
multiplier only fits the first block (and keeps a multiplier that does generalise); the gate's folds use only rows whose
label is available before the block end; at the defaults the record, the config hash and the artifact configs are exactly
the earlier ones.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from rmf import calibration as cal
from rmf import config as C
from rmf import trainer
from rmf.api import Query, predict
from rmf.artifact import load_artifact
from rmf.evaluate import load_member
from rmf.features import FeatureConfig, prepare
from test_latvora_v2 import DAY_NS, SPLIT, WEIGHTS, _train_cfg, v2_store  # noqa: F401  (fixture)

W3 = np.array([0.5, 0.3, 0.2])
SG3 = np.array([0.7, 1.0, 1.8])
ASOF = "2015-11-20T00:00:00+00:00"


@pytest.mark.parametrize("bad", [
    None, [], "30", np.nan, -np.inf, .99, 0, -1, True, np.bool_(True),
    np.timedelta64(2, "D"), np.timedelta64(2, "ns"), np.timedelta64("NaT", "ns"),
])
def test_distribution_calibration_fitters_require_a_positive_integer_support_floor(bad):
    n = 8
    w = np.ones((n, 1))
    args = (w, np.zeros_like(w), w, np.full(n, 2.), np.zeros(n, dtype=int), np.ones(n, dtype=int))
    issue = np.arange(n, dtype=np.int64)
    cells = [(0, 1)]
    x = np.zeros((n, len(cal.stack_feature_names(False))))
    for fit in (
        lambda: cal.fit_sigma_scale(*args, cells, min_rows=bad),
        lambda: cal.fit_conformal_quantile(*args, issue, cells, base="raw", min_rows=bad),
        lambda: cal.fit_stack_loglinear(*args, issue, x, issue, cells, season=False, min_rows=bad),
    ):
        with pytest.raises(cal.CalibrationError, match="min_rows must be a positive integer") as err:
            fit()
        assert err.value.code == "LATVORA_CALIBRATION_INVALID"


def test_valid_distribution_support_threshold_controls_the_fit():
    w = np.ones((8, 1))
    args = (w, np.zeros_like(w), w, np.full(8, 2.), np.zeros(8, dtype=int), np.ones(8, dtype=int), [(0, 1)])
    assert cal.fit_sigma_scale(*args)["knots"][0]["scale"] == 1.
    assert cal.fit_sigma_scale(*args, min_rows=np.int64(8))["knots"][0]["scale"] == 2.


def _rows(n: int, rng, true_c: np.ndarray | float):
    """A fixed zero-mean 3-component mixture per row; z drawn from that mixture with its sigmas times ``true_c``."""
    w = np.tile(W3, (n, 1))
    mu = np.zeros((n, 3))
    sg = np.tile(SG3, (n, 1))
    comp = rng.choice(3, size=n, p=W3)
    z = np.broadcast_to(np.asarray(true_c, dtype=np.float64), (n,)) * SG3[comp] * rng.standard_normal(n)
    return w, mu, sg, z


def _legacy_fit_scale(weights, mu, sigma, z, lo, hi, n_grid=61):
    """The sigma_scale fit before the options existed (verbatim logic), for the bit-identity check."""
    def f(c):
        return float(np.mean(cal.mixture_nll(weights, mu, sigma * c, z)))
    grid = np.unique(np.concatenate([np.geomspace(lo, hi, n_grid), [1.0]]))
    vals = np.array([f(c) for c in grid])
    i = int(np.argmin(vals))
    best_c, best_v = float(grid[i]), float(vals[i])
    a, b = float(grid[max(i - 1, 0)]), float(grid[min(i + 1, len(grid) - 1)])
    if b > a:
        res = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-6})
        if res.success and a <= res.x <= b and float(res.fun) < best_v:
            best_c, best_v = float(res.x), float(res.fun)
    before = f(1.0)
    best_c = min(max(best_c, lo), hi)
    after = f(best_c)
    if after > before:
        best_c, after = 1.0, before
    return best_c, before, after


# ----------------------------------------------------------------------------------------------------- fit loss
def test_crps_fit_recovers_a_planted_scale():
    rng = np.random.default_rng(0)
    n = 20_000
    for c0 in (0.7, 1.35):
        w, mu, sg, z = _rows(n, rng, c0)
        d, h = np.zeros(n, dtype=int), np.ones(n, dtype=int)
        rec = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], loss="crps")
        k = rec["knots"][0]
        assert k["scale"] == pytest.approx(c0, rel=0.03)
        assert k["crps_after"] < k["crps_before"] and k["nll_after"] is not None
        assert rec["fit"] == {"rows": "anchors", "loss": "crps", "forward_gate": False}


def test_crps_fit_is_less_sensitive_to_a_few_outliers_than_nll():
    rng = np.random.default_rng(1)
    n = 2000
    w, mu, sg, z = _rows(n, rng, 1.0)                      # correctly specified: the true multiplier is 1
    d, h = np.zeros(n, dtype=int), np.ones(n, dtype=int)
    clean = {loss: cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], loss=loss)["knots"][0]["scale"]
             for loss in ("nll", "crps")}
    zo = z.copy()
    zo[rng.choice(n, 6, replace=False)] = np.array([40.0, -40.0, 35.0, -30.0, 45.0, -50.0])   # 0.3 % of the rows
    dirty = {loss: cal.fit_sigma_scale(w, mu, sg, zo, d, h, [(0, 1)], loss=loss)["knots"][0]["scale"]
             for loss in ("nll", "crps")}
    assert abs(clean["nll"] - 1.0) < 0.05 and abs(clean["crps"] - 1.0) < 0.05
    shift = {loss: abs(math.log(dirty[loss] / clean[loss])) for loss in ("nll", "crps")}
    assert shift["nll"] > 0.15                              # the NLL fit is dragged by six rows
    assert shift["crps"] < shift["nll"] / 3.0 and shift["crps"] < 0.06


# ----------------------------------------------------------------------------------------------------- forward gate
def _block_world(rng, c_blocks, n_per_block=3000, lag_days=2):
    """Rows over 3 equal 30-day blocks of a 90-day fit span; block b drawn with multiplier ``c_blocks[b]``."""
    span = [0, 90 * DAY_NS]
    cs = np.repeat(np.asarray(c_blocks, dtype=np.float64), n_per_block)
    w, mu, sg, z = _rows(cs.size, rng, cs)
    blk = np.repeat(np.arange(3), n_per_block)
    asof = blk * 30 * DAY_NS + np.concatenate([np.sort(rng.integers(0, 30 * DAY_NS, n_per_block)) for _ in range(3)])
    lab = asof + lag_days * DAY_NS
    d, h = np.zeros(cs.size, dtype=int), np.ones(cs.size, dtype=int)
    return w, mu, sg, z, d, h, asof, lab, span


@pytest.mark.parametrize("loss", ["nll", "crps"])
def test_forward_gate_returns_the_identity_when_the_multiplier_fits_block_one_only(loss):
    rng = np.random.default_rng(2)
    w, mu, sg, z, d, h, asof, lab, span = _block_world(rng, [1.6, 1.0, 1.0])
    rec = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], loss=loss, forward_gate=True, asof=asof, label_avail=lab,
                              fit_span=span, rows="dense")
    k = rec["knots"][0]
    assert k["scale_fitted"] > 1.1                         # the all-rows fit does see block 1 ...
    g = k["gate"]
    assert len(g["folds"]) == 2 and all(f["scale"] is not None for f in g["folds"])
    assert g["holdout_crps_after"] > g["holdout_crps_before"]     # ... but it does not generalise to the later blocks
    assert g["kept"] is False and k["scale"] == 1.0 and k["fallback"] == "forward_gate_no_gain"
    assert k["crps_after"] == k["crps_before"]             # the stored multiplier is the identity
    assert rec["fit"]["forward_gate"] is True and rec["fit"]["gate_edges"] == cal.forward_block_edges(span)
    assert rec["fit"]["rows"] == "dense" and rec["fit"]["loss"] == loss
    # applying the record leaves the mixture unchanged
    cm = cal.apply_calibration({"weights": w, "loc": mu, "scale": sg, "d": d, "h": h}, "sigma_scale", rec)
    assert np.array_equal(cm.scale, sg)


def test_forward_gate_keeps_a_multiplier_that_generalises():
    rng = np.random.default_rng(3)
    w, mu, sg, z, d, h, asof, lab, span = _block_world(rng, [1.4, 1.4, 1.4])
    rec = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], loss="crps", forward_gate=True, asof=asof, label_avail=lab,
                              fit_span=span)
    k = rec["knots"][0]
    assert k["gate"]["kept"] is True and k["gate"]["decision"] == "kept" and "fallback" not in k
    assert k["scale"] == k["scale_fitted"] == pytest.approx(1.4, rel=0.04)
    assert k["gate"]["holdout_crps_after"] < k["gate"]["holdout_crps_before"]


def test_forward_gate_folds_use_only_matured_labels_of_the_earlier_blocks():
    rng = np.random.default_rng(4)
    w, mu, sg, z, d, h, asof, lab, span = _block_world(rng, [1.3, 1.3, 1.3], lag_days=3)
    kw = dict(loss="crps", forward_gate=True, asof=asof, label_avail=lab, fit_span=span)
    base = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], **kw)["knots"][0]["gate"]
    edge1 = cal.forward_block_edges(span)[1]
    late = np.flatnonzero((asof < edge1) & (lab >= edge1))  # block-1 rows whose label matures after the block end
    assert late.size
    z2 = z.copy()
    z2[late] *= 25.0
    pert = cal.fit_sigma_scale(w, mu, sg, z2, d, h, [(0, 1)], **kw)["knots"][0]["gate"]
    f0, p0 = base["folds"][0], pert["folds"][0]
    assert f0["n_fit"] == p0["n_fit"] == int(((asof < edge1) & (lab < edge1)).sum())
    assert f0["scale"] == p0["scale"] and f0["crps_before"] == p0["crps_before"] and f0["crps_after"] == p0["crps_after"]
    with pytest.raises(cal.CalibrationError, match="forward_gate"):
        cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], forward_gate=True, fit_span=span)
    with pytest.raises(cal.CalibrationError, match="fit_loss"):
        cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], loss="mae")


# ----------------------------------------------------------------------------------------------------- defaults
def test_default_fit_is_bit_identical_to_the_earlier_fit():
    rng = np.random.default_rng(5)
    n = 3000
    w, mu, sg, z = _rows(n, rng, np.exp(rng.normal(0.1, 0.3, n)))
    d = np.repeat([0, 1], n // 2)
    h = np.ones(n, dtype=int)
    rec = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1), (1, 1), (1, 5)])
    assert "fit" not in rec and set(rec) == {"method", "knots", "bounds", "weights_version", "fit_span", "data_version"}
    for k in rec["knots"][:2]:
        m = (d == k["d"]) & (h == k["h"])
        c, b, a = _legacy_fit_scale(w[m], mu[m], sg[m], z[m], 0.5, 2.0)
        assert k == {"d": k["d"], "h": k["h"], "scale": c, "n": int(m.sum()), "nll_before": b, "nll_after": a}
    assert rec["knots"][2] == {"d": 1, "h": 5, "scale": 1.0, "n": 0, "nll_before": None, "nll_after": None,
                               "fallback": "too_few_rows"}
    v0 = cal.calibration_version(rec)
    assert cal.calibration_version({**rec, "fit": {"rows": "dense"}}) != v0


def test_config_keys_are_hash_neutral_at_the_defaults_and_validated():
    d = _train_cfg(epochs=1, mode="self")
    assert (d["calibration"]["fit_rows"], d["calibration"]["fit_loss"], d["calibration"]["forward_gate"]) == \
        ("anchors", "nll", False)
    stripped = copy.deepcopy(d)
    for k in ("fit_rows", "fit_loss", "forward_gate"):
        stripped["calibration"].pop(k)
    assert C.config_hash(d) == C.config_hash(stripped)      # hash-neutral at the defaults
    assert trainer.artifact_calibration_config(d["calibration"]) == trainer.artifact_calibration_config(stripped["calibration"])
    assert not any(k in trainer.artifact_calibration_config(d["calibration"]) for k in ("fit_rows", "fit_loss",
                                                                                       "forward_gate"))
    # a config written before the keys existed reads as the defaults
    assert trainer.calibration_fit_options(stripped["calibration"]) == {"fit_rows": "anchors", "fit_loss": "nll",
                                                                       "forward_gate": False}
    nd = _train_cfg(epochs=1, mode="self", calibration__fit_rows="dense", calibration__fit_loss="crps",
                    calibration__forward_gate=True)
    assert C.config_hash(nd) != C.config_hash(d)
    for bad in ({"fit_rows": "all"}, {"fit_loss": "mae"}, {"forward_gate": "yes"}):
        with pytest.raises(C.ConfigError):
            C.load_config({"schema_version": "rmf-config/v1", "calibration": bad})


# ----------------------------------------------------------------------------------------------------- trainer
@pytest.fixture(scope="module")
def fit_runs(v2_store, tmp_path_factory):
    store, truth = v2_store
    root = tmp_path_factory.mktemp("calfit")
    common = dict(epochs=1, mode="self", data__row_stride=5)
    seen: dict = {}
    cfg = _train_cfg(**common, calibration__fit_rows="dense", calibration__fit_loss="crps",
                     calibration__forward_gate=True)
    rep = trainer.train(cfg, root / "dense", device="cpu", weights=WEIGHTS, store=store,
                        hooks={"calibration_rows": lambda rows: seen.__setitem__("dense", rows),
                               "anchors": lambda kind, items: seen.__setitem__(kind, items)})
    base = trainer.train(_train_cfg(**common), root / "base", device="cpu", weights=WEIGHTS, store=store,
                         hooks={"calibration_rows": lambda rows: seen.__setitem__("base", rows)})
    return store, root, cfg, rep, base, seen


def test_dense_fit_rows_are_the_dense_selection_slice(fit_runs):
    store, root, cfg, rep, base, seen = fit_runs
    s0, s1 = C.iso_to_ns(SPLIT["validation_start"]), C.iso_to_ns(SPLIT["validation_end"])
    prep = trainer.truncate_prepared(prepare(store, FeatureConfig.from_config(cfg)), s1)
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dense = trainer.calibration_dense_items(prep, panel, s0, s1)
    # the dense slice definition (dense_diagnostic.dense_anchors): every observed target bar with s0 <= available < s1
    indep = sorted((sid, int(k), int(prep.streams[sid].available[k])) for sid in sorted(set(panel.target_streams))
                   for k in np.flatnonzero(prep.streams[sid].obs & (prep.streams[sid].available >= s0)
                                           & (prep.streams[sid].available < s1)))
    assert sorted(dense) == indep
    assert len(dense) > len(seen["selection"]) and rep["calibration_comparison"]["fit_rows"]["anchors"] == len(dense)
    rows = seen["dense"]
    pairs = {(s, int(t)) for s, t in zip(rows["sid"], rows["asof"])}
    assert pairs <= {(s, t) for s, _, t in dense}          # only dense selection anchors (no training row, no event anchor)
    assert rows["asof"].min() >= s0 and rows["asof"].max() < s1
    assert rows["label_avail"].max() < s1                  # every fit label is available before the selection end
    counts = rep["calibration_comparison"]["fit_rows"]["counts"]
    for k in rep["calibration"]["knots"]:
        assert k["n"] == counts[f"{k['d']},{k['h']}"] == int(((rows["d"] == k["d"]) & (rows["h"] == k["h"])).sum())
        assert k["n"] > rep["selection"]["counts"][f"{k['d']},{k['h']}"]
    # the default flow fits on the selection anchors (event anchors included), as before
    assert len(seen["base"]["z"]) == sum(base["selection"]["counts"].values())


def test_dense_fit_stride_changes_only_calibration_sampling(fit_runs):
    store, root, dense_cfg, dense_report, _, _ = fit_runs
    default = C.load_config(dense_cfg, overrides=["calibration.fit_stride=1"])
    assert C.config_hash(dense_cfg) == C.config_hash(default)
    with pytest.raises(C.ConfigError, match="requires calibration.fit_rows=dense"):
        C.load_config(dense_cfg, overrides=["calibration.fit_rows=anchors", "calibration.fit_stride=2"])
    cfg = C.load_config(dense_cfg, overrides=["calibration.fit_stride=2"])
    observed = []
    rep = trainer.train(cfg, root / "dense-strided", device="cpu", weights=WEIGHTS, store=store,
                        hooks={"calibration_rows": observed.append})
    cut = C.iso_to_ns(SPLIT["validation_end"])
    prep = trainer.truncate_prepared(prepare(store, FeatureConfig.from_config(cfg)), cut)
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    items = trainer.calibration_dense_items(prep, panel, C.iso_to_ns(SPLIT["validation_start"]), cut, stride=2)
    assert rep["calibration_comparison"]["fit_rows"]["anchors"] == len(items)
    assert rep["calibration_comparison"]["fit_rows"]["stride"] == 2
    assert len(items) < dense_report["calibration_comparison"]["fit_rows"]["anchors"]
    assert rep["anchors"]["selection"] == dense_report["anchors"]["selection"]
    assert {(s, t) for s, t in zip(observed[0]["sid"], observed[0]["asof"])} <= {(s, t) for s, _, t in items}
    assert observed[0]["label_avail"].max() < cut
    art = load_artifact(root / "dense-strided" / "model.rmf")
    assert art.configs["calibration"]["fit_stride"] == 2


def test_trainer_record_is_a_function_of_the_fit_rows_only(fit_runs):
    store, root, cfg, rep, base, seen = fit_runs
    c = rep["calibration"]
    assert c["fit"]["rows"] == "dense" and c["fit"]["loss"] == "crps" and c["fit"]["forward_gate"] is True
    fit_span = [C.iso_to_ns(SPLIT["validation_start"]), C.iso_to_ns(SPLIT["validation_end"])]
    assert c["fit_span"] == fit_span and c["fit"]["gate_edges"][0] == fit_span[0] and c["fit"]["gate_edges"][-1] == fit_span[1]
    rows = seen["dense"]
    eval_dh = [tuple(x) for x in cfg["data"]["eval_dh"]]
    again = cal.fit_sigma_scale(rows["w"], rows["mu"], rows["sigma"], rows["z"], rows["d"], rows["h"], eval_dh,
                                bounds=tuple(cfg["calibration"]["bounds"]), fit_span=fit_span, data_version=c["data_version"],
                                loss="crps", forward_gate=True, asof=rows["asof"], label_avail=rows["label_avail"],
                                rows="dense")
    assert again == c                                      # with the rows above (dense selection rows only): no other input
    # every knot carries the gate decision and its held-out numbers; training.json carries them in the comparison
    for k in c["knots"]:
        assert "gate" in k and "scale_fitted" in k
        if k["gate"] is not None and k["gate"]["holdout_crps_before"] is not None:
            assert k["gate"]["kept"] == (k["gate"]["holdout_crps_after"] < k["gate"]["holdout_crps_before"])
            assert k["scale"] == (k["scale_fitted"] if k["gate"]["kept"] else 1.0)
    comp = rep["calibration_comparison"]["methods"]["sigma_scale"]
    assert comp["fit"] == c["fit"] and len(comp["gate_cells"]) == len(c["knots"])
    assert comp["heldout_check"]["balanced_before"] is not None
    a = load_artifact(root / "dense" / "model.rmf")
    assert a.calibration == c
    assert a.configs["calibration"]["fit_rows"] == "dense" and a.configs["calibration"]["forward_gate"] is True
    # calibration never touches training: the network weights are those of the default flow
    b = load_artifact(root / "base" / "model.rmf")
    assert all(np.array_equal(a.tensors[n], b.tensors[n]) for n in b.tensors)


def test_default_trainer_flow_is_unchanged(fit_runs):
    store, root, cfg, rep, base, seen = fit_runs
    b = load_artifact(root / "base" / "model.rmf")
    assert "fit" not in b.calibration and not any(k in b.configs["calibration"] for k in ("fit_rows", "fit_loss",
                                                                                       "forward_gate"))
    for k in b.calibration["knots"]:
        assert set(k) <= {"d", "h", "scale", "n", "nll_before", "nll_after", "fallback"}
    assert "fit_rows" not in base["calibration_comparison"]
    assert "fit" not in base["calibration_comparison"]["methods"]["sigma_scale"]


def test_api_predict_applies_the_gated_record(fit_runs):
    store, root, cfg, rep, base, seen = fit_runs
    mem = load_member(root / "dense" / "model.rmf", "cpu")
    none = copy.copy(mem)
    none.art = copy.copy(mem.art)
    none.art.calibration = cal.identity_calibration([tuple(x) for x in mem.art.configs["data"]["eval_dh"]], method="none")
    qs = [Query(0, 1), Query(0, 3), Query(1, 1)]
    sids = sorted(store.streams)[:3]
    got = predict([mem], store, sids, None, asof=ASOF, queries=qs, device="cpu")
    ref = predict([none], store, sids, None, asof=ASOF, queries=qs, device="cpu")
    for g, r in zip(got, ref):
        assert g.status == r.status == "OK"
        m = cal.sigma_multiplier(mem.art.calibration, g.forecast.d, g.forecast.h)
        np.testing.assert_allclose(np.asarray(g.forecast.scale), np.asarray(r.forecast.scale) * m, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(g.forecast.loc), np.asarray(r.forecast.loc), rtol=1e-9, atol=1e-15)
