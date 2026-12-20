"""Tests for scripts/score.py - the only scoring path."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import integrate, stats

from rmf.calibration import ProtocolWeights
from rmf.forecast import POOL_EVENT_ALIGNMENT_UNVERIFIED, columns_to_table

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
NS = 1_000_000_000
DAY = 86400


def load_script(name: str):
    key = f"_rmf_script_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


score = load_script("score")


# ------------------------------------------------------------------------------------------------
# helpers: a tiny world with known prices, records written in the canonical schema
# ------------------------------------------------------------------------------------------------
T0 = 1_577_836_800 * NS  # 2020-01-01T00:00:00Z


def make_world(n_bars=1400, n_streams=3, seed=0):
    rng = np.random.default_rng(seed)
    streams = {}
    for j in range(n_streams):
        r = rng.standard_normal(n_bars) * 0.01 * (1 + 0.5 * np.sin(np.arange(n_bars) / 90.0 + j))
        logc = np.cumsum(r) + 4.0
        ct = T0 + np.arange(1, n_bars + 1, dtype=np.int64) * DAY * NS
        streams[f"S{j}@86400"] = {"bar_seconds": float(DAY), "close_time": ct, "available": ct.copy(), "logc": logc}
    return streams


def make_truth(streams, slack=0.0):
    from rmf.labels import LabelConfig

    return score.Truth.from_arrays(streams, LabelConfig(max_span_factor=3.0, span_slack_seconds=slack))


def true_y(st, k, d, h):
    return st["logc"][k + d + h] - st["logc"][k + d]


def anchors_for(streams, k_lo, k_hi, dhs):
    rows = []
    for sid, st in streams.items():
        for k in range(k_lo, k_hi):
            for d, h in dhs:
                rows.append((sid, k, d, h))
    return rows


def write_records(path, truth, rows, streams, *, system, variant, seed, fold, panel, mix_fn, status="OK"):
    """mix_fn(sid, k, d, h, vol, y) -> (weights, loc, scale) lists in log-return space."""
    n = len(rows)
    cols = {k: [] for k in ["forecast_id", "model_id", "data_version", "label_version", "scope_version",
                            "calibration_version", "target_stream", "asof", "issued_at", "last_target_event_time",
                            "reference_price", "reference_time", "currency", "return_start", "d", "h",
                            "horizon_nominal_seconds", "clock", "status", "n_context_pooled", "n_context_attended",
                            "selection_method", "selection_hash", "context_contract", "weights", "loc", "scale",
                            "warnings", "ref_close", "system", "variant", "seed", "fold", "panel"]}
    for i, (sid, k, d, h) in enumerate(rows):
        st = streams[sid]
        vol = truth.vol(sid)[k]
        y = true_y(st, k, d, h) if k + d + h < len(st["logc"]) else float("nan")
        w, m, s = mix_fn(sid, k, d, h, vol * math.sqrt(h), y)
        cols["forecast_id"].append(f"{system}{variant}{i}")
        cols["model_id"].append("m")
        cols["data_version"].append("dv")
        cols["label_version"].append("l")
        cols["scope_version"].append("s")
        cols["calibration_version"].append("c")
        cols["target_stream"].append(sid)
        cols["asof"].append(int(st["available"][k]))
        cols["issued_at"].append(int(st["available"][k]))
        cols["last_target_event_time"].append(int(st["close_time"][k]))
        cols["reference_price"].append(float(np.exp(st["logc"][k])))
        cols["reference_time"].append(int(st["close_time"][k]))
        cols["currency"].append("USD")
        cols["return_start"].append("close of bar k")
        cols["d"].append(d)
        cols["h"].append(h)
        cols["horizon_nominal_seconds"].append(float(h * DAY))
        cols["clock"].append("target_bars")
        cols["status"].append(status)
        cols["n_context_pooled"].append(2)
        cols["n_context_attended"].append(2)
        cols["selection_method"].append("full_scan")
        cols["selection_hash"].append("")
        cols["context_contract"].append("ctx-v1")
        cols["weights"].append(list(w))
        cols["loc"].append(list(m))
        cols["scale"].append(list(s))
        cols["warnings"].append([])
        cols["ref_close"].append(float(np.exp(st["logc"][k])))
        cols["system"].append(system)
        cols["variant"].append(variant)
        cols["seed"].append(seed)
        cols["fold"].append(fold)
        cols["panel"].append(panel)
    for k in ("d", "h", "n_context_pooled", "n_context_attended", "seed"):
        cols[k] = np.asarray(cols[k], dtype=np.int32)
    for k in ("asof", "issued_at", "last_target_event_time", "reference_time"):
        cols[k] = np.asarray(cols[k], dtype=np.int64)
    for k in ("reference_price", "horizon_nominal_seconds", "ref_close"):
        cols[k] = np.asarray(cols[k], dtype=np.float64)
    pq.write_table(columns_to_table(cols), path)
    return path


@pytest.mark.parametrize("column,value,alignment", [
    ("warnings", [POOL_EVENT_ALIGNMENT_UNVERIFIED], "UNVERIFIED"),
    ("context_contract", "bundle-v1:3600,86400;rule=equal_weight_union_v1;settle=3600", "LEGACY_UNVERIFIED"),
])
def test_record_score_refuses_unverified_mixed_bar_event(tmp_path, column, value, alignment):
    streams = make_world()
    path = write_records(tmp_path / "pool.parquet", make_truth(streams), [("S0@86400", 15, 0, 1)], streams,
                         system="test", variant="SELF", seed=11, fold="F1", panel="P",
                         mix_fn=lambda *_: ([1.0], [0.0], [0.02]))
    table = pq.read_table(path)
    index = table.schema.get_field_index(column)
    replacement = pa.array([value], type=table.schema.field(index).type)
    pq.write_table(table.set_column(index, column, replacement), path)
    with pytest.raises(score.RecordError, match=f"event_alignment={alignment}; common-event score refused"):
        score.read_record_file(path)


def fold_manifest(tmp_path, k_lo, k_hi, name="F1"):
    start = T0 + (k_lo + 1) * DAY * NS
    end = T0 + (k_hi + 1) * DAY * NS
    obj = {"panel": "PT", "folds": {name: {"train_start": T0, "selection_start": T0 + 300 * DAY * NS,
                                            "selection_end": start, "evaluation_start": int(start),
                                            "evaluation_end": int(end)}}}
    p = tmp_path / "folds.json"
    p.write_text(json.dumps(obj))
    return p


# ------------------------------------------------------------------------------------------------
# math
# ------------------------------------------------------------------------------------------------
def test_ewma_vol_matches_pandas_adjusted_ewm():
    import pandas as pd

    rng = np.random.default_rng(1)
    logc = np.cumsum(rng.standard_normal(300) * 0.02)
    vol = score.ewma_vol(logc, halflife=20.0, warmup=10)
    r2 = pd.Series(np.r_[np.nan, np.diff(logc) ** 2])
    ref = np.sqrt(r2.ewm(halflife=20.0, adjust=True, ignore_na=True).mean().to_numpy())
    assert np.isnan(vol[:10]).all() and np.isfinite(vol[10:]).all()
    np.testing.assert_allclose(vol[10:], np.maximum(ref[10:], 1e-6), rtol=1e-9)


def test_crps_gaussian_matches_formula():
    rng = np.random.default_rng(2)
    n = 200
    y = rng.standard_normal(n) * 0.02
    mu = rng.standard_normal(n) * 0.005
    s = 0.01 + rng.random(n) * 0.02
    m = score.mixture_metrics(np.ones((n, 1)), mu[:, None], s[:, None], y)
    z = (y - mu) / s
    ref = s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
    np.testing.assert_allclose(m["crps"], ref, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(m["nll"], -stats.norm.logpdf(y, mu, s), rtol=1e-10)
    np.testing.assert_allclose(m["pit"], stats.norm.cdf(z), rtol=1e-10, atol=1e-14)



def test_nll_z_sign(tmp_path, world):
    """Scaled PDF Jacobian: NLL(y/b) = NLL(y) - log(b), including the record-scoring path."""
    # Independent scipy Normal logpdf oracle, deliberately testing b on both sides of 1.
    y = np.array([0.0, 0.5, -0.3])
    mu = np.array([0.0, 0.1, -0.2])
    sigma = np.array([2.0, 1.7, 0.6])
    b = np.array([2.0, 0.5, 3.0])
    raw = -stats.norm.logpdf(y, loc=mu, scale=sigma)
    normalized = -stats.norm.logpdf(y / b, loc=mu / b, scale=sigma / b)
    np.testing.assert_allclose(normalized, raw - np.log(b), rtol=0, atol=1e-13)

    paths = _records(tmp_path, world, {"B-self": _mix_self}, variants=("s11",))
    rs = score.read_record_file(paths[0])
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    codec = score.KeyCodec().fit([rs])
    sc = score.score_recordset(rs, world[1], codec, folds)
    assert len(sc.m["nll_z"]) > 0
    np.testing.assert_allclose(
        sc.m["nll_z"], sc.m["nll"] - np.log(sc.m["denom"]), rtol=0, atol=1e-12
    )


def test_crps_mixture_matches_numerical_integration_with_padding():
    w = np.array([[0.3, 0.7, 0.0]])
    mu = np.array([[-0.01, 0.02, 0.0]])
    s = np.array([[0.02, 0.01, 1.0]])
    y = np.array([0.015])
    m = score.mixture_metrics(w, mu, s, y)

    def cdf(x):
        return float(sum(w[0, i] * stats.norm.cdf(x, mu[0, i], s[0, i]) for i in range(3)))

    lo, hi = -0.5, 0.5
    left = integrate.quad(lambda x: cdf(x) ** 2, lo, y[0], limit=400)[0]
    right = integrate.quad(lambda x: (cdf(x) - 1.0) ** 2, y[0], hi, limit=400)[0]
    assert m["crps"][0] == pytest.approx(left + right, rel=1e-6)


def test_protocol_weights_balanced_and_renormalised():
    w = ProtocolWeights({("P", 1, 1): 1.0, ("P", 1, 5): 1.0, ("P", 1, 21): 2.0, ("P", 0, 1): 0.0})
    per = {("P", 1, 1): 1.0, ("P", 1, 5): 2.0, ("P", 1, 21): 3.0, ("P", 0, 1): 100.0}
    assert w.balanced(per) == pytest.approx((1 + 2 + 6) / 4)
    per2 = {("P", 1, 1): 1.0, ("P", 1, 5): 2.0}   # missing cells -> renormalised over present ones
    assert w.balanced(per2) == pytest.approx(1.5)


def test_holm_adjustment():
    adj = score.holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_scale_mixture_em_recovers_components():
    rng = np.random.default_rng(3)
    z = np.concatenate([rng.standard_normal(40000) * 0.5, rng.standard_normal(40000) * 1.0,
                        rng.standard_normal(20000) * 2.5])
    w, s = score.fit_scale_mixture(z, k=3)
    assert s == pytest.approx([0.5, 1.0, 2.5], rel=0.08)
    assert w.sum() == pytest.approx(1.0)
    assert float(np.sum(w * s ** 2)) == pytest.approx(float(np.mean(z ** 2)), rel=1e-3)


def _stratum_pair(n_cells=400, planted=0.0, seed=0, ell=10, G=2, ar_diff=0.0):
    """Two systems whose per-record losses differ by `planted` on average (strong time dependence)."""
    rng = np.random.default_rng(seed)
    per_cell = 40
    cell = np.repeat(np.arange(n_cells), per_cell)
    g = np.tile(np.arange(per_cell) % G, n_cells)
    ar = np.zeros(n_cells)
    for i in range(1, n_cells):
        ar[i] = 0.9 * ar[i - 1] + rng.standard_normal() * 0.1
    base = 1.0 + ar[cell] + 0.2 * rng.standard_normal(len(cell))
    diff = planted + ar_diff * ar[cell] + 0.05 * rng.standard_normal(len(cell))
    la, lb = base + diff, base
    w_g = np.ones(G)
    cnt = np.bincount(cell * G + g, minlength=n_cells * G).reshape(n_cells, G).astype(float)
    cumC = np.vstack([np.zeros((1, G)), np.cumsum(cnt, axis=0)])
    cumS, L = {}, {}
    for lab, loss in (("a", la), ("b", lb)):
        S = np.bincount(cell * G + g, weights=loss, minlength=n_cells * G).reshape(n_cells, G)
        cumS[lab] = np.vstack([np.zeros((1, G)), np.cumsum(S, axis=0)])
        L[lab] = float((cumS[lab][-1] / cumC[-1] * w_g).sum() / w_g.sum())
    return score.Stratum("P", "F1", len(cell), n_cells, ell, G, w_g, cumC, cumS, L, int(np.ceil(n_cells / ell)))


def test_block_bootstrap_interval_covers_planted_difference_and_null():
    R = 1500
    st = _stratum_pair(planted=0.02, seed=1)
    starts = score.make_starts(st.n_cells, st.ell, R, np.random.default_rng(5))
    bt = st.boot(starts)
    row = score.compare_pair([st], "a", "b", [bt])
    assert row["ci_lo"] < 0.02 < row["ci_hi"]
    assert row["ci_lo"] > 0.0 and row["p_one_sided"] < 0.05
    st0 = _stratum_pair(planted=0.0, seed=2)
    bt0 = st0.boot(score.make_starts(st0.n_cells, st0.ell, R, np.random.default_rng(6)))
    r0 = score.compare_pair([st0], "a", "b", [bt0])
    assert r0["ci_lo"] < 0.0 < r0["ci_hi"]


def test_block_interval_is_wider_than_iid_when_differences_are_autocorrelated():
    out = {}
    for name, ell in (("block", 25), ("iid", 1)):
        s = _stratum_pair(planted=0.0, seed=3, ell=ell, ar_diff=1.0)
        bt = s.boot(score.make_starts(s.n_cells, s.ell, 1500, np.random.default_rng(7)))
        r = score.compare_pair([s], "a", "b", [bt])
        out[name] = r["ci_hi"] - r["ci_lo"]
    assert out["block"] > 1.5 * out["iid"]


# ------------------------------------------------------------------------------------------------
# labels, windows, join, weights, decision table (no torch, no store: Truth.from_arrays)
# ------------------------------------------------------------------------------------------------
K_LO, K_HI = 600, 1000
DHS = [(1, 1), (1, 5)]
W_PT = ProtocolWeights({("PT", 1, 1): 1.0, ("PT", 1, 5): 3.0})


def _mix_self(sid, k, d, h, denom, y):
    return [1.0], [0.0], [denom]


def _mix_rel(sid, k, d, h, denom, y):
    return [1.0], [0.5 * y], [0.8 * denom]


def _mix_plc(sid, k, d, h, denom, y):
    rng = np.random.default_rng((k * 131 + d * 17 + h) % (2 ** 32))
    return [1.0], [0.5 * float(rng.standard_normal()) * denom], [0.8 * denom]


@pytest.fixture(scope="module")
def world():
    streams = make_world()
    truth = make_truth(streams)
    return streams, truth


def _records(tmp_path, world, systems, *, fold="F1", drop=None, k_lo=K_LO, k_hi=K_HI, variants=("s11", "ens")):
    streams, truth = world
    rows = anchors_for(streams, k_lo, k_hi, DHS)
    out = []
    for system, fn in systems.items():
        for vi, v in enumerate(variants):
            sub = rows
            if drop and system in drop:
                rng = np.random.default_rng(9)
                keep = rng.random(len(rows)) >= drop[system]
                sub = [r for r, kk in zip(rows, keep) if kk]
            p = tmp_path / f"{system}_{v}.parquet"
            write_records(p, truth, sub, streams, system=system, variant=v, seed=11 if v != "ens" else -1,
                          fold=fold, panel="PT", mix_fn=fn)
            out.append(p)
    return out


def _run(tmp_path, world, systems, **kw):
    streams, truth = world
    paths = _records(tmp_path, world, systems, **{k: v for k, v in kw.items() if k in ("drop", "fold", "k_lo", "k_hi")})
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    recsets = [score.read_record_file(p) for p in paths]
    res = score.run_score(recsets, truth, folds, W_PT, resamples=300, boot_seed=1,
                          **{k: v for k, v in kw.items() if k in ("block_seconds", "primary_variant")})
    return res, recsets, folds


def test_label_equality_with_rmf_labels_label(world):
    from rmf.labels import label

    streams, truth = world
    rng = np.random.default_rng(4)
    sid = "S1@86400"
    ps = truth.streams[sid]
    ks = rng.integers(0, len(ps.logc), size=200)
    for d, h in [(0, 1), (1, 5), (1, 21)]:
        for eb in (None, int(ps.available[800])):
            y, ok = truth.labels_f64(sid, ks, d, h, eb)
            for k, yy, oo in zip(ks, y, ok):
                ref_y, ref_ok, _ = label(ps, int(k), d, h, truth.label_cfg, exit_before_ns=eb)
                assert oo == ref_ok
                if ref_ok:
                    assert yy == pytest.approx(ref_y, abs=1e-12)


def test_resolve_uses_last_target_event_time_and_own_vol(world):
    streams, truth = world
    sid = "S0@86400"
    st = streams[sid]
    k = np.array([700, 710])
    y, vol, ok = truth.resolve(np.array([sid, sid], dtype=object), st["close_time"][k], np.array([1, 1]),
                               np.array([5, 1]))
    assert ok.all()
    assert y[0] == pytest.approx(st["logc"][706] - st["logc"][701])
    assert y[1] == pytest.approx(st["logc"][712] - st["logc"][711])
    np.testing.assert_allclose(vol, score.ewma_vol(st["logc"])[k])
    # a last_event that is not a bar of the stream is invalid
    _, _, ok2 = truth.resolve(np.array([sid], dtype=object), st["close_time"][[700]] + 1, np.array([1]), np.array([1]))
    assert not ok2[0]


def test_decision_table_planted_effect_and_balanced_weights(tmp_path, world):
    res, recsets, folds = _run(tmp_path, world, {"B-self": _mix_self, "B-rel": _mix_rel, "B-placebo": _mix_plc})
    row = [r for r in res.decision if r["family"] == "B" and r["variant"] == "ens"][0]
    assert row["L_rel"] < row["L_self"] and row["delta_self"] > 0 and row["delta_self_lo"] > 0
    assert row["S"] == pytest.approx(1 - row["L_rel"] / row["L_self"])
    assert row["delta_placebo"] > 0                # placebo carries no information, rel is "informed"
    assert 0 < row["p_self"] <= 0.05 and row["p_self_holm"] >= row["p_self"]
    assert row["n_folds"] == 1 and row["folds_self_pos"] == 1
    # balanced weights: L = sum w * mean(scrps by cell) / sum w  (weights 1 and 3), independent recomputation
    sc = res.scored[("B-self", "ens")]
    per = {}
    for dd, hh in DHS:
        sel = (sc.d == dd) & (sc.h == hh)
        per[(dd, hh)] = float(np.mean(sc.m["scrps"][sel]))
    expect = (1 * per[(1, 1)] + 3 * per[(1, 5)]) / 4
    ml = [r for r in res.metrics if r["system"] == "B-self" and r["variant"] == "ens" and r["d"] == "ALL"]
    assert ml[0]["scrps"] == pytest.approx(expect, rel=1e-12)
    # the decision row uses the common record set of the family (identical here: all three share every key)
    assert row["L_self"] == pytest.approx(expect, rel=1e-12)


def test_null_pair_has_zero_delta_and_interval_contains_zero(tmp_path, world):
    res, _, _ = _run(tmp_path, world, {"C-self": _mix_self, "C-rel": _mix_self, "C-placebo": _mix_self})
    row = [r for r in res.decision if r["family"] == "C" and r["variant"] == "ens"][0]
    assert row["delta_self"] == pytest.approx(0.0, abs=1e-15)
    assert row["delta_self_lo"] <= 0.0 <= row["delta_self_hi"]


def test_common_record_join_uses_intersection(tmp_path, world):
    res, recsets, folds = _run(tmp_path, world, {"B-self": _mix_self, "B-rel": _mix_rel}, drop={"B-rel": 0.2})
    n_self = len(res.scored[("B-self", "ens")].key)
    n_rel = len(res.scored[("B-rel", "ens")].key)
    assert n_rel < n_self
    pair = [r for r in res.paired if r["pair"] == "B:self-rel" and r["variant"] == "ens" and r["level"] == "dev_mean"][0]
    sa, sb = res.scored[("B-self", "ens")], res.scored[("B-rel", "ens")]
    keys = np.intersect1d(sa.key, sb.key)
    assert pair["n_records"] == keys.size and keys.size <= n_rel
    ia, ib = np.searchsorted(sa.key, keys), np.searchsorted(sb.key, keys)
    per_a = {(d, h): float(np.mean(sa.m["scrps"][ia][(sa.d[ia] == d) & (sa.h[ia] == h)])) for d, h in DHS}
    assert pair["L_a"] == pytest.approx((per_a[(1, 1)] + 3 * per_a[(1, 5)]) / 4, rel=1e-12)


def test_refuses_records_outside_the_fold_evaluation_window(tmp_path, world):
    streams, truth = world
    rows = anchors_for(streams, K_HI - 5, K_HI + 5, [(1, 1)])           # crosses the window end
    p = tmp_path / "late.parquet"
    write_records(p, truth, rows, streams, system="B-self", variant="s11", seed=11, fold="F1", panel="PT",
                  mix_fn=_mix_self)
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    rs = score.read_record_file(p)
    with pytest.raises(score.OutsideEvaluationWindow):
        score.check_windows(rs, folds)
    with pytest.raises(score.OutsideEvaluationWindow):
        score.run_score([rs], truth, folds, W_PT, resamples=10)
    # unknown fold and sealed fold are refused as well
    p2 = tmp_path / "unk.parquet"
    write_records(p2, truth, anchors_for(streams, 700, 705, [(1, 1)]), streams, system="B-self", variant="s11",
                  seed=11, fold="F9", panel="PT", mix_fn=_mix_self)
    with pytest.raises(score.OutsideEvaluationWindow):
        score.check_windows(score.read_record_file(p2), folds)
    sealed = tmp_path / "sealed.json"
    sealed.write_text(json.dumps({"folds": {"FS": {"evaluation_start": int(folds["F1"].eval_start),
                                                   "evaluation_end": int(folds["F1"].eval_end)}}}))
    sf = score.load_folds(sealed)
    assert sf["FS"].sealed
    p3 = tmp_path / "fs.parquet"
    write_records(p3, truth, anchors_for(streams, 700, 705, [(1, 1)]), streams, system="B-self", variant="s11",
                  seed=11, fold="FS", panel="PT", mix_fn=_mix_self)
    with pytest.raises(score.OutsideEvaluationWindow):
        score.check_windows(score.read_record_file(p3), sf)
    score.check_windows(score.read_record_file(p3), sf, allow_sealed=True)


def test_labels_must_mature_inside_the_window(tmp_path, world):
    res, recsets, folds = _run(tmp_path, world, {"B-self": _mix_self})
    sc = res.scored[("B-self", "ens")]
    eval_end = folds["F1"].eval_end
    h5 = sc.h == 5
    # scored h=5 anchors have their exit bar (k+1+5) available before eval_end
    assert (sc.asof[h5] + 6 * DAY * NS < eval_end).all()
    ctx = [r for r in res.context_trace if r["system"] == "B-self" and r["variant"] == "ens"][0]
    assert ctx["n_label_invalid"] > 0 and ctx["n_scored"] + ctx["n_label_invalid"] == ctx["n_total"]


def test_weights_within_tolerance_renormalised_and_outside_rejected(tmp_path, world):
    streams, truth = world

    def mix_bad(sid, k, d, h, denom, y):
        if k % 7 == 0:
            return [0.5, 0.5], [0.0, 0.0], [denom, denom]
        if k % 7 == 1:
            return [0.5 + 3e-6, 0.5], [0.0, 0.0], [denom, denom]     # within 1e-5: renormalised
        return [0.5, 0.4], [0.0, 0.0], [denom, denom]                # sums to 0.9: rejected

    rows = anchors_for(streams, 700, 740, [(1, 1)])
    p = tmp_path / "w.parquet"
    write_records(p, truth, rows, streams, system="B-self", variant="s11", seed=11, fold="F1", panel="PT", mix_fn=mix_bad)
    rs = score.read_record_file(p)
    n_rej = sum(1 for (_, k, _, _) in rows if k % 7 >= 2)
    assert rs.n_rejected_weights == n_rej
    ok = rs.status == "OK"
    np.testing.assert_allclose(rs.weights[ok].sum(axis=1), 1.0, atol=1e-15)


def test_context_trace_columns_are_read(tmp_path, world):
    streams, truth = world
    rows = anchors_for(streams, 700, 710, [(1, 1)])
    p = tmp_path / "x.parquet"
    write_records(p, truth, rows, streams, system="B-rel", variant="s11", seed=11, fold="F1", panel="PT",
                  mix_fn=_mix_self)
    rs = score.read_record_file(p)
    assert set(rs.selection_method) == {"full_scan"} and rs.n_pooled.min() == 2


def test_n1_records_use_training_labels_only_and_same_keys(tmp_path, world):
    streams, truth = world
    rows = anchors_for(streams, K_LO, K_LO + 60, [(1, 1), (1, 5)])
    p = tmp_path / "tmpl.parquet"
    write_records(p, truth, rows, streams, system="B-self", variant="ens", seed=-1, fold="F1", panel="PT",
                  mix_fn=_mix_self)
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    out = tmp_path / "n1.parquet"
    score.write_baseline(p, truth, out, kind="N1", folds=folds, fold="F1")
    a, b = score.read_record_file(p), score.read_record_file(out)
    assert b.system == "N1" and b.n == a.n
    np.testing.assert_array_equal(a.asof, b.asof)
    assert b.weights.shape[1] == 3 and np.allclose(b.weights.sum(axis=1), 1.0)
    # N1 must not depend on data from the selection period or later: perturb prices after selection_start
    streams2 = {k: dict(v, logc=v["logc"].copy()) for k, v in streams.items()}
    cut = int(np.searchsorted(streams["S0@86400"]["available"], folds["F1"].selection_start))
    for v in streams2.values():
        v["logc"][cut + 1:] += np.random.default_rng(0).standard_normal(len(v["logc"]) - cut - 1) * 0.5
    truth2 = make_truth(streams2)
    out2 = tmp_path / "n1b.parquet"
    # scale is vol-based (vol at asof is recomputed from the perturbed prices): compare the fitted mixtures only
    score.write_baseline(p, truth2, out2, kind="N1", folds=folds, fold="F1")
    c = score.read_record_file(out2)
    sa = b.scale / (b.scale[:, :1])
    sc_ = c.scale / (c.scale[:, :1])
    np.testing.assert_allclose(sa, sc_, rtol=1e-12)
    np.testing.assert_allclose(b.weights, c.weights, rtol=0, atol=0)


# ------------------------------------------------------------------------------------------------
# end-to-end on a synthetic Store: grid (2 seeds, 1 fold) -> score.py CLI -> REPORT.md
# ------------------------------------------------------------------------------------------------
def _tiny_overrides():
    return {
        "data.lookback": 16, "data.context_lookback": 16, "data.pair_window": 32, "data.min_observed": 8,
        "data.horizon_max": 5, "data.eval_dh": [[1, 1], [1, 3], [0, 1]], "data.batch": 16, "data.horizons_per_step": 2,
        "data.placebo.shift_min_bars": 5, "data.placebo.shift_max_bars": 40, "label.span_slack_seconds": 0.0,
        "net.d_model": 16, "net.heads": 2, "net.layers": 1, "net.r_latent": 4, "net.k_attend": 3, "net.mixture_k": 3,
        "train.max_epochs": 1, "train.patience": 3, "train.warmup_steps": 5, "train.deterministic": True,
    }


@pytest.fixture(scope="module")
def tiny_world(tmp_path_factory):
    from test_trainer import build_store

    d, store = build_store(tmp_path_factory, name="gridsyn", n_streams=4, n_bars=360, seed=3)
    root = Path(tmp_path_factory.mktemp("gridroot"))
    folds = root / "folds.json"
    iso = lambda s: s  # noqa: E731
    folds.write_text(json.dumps({"panel": "P-TEST", "folds": {
        "F1": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-08-01T00:00:00+00:00",
               "selection_end": "2015-10-01T00:00:00+00:00", "evaluation_start": "2015-10-01T00:00:00+00:00",
               "evaluation_end": "2015-12-10T00:00:00+00:00"},
        "FS": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-09-01T00:00:00+00:00",
               "selection_end": "2015-11-01T00:00:00+00:00", "evaluation_start": "2015-11-01T00:00:00+00:00",
               "evaluation_end": "2015-12-20T00:00:00+00:00"}}}))
    weights = root / "protocol_weights.json"
    weights.write_text(json.dumps({"version": "protocol_weights_v1", "cells": {"P-TEST": {"1,1": 1.0, "1,3": 1.0}}}))
    return d, folds, weights, root


@pytest.fixture(scope="module")
def tiny_grid(tiny_world):
    grid = load_script("grid")
    d, folds_path, weights_path, root = tiny_world
    folds = score.load_folds(folds_path)
    t0 = __import__("time").time()
    summary = grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=folds,
                            fold_names=["F1"], seeds=(11, 23), systems=("B-self", "B-rel", "B-placebo"),
                            out_dir=root / "runs", results_dir=root / "results", device="cpu",
                            overrides=_tiny_overrides(), skip_existing=False, trials_path=root / "trials.jsonl",
                            weights=str(weights_path), seal="2015-12-10T00:00:00+00:00", panel_tag="tiny")
    return grid, summary, time_since(t0), root


def time_since(t0):
    import time

    return time.time() - t0


def test_grid_runs_all_cells_and_writes_seed_and_ensemble_records(tiny_world, tiny_grid):
    grid, summary, secs, root = tiny_grid
    assert summary["failures"] == [], summary["failures"]
    assert len(summary["cells"]) == 6                                   # 3 systems x 2 seeds
    rec = sorted(p.name for p in (root / "results" / "records").glob("*.parquet"))
    for s in ("B-self", "B-rel", "B-placebo"):
        for v in ("s11", "s23", "ens"):
            assert f"tiny__F1__{s}__{v}.parquet" in rec
    assert "tiny__F1__N1__det.parquet" in rec and "tiny__F1__N0__det.parquet" in rec
    sj = json.loads((root / "results" / "grid_summary.json").read_text())
    assert sj["weights_version"] == "protocol_weights_v1" and "finished" in sj
    assert (root / "results" / "grid_summary.md").exists()
    # every record is inside the evaluation window and only uses the fold's evaluation window
    folds = score.load_folds(tiny_world[1])
    for p in (root / "results" / "records").glob("*.parquet"):
        rs = score.read_record_file(p)
        score.check_windows(rs, folds)
    trials = [json.loads(x) for x in (root / "trials.jsonl").read_text().splitlines()]
    assert len(trials) == 6 and {t["system"] for t in trials} == {"B-self", "B-rel", "B-placebo"}
    assert all(t["fold"] == "F1" and t["kind"] == "train" for t in trials)
    # the training config never contains the evaluation window
    cfgj = json.loads((root / "runs" / "tiny" / "F1" / "B-rel" / "s11" / "config.json").read_text())
    assert "test_start" not in cfgj["split"] and cfgj["split"]["validation_end"].startswith("2015-10-01")


def test_grid_skip_existing_reuses_runs_and_refuses_sealed_folds(tiny_world, tiny_grid):
    grid, summary, secs, root = tiny_grid
    d, folds_path, weights_path, _ = tiny_world
    folds = score.load_folds(folds_path)
    again = grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=folds,
                          fold_names=["F1"], seeds=(11, 23), systems=("B-self", "B-rel", "B-placebo"),
                          out_dir=root / "runs", results_dir=root / "results", device="cpu", overrides=_tiny_overrides(),
                          skip_existing=True, trials_path=root / "trials.jsonl", weights=str(weights_path),
                          seal="2015-12-10T00:00:00+00:00", panel_tag="tiny")
    assert again["failures"] == [] and len(again["cells"]) == 6
    assert len((root / "trials.jsonl").read_text().splitlines()) == 6        # nothing was retrained
    with pytest.raises(grid.GridRefusal):                                    # sealed fold name / manifest flag
        grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=folds, fold_names=["FS"],
                      out_dir=root / "runs2", results_dir=root / "results2", device="cpu", overrides=_tiny_overrides(),
                      weights=str(weights_path))
    with pytest.raises(grid.GridRefusal):                                    # evaluation end after the seal
        grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=folds, fold_names=["F1"],
                      out_dir=root / "runs3", results_dir=root / "results3", device="cpu", overrides=_tiny_overrides(),
                      weights=str(weights_path), seal="2015-11-01T00:00:00+00:00")
    # an existing run is never silently overwritten without --skip-existing
    fail = grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=folds,
                         fold_names=["F1"], seeds=(11,), systems=("B-self",), out_dir=root / "runs",
                         results_dir=root / "results4", device="cpu", overrides=_tiny_overrides(),
                         skip_existing=False, weights=str(weights_path), baselines=False, panel_tag="tiny")
    assert len(fail["failures"]) == 1 and "exists" in fail["failures"][0]["error"]


def test_score_cli_end_to_end_report_and_tables(tiny_world, tiny_grid, capsys):
    grid, summary, secs, root = tiny_grid
    d, folds_path, weights_path, _ = tiny_world
    out = root / "score_out"
    score.main(["score", "--store", str(d), "--records", str(root / "results" / "records"), "--folds", str(folds_path),
                "--weights", str(weights_path), "--out", str(out), "--label-slack", "0", "--resamples", "300",
                "--block-seconds", str(10 * DAY)])
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Decision table" in rep and "D_self" in rep and "D_placebo" in rep and "Skill against the reference" in rep
    import pandas as pd

    ml = pd.read_csv(out / "metrics_long.csv")
    pr = pd.read_csv(out / "paired.csv")
    dec = pd.read_csv(out / "decision.csv")
    assert {"B-self", "B-rel", "B-placebo", "N1", "N0"} <= set(ml["system"])
    row = dec[(dec["family"] == "B") & (dec["variant"] == "ens")].iloc[0]
    for c in ("L_self", "L_rel", "L_placebo", "delta_self", "delta_self_lo", "delta_self_hi", "delta_placebo",
              "delta_placebo_lo", "delta_placebo_hi", "S", "S_lo", "S_hi", "p_self_holm", "p_placebo_holm"):
        assert np.isfinite(row[c]), c
    assert row["delta_self"] == pytest.approx(row["L_self"] - row["L_rel"])
    assert row["S"] == pytest.approx(1 - row["L_rel"] / row["L_self"])
    assert {"B:self-rel", "B:placebo-rel"} <= set(pr["pair"])
    assert {"fold", "dev_mean"} == set(pr["level"])
    # skill rows against N1 exist and the report states the context trace
    assert (dec["family"].str.contains(" vs N1")).any() and "n_pooled" in rep
    # outputs are never overwritten
    with pytest.raises(FileExistsError):
        score.main(["score", "--store", str(d), "--records", str(root / "results" / "records"), "--folds",
                    str(folds_path), "--weights", str(weights_path), "--out", str(out), "--label-slack", "0",
                    "--resamples", "50"])


def test_score_cli_refuses_records_of_another_window_before_touching_the_store(tiny_world, tiny_grid, tmp_path):
    grid, summary, secs, root = tiny_grid
    d, folds_path, weights_path, _ = tiny_world
    shifted = tmp_path / "folds_shifted.json"
    obj = json.loads(Path(folds_path).read_text())
    obj["folds"]["F1"]["evaluation_start"] = "2015-10-20T00:00:00+00:00"          # records start 2015-10-01
    shifted.write_text(json.dumps(obj))
    with pytest.raises(score.OutsideEvaluationWindow):
        score.main(["score", "--store", str(tmp_path / "does_not_exist"), "--records",
                    str(root / "results" / "records" / "tiny__F1__B-rel__s11.parquet"), "--folds", str(shifted),
                    "--weights", str(weights_path), "--out", str(tmp_path / "o"), "--label-slack", "0"])
    # a sealed fold (FS) is refused by default as well
    with pytest.raises(score.OutsideEvaluationWindow):
        recs = score.read_record_file(root / "results" / "records" / "tiny__F1__B-rel__s11.parquet")
        recs.fold[:] = "FS"
        score.check_windows(recs, score.load_folds(folds_path))


def test_synthetic_e2e_grid_wall_time_is_recorded(tiny_grid):
    grid, summary, secs, root = tiny_grid
    assert secs > 0 and summary["wall_s"] > 0
    print(f"\nTINY_GRID_WALL_S={summary['wall_s']:.1f} (end-to-end incl. baselines; test fixture {secs:.1f}s)")


def test_holm_family_can_be_given_explicitly(tmp_path, world):
    streams, truth = world
    systems = {"B-self": _mix_self, "B-rel": _mix_rel, "C-self": _mix_self, "C-rel": _mix_rel}
    paths = _records(tmp_path, world, systems)
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    recsets = [score.read_record_file(p) for p in paths]
    res0 = score.run_score(recsets, truth, folds, W_PT, resamples=400, boot_seed=3)
    res1 = score.run_score(recsets, truth, folds, W_PT, resamples=400, boot_seed=3,
                           holm_groups=[["B:self-rel", "C:self-rel"]])
    def get(res, pair):
        return [r for r in res.paired if r["pair"] == pair and r["variant"] == "ens" and r["level"] == "dev_mean"][0]
    pb, pc = get(res1, "B:self-rel"), get(res1, "C:self-rel")
    expect = score.holm_adjust([pb["p_one_sided"], pc["p_one_sided"]])
    assert pb["p_holm"] == pytest.approx(expect[0]) and pc["p_holm"] == pytest.approx(expect[1])
    # default grouping: each family alone (one comparison -> p_holm == p), explicit grouping adjusts jointly
    assert get(res0, "B:self-rel")["p_holm"] == pytest.approx(get(res0, "B:self-rel")["p_one_sided"])
    assert pb["p_holm"] >= pb["p_one_sided"]


def test_duplicate_record_files_are_an_error_except_for_the_unconditional_references(tmp_path, world):
    streams, truth = world
    rows = anchors_for(streams, 700, 720, [(1, 1)])
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    for p in (a, b):
        write_records(p, truth, rows, streams, system="B-self", variant="ens", seed=-1, fold="F1", panel="PT", mix_fn=_mix_self)
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    with pytest.raises(score.RecordError):
        score.run_score([score.read_record_file(a), score.read_record_file(b)], truth, folds, W_PT, resamples=10)
    n1a, n1b = tmp_path / "n1a.parquet", tmp_path / "n1b.parquet"
    for p in (n1a, n1b):
        write_records(p, truth, rows, streams, system="N1", variant="det", seed=0, fold="F1", panel="PT", mix_fn=_mix_self)
    res = score.run_score([score.read_record_file(a), score.read_record_file(n1a), score.read_record_file(n1b)], truth, folds,
                          W_PT, resamples=10)
    assert any("duplicate N1" in n for n in res.notes)
    assert sum(1 for r in res.context_trace if r["system"] == "N1") == 1


def test_scorer_reproduces_the_trainer_selection_metric_on_the_same_slice(tmp_path_factory):
    """Independent code paths (trainer: z-space torch/numpy on sampler batches; scorer: own vol, labels, record parquet)
    must give the same per-(d,h) sCRPS on the selection slice (calibrated)."""
    from rmf import evaluate as ev
    from rmf import trainer
    from rmf.config import iso_to_ns
    from test_trainer import SPLIT, WEIGHTS, build_store, make_cfg

    d, _ = build_store(tmp_path_factory, name="eqsyn", n_streams=4, n_bars=360, seed=5)
    root = Path(tmp_path_factory.mktemp("eq"))
    cfg = make_cfg(d, epochs=1)
    rep = trainer.train(cfg, root / "run", device="cpu", weights=WEIGHTS)
    sel_s, sel_e = SPLIT["validation_start"], SPLIT["validation_end"]
    out = root / "sel.parquet"
    ev.write_records([root / "run" / "model.rmf"], d, None, start=sel_s, end=sel_e, dh=None, out_parquet=out,
                     system="B-rel", variant="s11", seed=11, fold="SEL", panel="P-TEST", device="cpu")
    fold = score.FoldSpec("SEL", "P-TEST", None, None, None, iso_to_ns(sel_s), iso_to_ns(sel_e))
    rs = score.read_record_file(out)
    truth = score.build_truth(d, cfg, max_available_ns=iso_to_ns(sel_e))
    codec = score.KeyCodec().fit([rs])
    sc = score.score_recordset(rs, truth, codec, {"SEL": fold})
    for key, v in rep["selection"]["per_dh_calibrated"].items():
        dd, hh = (int(x) for x in key.split(","))
        m = (sc.d == dd) & (sc.h == hh)
        assert float(np.mean(sc.m["scrps"][m])) == pytest.approx(v, rel=2e-4), key
        assert int(m.sum()) == rep["selection"]["counts"][key]


def test_manifest_and_universe_loaders_accept_the_layouts_they_document(tmp_path):
    grid = load_script("grid")
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"panel": "P", "folds": {"F1": {"train": ["2011-01-01", "2019-01-01"],
                                                            "selection": ["2019-01-01", "2020-01-01"],
                                                            "evaluation": ["2020-01-01", "2022-01-01"]},
                                                     "FS": {"train_start": "2011-01-01", "selection_start": "2024-01-01",
                                                            "selection_end": "2025-01-01", "evaluation_start": "2025-01-01",
                                                            "evaluation_end": "2026-01-01"}}}))
    f = score.load_folds(a)
    ns = lambda s: int(__import__("pandas").Timestamp(s, tz="UTC").value)  # noqa: E731
    assert (f["F1"].train_start, f["F1"].selection_start, f["F1"].selection_end, f["F1"].eval_start, f["F1"].eval_end) == \
        (ns("2011-01-01"), ns("2019-01-01"), ns("2020-01-01"), ns("2020-01-01"), ns("2022-01-01"))
    assert not f["F1"].sealed and f["FS"].sealed
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"train_start": "2021-01-01", "folds": [
        {"name": "H1", "selection_start": "2023-07-01", "selection_end": "2024-01-01", "evaluation_start": "2024-01-01",
         "evaluation_end": "2024-07-01"}]}))
    assert score.load_folds(b)["H1"].train_start == ns("2021-01-01")
    with pytest.raises(ValueError):                                               # duplicate names across manifests
        score.load_folds([a, a])
    # universes
    assert grid.load_universe({"streams": ["x@1.0", "y@1.0"]}, "P")["context_streams"] == ["x@1.0", "y@1.0"]
    u = grid.load_universe({"panels": {"P": {"target_streams": ["x"], "context_streams": ["x", "y"]}}}, "P")
    assert u["target_streams"] == ["x"] and u["context_streams"] == ["x", "y"]
    assert grid.load_universe({"P": {"streams": ["z"]}}, "P")["target_streams"] == ["z"]
    assert grid.load_universe(None) is None
    # protocol weights layouts
    w1 = ProtocolWeights.load({"version": "protocol_weights_v1", "primary_cells": {"P": [[1, 1], [1, 5]]},
                               "panel_weights": {"P": 1.0}})
    assert w1.weight("P", 1, 1) == pytest.approx(0.5) and w1.weight("P", 0, 1) == 0.0
    w2 = ProtocolWeights.load({"panels": {"P": {"weight": 2.0, "cells": {"d1_h1": 1.0, "d1_h5": 1.0}}}})
    assert w2.weight("P", 1, 5) == pytest.approx(2.0)

@pytest.mark.parametrize("bad",[np.nan,np.inf,-np.inf,-1.])
def test_nonfinite_or_negative_protocol_weight_rejected(bad):
    from rmf.calibration import ProtocolWeights
    with pytest.raises(ValueError,match="weight"):
        ProtocolWeights({("P",1,1):bad})


def test_equal_all_binds_the_expected_grid_and_flags_a_missing_cell(tmp_path, world):
    from rmf.calibration import EqualAllWeights
    streams, truth = world
    paths = _records(tmp_path, world, {"B-self": _mix_self}, variants=("s11",))
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    recsets = [score.read_record_file(p) for p in paths]
    res = score.run_score(recsets, truth, folds, EqualAllWeights(), resamples=10,
                          expected_grid={"PT": [[1, 1], [1, 5], [1, 99]]})
    allrow = [m for m in res.metrics if m["d"] == "ALL"]
    assert allrow and all(not np.isfinite(m["scrps"]) for m in allrow)
    assert any(n.startswith("INCOMPLETE") for n in res.notes)
    res2 = score.run_score(recsets, truth, folds, EqualAllWeights(), resamples=10, expected_grid={"PT": [[1, 1], [1, 5]]})
    assert all(np.isfinite(m["scrps"]) for m in res2.metrics if m["d"] == "ALL")


def test_equal_all_scores_each_of_several_panels(tmp_path, world):
    from rmf.calibration import EqualAllWeights
    streams, truth = world
    paths = _records(tmp_path, world, {"B-self": _mix_self}, variants=("s11",))
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    recsets = [score.read_record_file(p) for p in paths]
    res = score.run_score(recsets, truth, folds, EqualAllWeights(), resamples=10,
                          expected_grid={"PT": [[1, 1], [1, 5]], "OTHER": [[0, 1]]})   # a second bound panel
    assert all(np.isfinite(m["scrps"]) for m in res.metrics if m["d"] == "ALL" and m["panel"] == "PT")


def test_r8_strict_grid_status_under_any_weight_policy(tmp_path, world):
    streams, truth = world
    paths = _records(tmp_path, world, {"B-self": _mix_self}, variants=("s11",))
    folds = score.load_folds(fold_manifest(tmp_path, K_LO, K_HI))
    recsets = [score.read_record_file(p) for p in paths]
    res = score.run_score(recsets, truth, folds, W_PT, resamples=10, expected_grid={"PT": [[1, 1], [1, 5], [1, 99]]},
                          strict_grid=True)
    allrow = [m for m in res.metrics if m["d"] == "ALL" and m["panel"] == "PT"]
    assert allrow and all(m["grid_status"] == "INCOMPLETE" and not np.isfinite(m["scrps"]) for m in allrow)
