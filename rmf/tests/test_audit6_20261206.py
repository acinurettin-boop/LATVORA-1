"""Sixth audit batch: the 1.23.0 wiring finished on real paths.

1. gradient proof on a ``head_scale="unit"`` Full Hybrid network: w_termstruct (through scale_mult), w_sqf, w_fz0,
   ic_cross_section and w_listnet reach the trainable weights during a real trainer step;
2. train.selection_forward_blocks=3 + calibration.fit_rows="dense": no calibration row is anchored at / labelled after
   the forward-block cut (``hooks["calibration_rows"]``);
3. a real conformal (PIT-pool) artifact served through ``api.predict(serving=...)``: the five health checks, automatic
   latency_ms, the sidecar's online quantiles;
4. cohort fusion: a target's forecast does not depend on which other targets share the request; ExternalBranch: an
   all-zero mask is exactly no shift after two optimizer steps;
5. hpo.workers=2 on journal storage (spawned processes, one study, every trial recorded once).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

UNIT_HYBRID = dict(net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled", net__drift_mode="zero",
                   net__mixture_k=4, net__cross_channel=False, net__scale_pool_stats=["mean"])


def _grad_sum(t, wrt) -> float:
    if not (torch.is_tensor(t) and t.requires_grad):
        return 0.0
    g = torch.autograd.grad(t.sum(), wrt, retain_graph=True, allow_unused=True)
    return float(sum(x.abs().sum() for x in g if x is not None))


def test_unit_head_losses_reach_the_weights(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import fast_crps, tailrisk, termstruct_consistency, trainer
    from rmf.models.net import Net
    store, _ = v2_store
    nets = []
    fwd = Net.forward

    def forward(self, *a, **kw):
        if not nets or nets[-1] is not self:
            nets.append(self)
        return fwd(self, *a, **kw)
    monkeypatch.setattr(Net, "forward", forward)
    seen = {k: [] for k in ("termstruct", "termstruct_scale", "sqf", "fz0", "ic", "listnet")}

    def spy(mod, name, key, scale_arg=None, **force):
        f = getattr(mod, name)

        def wrapped(*a, **kw):
            out = f(*a, **{**kw, **force})
            if torch.is_grad_enabled() and nets:
                wrt = [p for p in nets[-1].parameters() if p.requires_grad]
                seen[key].append(_grad_sum(out, wrt))
                if scale_arg is not None:            # d term / d scale (scale = detached base * scale_mult)
                    seen[key + "_scale"].append(_grad_sum(out, [a[scale_arg]]))
            return out
        monkeypatch.setattr(mod, name, wrapped)
    # the hinge is 0 on a term structure that already rises with h: eta=8 makes every same-delay pair a violation, so
    # the gradient path (variance * scale^2, scale = detached base * scale_mult) is exercised
    spy(termstruct_consistency, "termstruct_penalty", "termstruct", scale_arg=5, eta=8.0)
    spy(fast_crps, "sqf_gpd_crps", "sqf")
    spy(tailrisk, "gmm_fz0", "fz0")
    spy(trainer, "_ic_term", "ic")
    spy(trainer, "_listnet", "listnet")
    cfg = _train_cfg(mode="relational", epochs=1, **UNIT_HYBRID, net__sqf_knots=9, train__w_sqf=0.5,
                     train__w_termstruct=1.0, train__w_fz0=0.1, train__w_ic=0.1, train__ic_cross_section=True,
                     train__w_listnet=0.1)
    rep = trainer.train(cfg, tmp_path / "g", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
    for k, v in seen.items():
        assert v and max(v) > 0.0, (k, v[:5])


@pytest.fixture(scope="module")
def forward_conformal(v2_store, tmp_path_factory):
    """One self network: 3 selection blocks (the last one forward), dense conformal calibration rows."""
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    out = tmp_path_factory.mktemp("fwd_conformal")
    got = {"rows": None, "cuts": []}
    sel = trainer._selection_score

    def selection_score(r, *a, **kw):
        if kw.get("exit_before_ns") is not None and kw.get("items") is not None:     # the forward block's scoring
            got["cuts"].append(int(np.min(kw["items"].asof)))
        return sel(r, *a, **kw)
    mp = pytest.MonkeyPatch()
    mp.setattr(trainer, "_selection_score", selection_score)
    try:
        cfg = _train_cfg(mode="self", epochs=1, train__selection_forward_blocks=3, calibration__fit_rows="dense",
                         calibration__method="conformal_quantile", calibration__conformal_min_rows=30,
                         calibration__conformal_shape="smooth_probit")
        rep = trainer.train(cfg, out, device="cpu", weights=V2_WEIGHTS, store=store,
                            hooks={"calibration_rows": lambda rows: got.__setitem__("rows", rows)})
    finally:
        mp.undo()
    return {"rep": rep, "out": out, "store": store, **got}


def test_forward_block_never_reaches_epoch_selection_or_calibration(forward_conformal):
    rows, rep = forward_conformal["rows"], forward_conformal["rep"]
    assert rep["selection"]["forward_rows"] > 0 and len(forward_conformal["cuts"]) == 1
    cut = forward_conformal["cuts"][0]
    assert rows is not None and len(rows["asof"]) > 0
    assert int(np.max(rows["asof"])) < cut                       # no anchor in the forward block
    assert rows.get("label_avail") is not None                   # conformal: the label exit times are attached
    assert int(np.max(rows["label_avail"])) < cut                # no label that exits at/after the cut


def test_conformal_forecast_is_served_with_health_latency_and_sidecar(forward_conformal):
    from rmf import api
    from rmf.artifact import load_artifact
    from rmf.forecast_extras import HEALTH_CHECKS
    from rmf.online_sidecar import OnlineCalibrationSidecar
    from test_latvora_v2 import DAY, DAY_NS
    path = forward_conformal["out"] / "model.rmf"
    art = load_artifact(path)
    assert art.calibration["method"] == "conformal_quantile"
    store = forward_conformal["store"]
    sids = list(store.streams)[:2]
    asof = int(min(store.data(s).available.max() for s in sids)) + DAY_NS // 2
    side = OnlineCalibrationSidecar()
    dh = [(0, 1), (0, 3), (1, 1)]
    t = 0
    for u in np.r_[np.full(40, 0.97), np.full(40, 0.03)]:      # a miscalibrated stretch: the transport moves
        t += 1
        for d, h in dh:
            side.record(d, h, float(u), t)
    side.advance(t + 1)
    preds = api.predict(path, store, sids, None, asof=asof, queries=[{"d": d, "h": h} for d, h in dh], device="cpu",
                        serving={"sidecar": side, "bar_seconds": DAY, "apply_online": True, "max_staleness_s": 30 * DAY})
    served = [p for p in preds if p.numbers is not None]
    pooled = [p for p in served if p.forecast.pit_pool is not None]
    assert served and pooled, [p.extra_warnings for p in served]                  # conformal PIT-pool laws are served
    for p in served:
        s = p.numbers["serving"]
        assert s["checks"] == list(HEALTH_CHECKS) and len(HEALTH_CHECKS) == 5
        assert s["healthy"], s["failed"]
        assert s["latency_ms"] is not None and s["latency_ms"] > 0                    # measured by predict itself
        assert s["staleness_s"] is not None and s["staleness_s"] >= 0
        oq = s["online_quantiles"]
        assert oq["raw_levels"] != oq["levels"] and np.all(np.diff(oq["log_return"]) > 0)
        assert s["drift_status"] in ("none", "yellow", "red") and 0 < s["online_level"] < 1


def test_cohort_fusion_is_request_invariant_and_external_mask_is_exact(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import api, trainer
    from rmf.models.regime_head import CohortFusion, ExternalBranch
    calls = []
    cf = CohortFusion.forward
    monkeypatch.setattr(CohortFusion, "forward", lambda self, *a, **kw: (calls.append(1), cf(self, *a, **kw))[1])
    from test_latvora_v2 import DAY_NS
    store, _ = v2_store
    from test_latvora_v2 import PILOT_V2
    # a relational network whose context paths read the peers (the release REL shape reads them through the market
    # term only: no context path runs, so cohort fusion stays off there by construction)
    cfg = _train_cfg(mode="relational", shape=PILOT_V2, epochs=1, net__regime_head=True, net__cohort_fusion=True)
    trainer.train(cfg, tmp_path / "c", device="cpu", weights=V2_WEIGHTS, store=store)
    assert calls                                                 # the peers reach the fusion while training
    path = tmp_path / "c" / "model.rmf"
    sids = list(store.streams)
    asof = int(min(store.data(s).available.max() for s in sids)) + DAY_NS // 2
    q = [{"d": 0, "h": 1}, {"d": 0, "h": 3}]
    one = api.predict(path, store, sids[:1], None, asof=asof, queries=q, device="cpu")
    n_train = len(calls)
    two = api.predict(path, store, sids[:2], None, asof=asof, queries=q, device="cpu")
    assert len(calls) > n_train                                  # ... and while forecasting
    a = [p for p in one if p.forecast.target_stream == sids[0]]
    b = [p for p in two if p.forecast.target_stream == sids[0]]
    assert len(a) == len(b) == len(q)
    for x, y in zip(a, b):
        assert x.forecast.weights is not None
        np.testing.assert_array_equal(np.asarray(x.forecast.loc), np.asarray(y.forecast.loc))
        np.testing.assert_array_equal(np.asarray(x.forecast.scale), np.asarray(y.forecast.scale))

    torch.manual_seed(0)
    br = ExternalBranch(9)
    opt = torch.optim.Adam(br.parameters(), lr=0.05)
    mu, sg = torch.randn(16, 3), torch.rand(16, 3) + 0.5
    ext = torch.randn(16, 9)
    ext[:, 3:6] = 1.0
    for _ in range(2):
        m2, s2 = br(ext, mu, sg)
        loss = (m2 - 1.0).pow(2).mean() + (s2 - 2.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(br.out.weight.abs().sum()) > 0                  # the branch did learn
    m2, s2 = br(ext, mu, sg)
    assert not torch.equal(m2, mu)
    off = torch.randn(16, 9)
    off[:, 3:6] = 0.0                                            # every channel missing
    m0, s0 = br(off, mu, sg)
    assert torch.equal(m0, mu) and torch.equal(s0, sg)


def _mp_train(cfg, out_dir, *, device, resume=False, meta=None, weights=None, hooks=None):
    """Picklable stand-in for trainer.train (the spawned hpo workers import it from this module)."""
    from rmf.config import config_hash, iso_to_ns
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = float(abs(np.log10(cfg["train"]["lr"]) + 3.0))
    hooks["epoch_end"](1, {"epoch": 1, "selection_score": s})
    rep = {"config_hash": config_hash(cfg), "data_version": "fake", "model_id": "fake", "n_params": 1000,
           "peak_vram_bytes": None, "peak_ram_bytes": None, "best_epoch": 1, "epochs_run": 1,
           "history": [{"epoch": 1, "selection_score": s}], "timings": {"wall_s": 0.01},
           "selection": {"raw_score": s, "calibrated_score": s, "per_dh_calibrated": {"1,1": s}},
           "anchors": {"selection": 50, "max_available_loaded": iso_to_ns(cfg["split"]["validation_end"]) - 1}}
    (out / "training.json").write_text(json.dumps(rep), encoding="utf-8")
    return rep


def test_hpo_journal_runs_two_worker_processes(tmp_path):
    from test_hpo import _save_store, make_cfg, study
    from rmf.synthetic import make_synthetic_bars
    bars, inst = make_synthetic_bars("leadlag", 3, 300, 86400.0, 1)
    store_dir = _save_store(bars, inst, tmp_path / "store")
    cfg = make_cfg(store_dir, {"train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}},
                   storage="journal", workers=2)
    out = tmp_path / "study"
    study(cfg, out, n_trials=6, train_fn=_mp_train)
    recs = sorted(int(json.loads(p.read_text(encoding="utf-8"))["trial"]) for p in out.glob("trial_*/trial.json"))
    assert recs == list(range(6))                                # every trial once, numbers without gaps
    meta = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert meta["runs"][-1]["workers"] == 2 and meta["runs"][-1]["trials_after"] == 6
    assert (out / "leaderboard.parquet").exists()


def test_stat_tests_and_registry_gate(tmp_path):
    from rmf.registry import Registry
    from rmf.stat_tests import cpcv_splits, giacomini_white, psi
    sp = cpcv_splits(120, 6, 1, embargo=3, purge=4)
    for s in sp:
        lo, hi = int(s["test"].min()), int(s["test"].max())
        tr = set(s["train"].tolist())
        assert not tr & set(range(max(0, lo - 4), lo)) and not tr & set(range(hi + 1, min(120, hi + 4)))
    rng = np.random.default_rng(0)
    e = rng.normal(size=600)
    d = e + np.r_[0.0, 0.0, e[:-2]]                                # MA(2) loss differential, mean zero
    assert giacomini_white(d, np.zeros(600), h=3)["p_value"] > 0.01
    assert psi(np.ones(100), np.ones(50)) == pytest.approx(0.0, abs=1e-9) and psi(np.ones(100), np.zeros(50)) > 1
    with pytest.raises(ValueError, match="requires a benchmark gate"):
        Registry(tmp_path / "reg", require_gate=True).promote("m", "me", "r")


def test_recursive_readout_matches_the_ridge_on_a_stationary_signal():
    from rmf import loc_readout as LR
    from rmf.update import UpdateError, update_options
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 3))
    r = X @ np.array([0.3, -0.2, 0.0]) + rng.normal(scale=0.5, size=3000)
    b_rls = LR._recursive_fit(X, r, np.arange(3000, dtype=np.int64), 1e-3)
    b_ridge = next(LR._ridge_candidates(X, r, (1e-3,)))[1]
    assert np.allclose(b_rls, b_ridge, atol=0.06) and abs(b_rls[0] - 0.3) < 0.06
    assert update_options({"readout": "recursive"})["readout"] == "recursive"
    with pytest.raises(UpdateError):
        update_options({"readout": "lasso"})
