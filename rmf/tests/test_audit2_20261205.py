"""Second audit batch: fast CRPS / SQF, stat tests, adaptation layers, external signals, forecast
extras, deterministic sidecar, config audit, cross-sectional training losses."""
import numpy as np
import pandas as pd
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import dist as D


def test_triu_crps_and_sqf():
    from rmf.fast_crps import gmm_crps_triu, sqf_crps, sqf_from_raw, sqf_gpd_crps, sqf_var_es
    g = torch.Generator().manual_seed(0)
    lg, mu = torch.randn(5, 8, generator=g, dtype=torch.float64), torch.randn(5, 8, generator=g, dtype=torch.float64)
    sg, y = torch.rand(5, 8, generator=g, dtype=torch.float64) + 0.2, torch.randn(5, generator=g, dtype=torch.float64)
    assert torch.allclose(gmm_crps_triu(lg, mu, sg, y), D.gmm_crps(lg, mu, sg, y), atol=1e-10)
    tau = torch.linspace(0, 1, 9, dtype=torch.float64)
    q = sqf_from_raw(torch.randn(3, 9, generator=g, dtype=torch.float64))
    yy = torch.tensor([-1.0, 0.3, 5.0], dtype=torch.float64)
    t = torch.linspace(0, 1, 20001, dtype=torch.float64)
    qt = torch.stack([torch.as_tensor(np.interp(t.numpy(), tau.numpy(), qq.numpy())) for qq in q])
    num = torch.trapezoid(2 * ((yy[:, None] < qt).double() - t) * (qt - yy[:, None]), t, dim=-1)
    assert torch.allclose(sqf_crps(tau, q, yy), num, atol=1e-4)
    v, e = sqf_var_es(tau, q, 0.05)
    assert (e <= v + 1e-12).all()
    body = torch.linspace(0.05, 0.95, 7, dtype=torch.float64)
    one = torch.ones(3, dtype=torch.float64)
    assert torch.isfinite(sqf_gpd_crps(body, sqf_from_raw(torch.randn(3, 7, generator=g, dtype=torch.float64)), yy,
                                       one, 0.2 * one, one, 0.2 * one)).all()


def test_stat_tests():
    from rmf.stat_tests import diebold_mariano, giacomini_white, mmd_linear, model_confidence_set, psi
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 0.2, 2000), rng.normal(1.1, 0.2, 2000)
    assert diebold_mariano(a, b)["p_value"] < 0.01
    assert diebold_mariano(a, a + rng.normal(0, 0.01, 2000))["p_value"] > 0.001
    assert giacomini_white(a, b)["p_value"] < 0.01
    mcs = model_confidence_set(np.c_[a, b, b + 0.2], n_boot=200)
    assert 0 in mcs["included"] and 2 not in mcs["included"]
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02 < psi(rng.normal(size=5000), rng.normal(1, 1, 5000))
    assert mmd_linear(rng.normal(size=(2000, 2)), rng.normal(2, 1, (2000, 2))) > 0.1


def test_adapt_layers():
    from rmf.adapt_layers import FiLM, InducingSetFusion, LoRALinear, RecursiveRidge, RegimeExperts, ewc_penalty
    h = torch.randn(4, 6, 8)
    assert torch.equal(FiLM(3, 8)(h, torch.rand(4, 3)), h)
    assert RegimeExperts(8, 2)(h, torch.softmax(torch.randn(4, 6, 3), -1)).shape == (4, 6, 2)
    m = torch.ones(4, 6, dtype=torch.bool)
    m[0] = False
    out = InducingSetFusion(8)(h, m)
    assert torch.equal(out, h) and torch.isfinite(out).all()
    base = torch.nn.Linear(8, 3)
    lo = LoRALinear(base, 2)
    assert torch.allclose(lo(h), base(h)) and torch.allclose(lo.merged()(h), base(h))
    anchor = {n: p.detach().clone() for n, p in base.named_parameters()}
    fis = {n: torch.ones_like(p) for n, p in base.named_parameters()}
    assert float(ewc_penalty(base, fis, anchor)) == 0.0
    rls = RecursiveRidge(2, ridge=1e-3, lam=1.0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.normal(size=2)
        rls.update(x, x @ np.array([0.5, -1.0]))
    assert np.allclose(rls.beta, [0.5, -1.0], atol=1e-3)


def test_external_signals_asof():
    from rmf.external_signals import NS, align, derive, stack
    raw = pd.DataFrame({"available_ts": np.arange(1, 50) * 3600 * NS, "funding": np.linspace(0, 1e-3, 49),
                        "open_interest": np.linspace(1e6, 2e6, 49), "volume": np.full(49, 1e5)})
    tab = derive(raw, "perp")
    asof = np.array([0, 10 * 3600 * NS, 10 * 3600 * NS - 1, 500 * 3600 * NS])
    a = align(asof, tab, ["funding", "missing"], max_staleness_s=7200)
    assert a["mask"][:, 0].tolist() == [0, 1, 1, 0] and a["mask"][:, 1].sum() == 0
    assert a["value"][1, 0] == tab["funding"].iloc[9] and a["value"][2, 0] == tab["funding"].iloc[8]
    assert stack({"perp": a}).shape == (4, 6)


def test_forecast_extras_and_sidecar_determinism():
    from rmf.forecast_extras import LiveServing, decide, enrich
    from rmf.online_sidecar import OnlineCalibrationSidecar
    ex = enrich([0.5, 0.5], [0.001, -0.001], [0.01, 0.02], cost=0.0005,
                members=[([1.0], [0.0], [0.01]), ([1.0], [0.002], [0.01])])
    assert ex["es_lo"] <= ex["var_lo"] < 0 < ex["var_hi"] <= ex["es_hi"]
    assert 0 < ex["touch_prob"]["3sd"] < ex["touch_prob"]["1sd"] < 1 and ex["uncertainty"]["epistemic_var"] > 0
    assert decide(ex, 0.4, 0.6, cost=0.0005)["action"] in ("TRADE", "HOLD", "ABSTAIN")
    rng = np.random.default_rng(0)
    u = rng.uniform(size=200)
    states = []
    for seed in (0, 1):
        sc = OnlineCalibrationSidecar(seed=seed)
        for i, x in enumerate(u):
            sc.record(0, 3, float(x), i)
        sc.advance(10 ** 6)
        states.append((sc.level(0, 3), sc.cells["0,3"].transport.counts.copy()))
    assert states[0][0] == states[1][0] and np.array_equal(states[0][1], states[1][1])
    live = LiveServing([("full", lambda: {"weights": [1.0], "loc": [0.0], "scale": [0.01]})], bar_seconds=3600)
    r = live.predict(0, 1)
    assert r["status"] == "OK" and "extra" in r["forecast"]
    live.observe(0, 1, r["forecast"], 0.0, 5)
    assert live.advance(10) == {"0,1": "none"}


def test_config_audit_runs():
    from rmf.config_audit import audit
    a = audit()
    assert a["n_keys"] > 100 and "train.w_listnet" not in a["dead"]
    assert a["dead"] == [], a["dead"]                       # an unread key is either removed or declared reserved
    from rmf import config as C
    assert set(a["reserved"]) <= set(C.RESERVED_UNREAD_KEYS) and set(C.RESERVED_UNREAD_KEYS) <= set(C.SCHEMA)


def test_cross_section_losses_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, train__w_ic=0.1, train__ic_cross_section=True, train__w_listnet=0.1,
                     train__w_cost_brier=0.1, train__cost_bps=5.0)
    rep = trainer.train(cfg, tmp_path / "cs", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
