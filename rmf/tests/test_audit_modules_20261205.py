"""Opt-in audit modules: tail risk, online sidecar, regime, uncertainty, sizing, term structure,
attribution, generalisation, health, benchmark ledger, trainer keys and the HPO OOM ladder."""
import numpy as np
import pytest
import torch
from scipy import stats

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import tailrisk as TR


def _gauss(n=1, k=2):
    return torch.zeros(n, k), torch.zeros(n, k), torch.ones(n, k)


def test_tailrisk_var_es_fz0_shash_touch():
    lg, mu, sg = _gauss(3)
    v, e = TR.gmm_var_es(lg, mu, sg, alpha=0.05)
    assert torch.allclose(v, torch.full((3,), stats.norm.ppf(0.05), dtype=v.dtype), atol=1e-4)
    es = -stats.norm.pdf(stats.norm.ppf(0.05)) / 0.05
    assert torch.allclose(e, torch.full((3,), es, dtype=e.dtype), atol=1e-3)
    mu2 = torch.zeros(3, 2, requires_grad=True)
    TR.gmm_fz0(lg, mu2, sg, torch.tensor([-2.0, 0.1, 1.0])).sum().backward()
    assert torch.isfinite(mu2.grad).all()
    y = torch.linspace(-3, 3, 7, dtype=torch.float64)
    z = torch.zeros(7, dtype=torch.float64)
    one = torch.ones(7, dtype=torch.float64)
    assert torch.allclose(TR.shash_cdf(y, z, one, z, one), torch.as_tensor(stats.norm.cdf(y.numpy())), atol=1e-8)
    crps = TR.shash_crps(y, z, one, z, one, n=512)
    ref = y * (2 * stats.norm.cdf(y.numpy()) - 1) + 2 * stats.norm.pdf(y.numpy()) - 1 / np.sqrt(np.pi)
    assert np.allclose(crps.numpy(), ref.numpy(), atol=5e-3)
    p = TR.gmm_touch_prob(np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1)), 1.0)
    assert np.allclose(p, 2 * stats.norm.cdf(-1.0), atol=1e-6)
    c = np.array([100, 101, 99, 102, 98.0])
    mae, mfe = TR.mae_mfe(c, c + 0.5, c - 0.5, 2)
    assert np.all(np.asarray(mae)[np.isfinite(mae)] <= 0) and np.all(np.asarray(mfe)[np.isfinite(mfe)] >= 0)


def test_online_sidecar_drift_and_roundtrip():
    from rmf.online_sidecar import CoverageCUSUM, OnlineCalibrationSidecar, PITEProcess, respond
    rng = np.random.default_rng(0)
    e = PITEProcess()
    for u in rng.uniform(size=400):
        e.update(u)
    assert e.e_value() < 20
    e2 = PITEProcess()
    for u in rng.beta(0.4, 0.4, size=400):
        e2.update(u)
    assert e2.e_value() > 100
    assert respond(e2.e_value(), False) == "red" and respond(1.0, False) == "none"
    cus = CoverageCUSUM(0.8)
    assert any(cus.update(u) for u in rng.uniform(0.0, 0.3, size=300) * 0 + 0.97)
    sc = OnlineCalibrationSidecar(target=0.8)
    for t in range(300):
        sc.record(0, 1, float(rng.uniform()), t + 1)
    sc.advance(10_000)
    sc2 = OnlineCalibrationSidecar.from_json(sc.to_json())
    assert sc2.level(0, 1) == pytest.approx(sc.level(0, 1))


def test_regime_uncertainty_sizing():
    from rmf import regime as RG
    from rmf.decision_sizing import best_horizon, size
    from rmf.uncertainty import Hedge, crps_stack, decompose
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(0, 1, 300), rng.normal(0, 5, 300)]
    cp = RG.bocpd(x)
    assert cp.shape == x.shape and cp[300:320].max() > cp[100:280].mean()
    p = RG.regime_probs(np.array([0.1, 0.5, 0.95]), np.array([0.0, 0.0, 0.0]))
    assert np.allclose(p.sum(-1), 1) and p[0].argmax() == 0 and p[2].argmax() == 2
    n = 50
    m1 = (np.ones((n, 1)), np.zeros((n, 1)), np.ones((n, 1)))
    m2 = (np.ones((n, 1)), np.full((n, 1), 1.0), np.ones((n, 1)))
    d = decompose([m1, m2])
    assert np.allclose(d["epistemic_var"], 0.25) and np.allclose(d["aleatoric_var"], 1.0)
    st = crps_stack([m1, m2], np.zeros(n))
    assert st["weights"][0] > 0.9 and st["crps"] <= st["crps_prior"] + 1e-12
    h = Hedge(2)
    w = h.update(np.array([0.0, 1.0]))
    assert w[0] > w[1]
    s = size(np.array([0.02, 0.02]), np.array([0.01, 0.01]), 0.001, np.array([0.6, 0.6]), np.array([0.7, 0.7]),
             epistemic_var=np.array([0.0, 1.0]))
    assert s["action"].tolist() == ["TRADE", "ABSTAIN"]
    idx, _ = best_horizon([1, 3], np.array([[0.0, 0.03]]), np.array([[0.01, 0.02]]), 0.001)
    assert idx.tolist() == [1]


def test_termstruct_attribution_generalization_health_ledger(tmp_path):
    from rmf import benchmark_ledger as BL
    from rmf import generalization as G
    from rmf import health as HL
    from rmf.termstruct_consistency import non_crossing, reconcile_variances, termstruct_penalty
    lg = torch.zeros(1, 2, 1)
    mu = torch.zeros(1, 2, 1)
    sg = torch.tensor([[[2.0], [1.0]]])
    hz = torch.tensor([[1.0, 3.0]])
    valid = torch.ones(1, 2, dtype=torch.bool)
    assert float(termstruct_penalty(lg, mu, sg, hz, valid)) > 0
    assert float(termstruct_penalty(lg, mu, sg.flip(1), hz, valid)) == 0
    assert np.all(np.diff(reconcile_variances([3.0, 1.0, 2.0])) >= 0)
    assert np.all(np.diff(non_crossing([[0.2, 0.1, 0.3]]), axis=-1) >= 0)
    streams = {f"s{i}": ("crypto" if i < 10 else "fx") for i in range(14)}
    lao = G.leave_asset_out(streams)
    assert set(lao["train"]).isdisjoint(lao["test"]) and len(lao["test"]) == 3
    assert len(G.leave_class_out(streams)) == 2
    cs = G.cold_start_scale(2.0, 0, 1.0)
    assert cs["scale"] == pytest.approx(1.0)
    ok = HL.serve([("full", lambda: {"quantiles": np.array([[2.0, 1.0]])}), ("har", lambda: {"sigma": np.array([1.0])})])
    assert ok["status"] == "OK" and ok["level"] == "har"
    bad = HL.serve([("full", lambda: (_ for _ in ()).throw(RuntimeError("x")))])
    assert bad["status"] == "ABSTAIN"
    asof = np.arange(400) * BL.DAY
    rng = np.random.default_rng(2)
    ref = {"scrps": rng.normal(1, 0.1, 400)}
    card = BL.scorecard({"scrps": ref["scrps"] - 0.05}, ref, asof, n_boot=200)
    assert BL.promotion_gate(card)["promote"]
    assert BL.append(tmp_path / "ledger.csv", "v", "b0", card) == 1


def test_attribution_on_tiny_net():
    from rmf.attribution import input_x_gradient

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 2)

        def forward(self, b):
            m = self.lin(b["tgt_x"].mean(1))
            return {"logits": torch.zeros_like(m), "mu": m, "sigma": torch.ones_like(m)}

    att = input_x_gradient(Tiny(), {"tgt_x": torch.randn(4, 5, 3)})
    assert att.shape == (4, 3) and torch.isfinite(att).all()


def test_oom_ladder_config():
    from rmf.hpo import oom_ladder_config
    cfg = {"data": {"batch": 64}, "train": {"accum_steps": 1}}
    c1 = oom_ladder_config(cfg, 1)
    assert c1["data"]["batch"] == 32 and c1["train"]["accum_steps"] == 2 and cfg["data"]["batch"] == 64
    assert oom_ladder_config({"data": {"batch": 1}, "train": {}}, 1) is None


def test_fz0_ic_termstruct_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, train__w_fz0=0.05, train__w_ic=0.1, train__w_termstruct=0.1,
                     train__w_twcrps=0.05)
    rep = trainer.train(cfg, tmp_path / "au", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
