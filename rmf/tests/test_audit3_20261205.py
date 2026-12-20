"""Third audit batch: ASHA pruner, gated promotion, DSR / PBO / CPCV, level-vs-scale drift, trade cost,
weighted union, SAM (library and train.sam_rho), external-signal transforms."""
import numpy as np
import pandas as pd
import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)


def test_asha_pruner_and_stats():
    from rmf.hpo import _make_pruner
    from rmf.stat_tests import cpcv_splits, deflated_sharpe, pbo
    assert type(_make_pruner("asha", None, 2)).__name__ == "SuccessiveHalvingPruner"
    d = deflated_sharpe(0.3, 500, np.random.default_rng(0).normal(0, 0.05, 50))
    assert 0.99 < d["dsr"] <= 1.0
    rng = np.random.default_rng(1)
    assert pbo(rng.normal(size=(400, 10)))["pbo"] > 0.2
    sp = cpcv_splits(120, 6, 2, embargo=5)
    assert len(sp) == 15 and all(set(s["train"]).isdisjoint(s["test"]) for s in sp)


def test_level_scale_drift_and_registry_gate():
    from rmf.online_sidecar import LevelScaleDrift
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    m = LevelScaleDrift()
    assert all(m.update(u) == "none" for u in rng.uniform(size=300))
    kinds = [m.update(norm.cdf(z)) for z in rng.normal(1.0, 1.0, 300)]
    assert "level" in kinds
    m2 = LevelScaleDrift()
    assert "scale" in [m2.update(norm.cdf(z)) for z in rng.normal(0.0, 2.5, 300)]
    from rmf.registry import Registry
    import inspect
    assert "gate" in inspect.signature(Registry.promote).parameters


def test_cost_union_sam_ofi():
    from rmf.adapt_layers import SAM
    from rmf.decision_sizing import trade_cost
    from rmf.external_signals import derive
    from rmf.uncertainty import weighted_union
    assert trade_cost(spread=0.0002, fee=0.0005, slippage=0.001, funding_8h=0.0001, hold_hours=4) == pytest.approx(
        2 * (0.0001 + 0.0005 + 0.001) + 0.00005)
    w, mu, sg = weighted_union([(np.ones((2, 1)), np.zeros((2, 1)), np.ones((2, 1))),
                                (np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)))], [0.25, 0.75])
    assert w.shape == (2, 3) and np.allclose(w.sum(1), 1) and np.allclose(w[:, 0], 0.25)
    lin = torch.nn.Linear(2, 1)
    sam = SAM(lin.parameters(), torch.optim.SGD(lin.parameters(), lr=0.1), rho=0.05)
    w0 = lin.weight.detach().clone()
    x = torch.randn(8, 2)
    lin(x).pow(2).mean().backward()
    sam.first_step()
    lin.zero_grad()
    lin(x).pow(2).mean().backward()
    sam.second_step()
    assert not torch.equal(lin.weight, w0)
    raw = pd.DataFrame({"available_ts": np.arange(5), "bid_size_1": [1.0, 5, 2, 9, 1], "ask_size_1": [1.0, 1, 1, 1, 1],
                        "open_interest_contracts": [10.0, 11, 12, 13, 14], "open_interest": [1.0, 9, 9, 9, 9]})
    assert np.nanmax(np.abs(derive(raw, "book")["ofi"])) < 3
    assert derive(raw, "perp")["oi_dlog"].iloc[1] == pytest.approx(np.log(11 / 10))


def test_sam_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    rep = trainer.train(_train_cfg(mode="self", epochs=1, train__sam_rho=0.05), tmp_path / "sam", device="cpu",
                        weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
