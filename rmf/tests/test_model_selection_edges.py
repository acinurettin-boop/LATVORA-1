"""Causal selection, serving invariants and auxiliary branch bounds."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import hpo, trainer, config
from rmf.models.net import Net
from rmf.store import Store
from test_store import synth_store
from test_hpo_dense import store, base_cfg, HIDDEN_SPACE, ORDER, constructed_train, study, F1, F2, WEIGHTS




def test_lossless_fold_boundaries_and_empty_calendar_blocks():
    for ns in (-1, 1_700_000_000_000_000_001, 1_700_000_000_000_000_000):
        assert config.iso_to_ns(hpo._iso_ns(ns)) == ns


def test_unscored_day_adds_no_evidence_to_standard_error():
    table = dict(row_sha256="same", days=[20,21], weights=[1.], cells=[[1,1]], n=[[1],[0]], sum=[[.5],[0.]], rows=1)
    stat = hpo.paired_tables(table, table, 21)
    assert stat["comparable"] and stat["clusters"] == 1 and stat["se"] is None


def test_rerank_rechecks_coverage_on_new_seeds(store, tmp_path):
    cfg = base_cfg(store, HIDDEN_SPACE)
    fn = constructed_train([])
    def measure(*args, **kwargs):
        report = fn(*args, **kwargs)
        report["selection"]["coverage_err"] = .2 if kwargs["meta"]["kind"] == "rerank_clean" else .01
        return report
    opts = dict(n_trials=4, seeds=[11], train_fn=measure, constraints={"max_coverage_err":.05},
                enqueue=[{"net.scale_hidden": h} for h in ORDER])
    out = tmp_path/"search"
    study(cfg,out,**opts)
    with pytest.raises(hpo.HPOError, match="no clean re-run is feasible"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], folds=[F1,F2], weights=WEIGHTS, **opts)


def test_store_rejects_premature_or_lossy_publication_times():
    bars, _, meta, _ = synth_store(1, 20)
    bad = bars.copy()
    bad.loc[bad.index[-1], "available_at"] = int(bad.bar_close.iloc[-1]) - 1
    with pytest.raises(ValueError, match="bar_close"):
        Store.build(bad, meta, name="bad")
    with pytest.raises(ValueError, match="int64"):
        Store.build(bars.astype({"available_at":float}), meta, name="bad")


def test_unpublished_series_not_counted_as_trained():
    streams = {k:SimpleNamespace(available=np.arange(n)) for k,n in [("a@86400",3),("b@86400",0)]}
    prep = SimpleNamespace(streams=streams, meta=SimpleNamespace(economic_id=lambda key:key))
    panel = SimpleNamespace(target_streams=list(streams), context_streams=[])
    assert trainer._fitted_economic_ids(prep, panel, target_only=True) == {"a"}


def test_direction_bound_never_forces_unrequested_shift():
    net = SimpleNamespace(cfg=SimpleNamespace(dir_isolated_shift=.08, mu_bound=1.), training=False)
    base = torch.tensor([[1.10,1.18], [-1.10,-1.18]])
    for raw in (torch.zeros(2), torch.tensor([3.,-3.]), torch.tensor([-3.,3.])):
        out = Net._translate_direction(net, dict(mu=base, logits=torch.zeros_like(base)), raw)
        delta = out["mu"] - base
        assert (delta.abs() < .080001).all()
        assert torch.all(out["mu"].abs() <= base.abs())
        if not raw.any():
            assert torch.equal(out["mu"], base)


def test_online_report_alone_requires_maturity(monkeypatch):
    monkeypatch.setattr(trainer.cal_mod,"stack_label_available",lambda *args: np.array([20]))
    rows = dict(sid=["x"], asof=[10], d=[0], h=[1])
    trainer.attach_gate_inputs(None,rows,dict(method="sigma_scale",online_method="multiqt"))
    np.testing.assert_array_equal(rows["label_avail"], [20])
