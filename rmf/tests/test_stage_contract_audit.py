"""An optional stage or loss must have a live training path."""
import pytest
import torch
from rmf import trainer
from rmf.models.net import Net
from test_latvora_v2 import v2_store, _train_cfg, WEIGHTS  # noqa: F401
from test_full_hybrid import inputs, batch_to_torch  # noqa: F401


@pytest.mark.parametrize("temporal", [False, True])
def test_explicit_cohort_repair_runs_without_pairwise_rank_loss(v2_store, tmp_path, monkeypatch, temporal):
    cfg = _train_cfg(epochs=1, train__rank_require_cohorts=True, train__rank_batch_repair=not temporal,
                     train__temporal_batches=temporal,
                     train__w_rank=0., train__w_lambdarank_ic=.1)
    calls = []
    repair = trainer._repair_rank_epoch
    def watch(r, *args):
        calls.append(r.rank_maturity_version)
        return repair(r, *args)
    monkeypatch.setattr(trainer, "_repair_rank_epoch", watch)
    trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=v2_store[0])
    assert calls == [3]


@pytest.mark.parametrize("drift", [False, True])
def test_direction_stage_requires_a_live_location_path(v2_store, tmp_path, drift):
    cfg = _train_cfg(epochs=2, train__dir_stage_epochs=1, net__loc_own=False,
                     net__loc_signals="relative", net__return_drift_term=drift)
    def fit():
        trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=v2_store[0])
    if drift:
        fit()
        checkpoint = torch.load(tmp_path / "last.pt", weights_only=True)
        assert checkpoint["state"]["epoch"] >= 1
        assert checkpoint["direction_stage_v2"] is True
    else:
        with pytest.raises(trainer.TrainingError, match="dir_stage_epochs"):
            fit()


def test_zero_external_readout_preserves_tail_law_and_learns(inputs):
    cfg, raw = inputs
    cfg = cfg.replace(mode="self", external_families=("perp",), tailguard=True,
                      tailguard_mode="learned_skew_t", sigma_floor=.2)
    net = Net(cfg, lookback=64).eval()
    batch = batch_to_torch(raw, torch.device("cpu"))
    a = net(batch)
    batch["ext"] = torch.ones(len(a["mu"]), net.ext_mod.inp.in_features)
    b = net(batch)
    for key in ("mu", "sigma", "logits", "scale_mult"):
        assert torch.equal(a[key], b[key]), key
    (b["mu"].sum() + b["sigma"].sum()).backward()
    assert net.ext_mod.out.bias.grad.abs().min() > 0


def test_warm_resume_cannot_change_the_parent(v2_store, tmp_path):
    from rmf import artifact
    kw = dict(store=v2_store[0], weights=WEIGHTS, device="cpu")
    trainer.train(_train_cfg(epochs=1), tmp_path/"base", **kw)
    parent = artifact.load_artifact(tmp_path/"base/model.rmf")
    cfg = _train_cfg(epochs=2, train__ewc_lambda=.1)
    out = tmp_path/"child"
    trainer.train(cfg, out, init_tensors=parent.tensors, hooks={"stop_after_epoch": 1}, **kw)
    changed = dict(parent.tensors)
    k = next(k for k, v in changed.items() if v.dtype.kind == "f" and v.size > 1)
    changed[k] = changed[k] + .05
    with pytest.raises(trainer.CheckpointError, match="parent changed"):
        trainer.train(cfg, out, init_tensors=changed, resume=True, **kw)
    trainer.train(cfg, out, init_tensors=parent.tensors, resume=True, **kw)


def test_auxiliary_loss_version_replays_after_epoch(v2_store, tmp_path):
    cfg = _train_cfg(epochs=2, train__w_gmadl=.04, train__gmadl_demean=True, train__w_cost_brier=.1,
                     train__dir_uncertainty_weighting=True)
    kw = dict(store=v2_store[0], weights=WEIGHTS, device="cpu")
    trainer.train(cfg, tmp_path/"direct", **kw)
    trainer.train(cfg, tmp_path/"resume", hooks={"stop_after_epoch": 1}, **kw)
    trainer.train(cfg, tmp_path/"resume", resume=True, **kw)
    a, b = [torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("direct", "resume")]
    assert a["aux_direction_version"] == b["aux_direction_version"] == 1
    for name, value in a["model"].items():
        assert torch.equal(value, b["model"][name]), name


def test_strict_rank_repairs_four_independent_mature_members():
    import numpy as np
    perm = np.arange(12)
    times = np.array([1, 1, 2, 3, 1, 4, 1, 7, 1, 4, 4, 1])
    ids = np.array(list("AAXYBXHYCZWD"))
    mature = np.ones(12, dtype=bool)
    mature[6] = False
    args = (times, np.ones(12), ids, mature, 4)
    repair = trainer._ensure_lambdarank_cohort
    fixed = repair(perm, *args)
    assert set(fixed[:4]) == {0, 4, 8, 11}
    np.testing.assert_array_equal(np.sort(fixed), perm)
    assert repair(fixed, *args) is fixed
    assert repair(perm, *args[:-1], 3) is None
    mature[11] = False
    assert repair(perm, *args) is None


def test_rank_cap_keeps_four_mature_distinct_assets(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    items = trainer.AnchorArray.from_items([("x@1.0", 0, t) for t in [1, 1, 2, 1, 1, 1, 1, 3]])
    r = SimpleNamespace(rank_quartet=True, dcfg=SimpleNamespace(batch=4))
    metadata = np.ones(8), np.array(list("AAXBCDEZ")), np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
    monkeypatch.setattr(trainer, "_rank_anchor_metadata", lambda *args: metadata)
    selected = trainer._reserve_rank_anchor(r, items, np.array([0, 1, 3, 4, 7]))
    assert {0, 3, 5, 6} <= set(selected) and len(set(selected)) == 5
    assert trainer._reserve_rank_anchor(r, items, selected) is selected


def test_validation_only_peer_cannot_shift_dropout_rng(v2_store, tmp_path, monkeypatch):
    import numpy as np
    from dataclasses import replace
    from rmf.config import iso_to_ns
    from rmf.ids import MetaTable, split_stream_id, stream_id
    from rmf.store import Store
    store = v2_store[0]
    cfg = _train_cfg(mode="relational", epochs=1, artifact__schema="v2")
    base_sid = store.streams[0]
    source = store.data(base_sid)
    iid, bar = split_stream_id(base_sid)
    new_sid = stream_id("!future", bar)
    end = iso_to_ns(cfg["split"]["train_end"])
    rows = source.available >= end
    assert rows.any()
    fields = {name: getattr(source, name)[rows] for name in
              ("available", "close_time", "ohlcv", "revision", "ohlc_present", "first_avail")}
    extra = replace(source, instrument_id="!future", **fields)
    recs = store.meta.to_records()
    record = next(row for row in recs if row["instrument_id"] == iid)
    new_meta = MetaTable.from_records([*recs, dict(record, instrument_id="!future", economic_id="!future")])
    expanded = Store(store.name, new_meta, {**{s: store.data(s) for s in store.streams}, new_sid: extra})
    seen = []
    original = trainer.build_batch
    def observe(prep, items, panel, *args, **kwargs):
        if kwargs.get("exit_before_ns") == end:
            seen.append(tuple(panel.context_streams))
        return original(prep, items, panel, *args, **kwargs)
    monkeypatch.setattr(trainer, "build_batch", observe)
    trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=expanded)
    assert seen and all(new_sid not in peers for peers in seen)
    assert all(set(peers) == set(store.streams) for peers in seen)
    assert np.all(extra.available >= end)


def test_zero_component_axis_cannot_represent_a_distribution():
    from rmf.tailrisk import gmm_cdf_pdf
    x = torch.empty(2, 0)
    with pytest.raises(ValueError, match="active component"):
        gmm_cdf_pdf(x, x, x, torch.zeros(2))


@pytest.mark.parametrize("n", [17, 59, 60])
def test_spline_uses_exact_half_for_an_odd_number_of_knots(n):
    from rmf.models.regime_head import N_REGIME, SplineQuantileLayer
    layer = SplineQuantileLayer(n)
    mu = torch.tensor([[[-1., 1.]]])
    q, _ = layer(torch.zeros(1, N_REGIME), torch.zeros_like(mu), mu, torch.full_like(mu, .05))
    if n % 2:
        assert layer.tau[n // 2].item() == .5
        assert q[0, 0, n // 2].abs() < 1e-6
    else:
        assert torch.equal(layer.tau, torch.linspace(.02, .98, n))
    assert torch.all(q.diff() > 0)


def test_external_change_at_another_horizon_cannot_renormalize_this_one(inputs, monkeypatch):
    cfg, raw = inputs
    cfg = cfg.replace(mode="self", external_families=("perp",), tailguard=True,
                      tailguard_mode="learned_skew_t", sigma_floor=.2)
    net = Net(cfg, lookback=64).eval()
    batch = batch_to_torch(raw, torch.device("cpu"))
    a = net(batch)
    batch["ext"] = torch.ones(len(a["mu"]), net.ext_mod.inp.in_features)

    def change_last_query(ext, mu, sigma, *, return_live):
        assert return_live
        moved = mu.clone()
        moved[:, -1] += .001
        live = torch.zeros_like(mu[..., 0], dtype=torch.bool)
        live[:, -1] = True
        return moved, sigma, live
    monkeypatch.setattr(net.ext_mod, "forward", change_last_query)
    b = net(batch)
    assert not torch.equal(a["mu"][:, -1], b["mu"][:, -1])
    for key in ("mu", "sigma", "logits", "scale_mult"):
        assert torch.equal(a[key][:, :-1], b[key][:, :-1]), key
