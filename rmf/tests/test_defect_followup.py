"""Second-pass audit: check actual execution, state isolation and promotion guards."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import benchmark_ledger as ledger, dist, trainer
from rmf.adapt import fine_tune, AdaptError
from rmf.config import iso_to_ns
from rmf.models.net import Net, NetConfig, batch_need
from rmf.models.regime_head import gmm_quantiles
from rmf.registry import Registry
from rmf.state import FeatureState, StateError
from test_full_hybrid import inputs, batch_to_torch  # noqa: F401
from test_adapt import base, stores, mk_cfg, WEIGHTS as ADAPT_WEIGHTS  # noqa: F401
from test_state import world as funding_world, _fcfg, _funding_frame, Q  # noqa: F401
from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store  # noqa: F401


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mirrored_pairs_with_independently_rounded_shifts(dtype):
    m = torch.tensor([[-1., -.95, 1., .95]], dtype=dtype) + .001
    s = torch.full_like(m, .05)
    l = torch.tensor([[.1, -.2, .1, -.2]], dtype=dtype)
    centers = .5 * (m[:, :2].double() + m[:, 2:].double())
    for estimate in (dist.gmm_quantile(l, m, s, .5), gmm_quantiles(l, m, s, torch.tensor([.5], dtype=dtype)),
                     dist.gmm_quantile_np(l.double().numpy(), m.double().numpy(), s.double().numpy(), .5)):
        v = np.asarray(estimate).item()
        assert float(centers.min()) - 1e-10 <= v <= float(centers.max()) + 1e-10


def test_cohort_respects_the_release_context_contract(inputs):
    original, raw = inputs
    cfg = NetConfig(family="D", mode="relational", head_shape="pooled", head_symmetric=True, loc_mode="structured",
                    head_scale="unit", drift_mode="zero", context_pool="none", regime_head=True, cohort_fusion=True,
                    cat_vocab_sizes=original.cat_vocab_sizes, n_features=original.n_features, n_q=original.n_q)
    assert not ({"ctx_x", "ctx_mask", "ctx_valid"} & batch_need(cfg, semantic=True))
    cfg = cfg.replace(context_pool="state")
    net = Net(cfg, lookback=64).eval()
    need = batch_need(cfg, semantic=True)
    from rmf.sampler import CTX_NEED_KEYS
    assert need is None or {"ctx_x", "ctx_mask", "ctx_valid"} <= need <= set(CTX_NEED_KEYS)
    batch = batch_to_torch(raw, torch.device("cpu"))
    seen = []
    net.cohort_mod.register_forward_hook(lambda _, args, out: seen.append(args[-1]))
    with torch.no_grad():
        net(batch)
    expected = batch["ctx_mask"].any(-1) & batch["ctx_valid"] & ~batch["econ_excl"]
    assert expected.any() and len(seen) == 1 and torch.equal(seen[0], expected)


def test_frozen_fine_tune_cannot_leak_through_lora(base, stores, tmp_path):
    with pytest.raises(AdaptError, match="lora_rank"):
        fine_tune(base["parent"], mk_cfg(update__lr=.003, update__epochs=1, train__lora_rank=2),
                  tmp_path / "child", device="cpu", what_is_new="core only", trainable="core",
                  store=stores["a"], weights=ADAPT_WEIGHTS)
    assert not (tmp_path / "child/model.rmf").exists()


def test_revised_funding_cannot_be_appended_as_an_unchanged_prefix(funding_world, tmp_path):
    p = tmp_path / "funding.parquet"
    frame = _funding_frame()
    frame.to_parquet(p)
    cfg = replace(_fcfg(funding_world, funding=True), funding_table=str(p))
    sources = {Q: funding_world["fine"]}
    state = FeatureState.from_store(funding_world["hourly"], cfg, sources=sources, tail_bars=4096)
    epoch = state._epoch
    frame["funding_rate"] *= -1
    frame.to_parquet(p)
    with pytest.raises(StateError, match="funding history"):
        state.append(funding_world["hourly"], sources=sources)
    assert epoch == state._epoch


def test_external_resume_depends_only_on_visible_history(v2_store, tmp_path):
    store = v2_store[0]
    path = tmp_path / "perp" / (store.streams[0] + ".csv")
    path.parent.mkdir()
    cfg = _train_cfg(epochs=2, net__external_families=["perp"], train__external_dir=str(tmp_path))
    t, end = (iso_to_ns(cfg["split"][k]) for k in ("train_start", "validation_end"))
    def write(x, y):
        pd.DataFrame(dict(available_ts=[t, end], funding=[x, y])).to_csv(path, index=False)
    def run(**kw):
        return trainer.train(cfg, tmp_path / "out", device="cpu", weights=WEIGHTS, store=store, **kw)
    write(.1, .2)
    run(hooks={"stop_after_epoch": 1})
    write(.3, .2)
    with pytest.raises(trainer.CheckpointError, match="external"):
        run(resume=True)
    write(.1, .4)
    run(resume=True)


def test_evidence_and_promotion_flags_fail_closed(tmp_path):
    reg = Registry(tmp_path, require_gate=True)
    for gate in ({"promote": "false"}, {"promote": True, "mcs_included": 0}):
        with pytest.raises(ValueError, match="refused"):
            reg.promote("x", "test", "trial", gate=gate)
    card = ledger.scorecard({"scrps": [1., 1.]}, {"scrps": [2., 2.]}, [1, 2])
    assert not ledger.promotion_gate(card)["promote"]
    card = ledger.scorecard({"scrps": [1., 1.]}, {"scrps": [2., 2.]}, [1, 50*ledger.DAY])
    assert ledger.promotion_gate(card)["promote"]
    assert not ledger.promotion_gate(card, guard=["brier"])["promote"]


@pytest.mark.parametrize("mode", ["self", "relational"])
def test_future_metadata_does_not_change_initial_network_or_codes(v2_store, tmp_path, mode):
    from rmf.ids import MetaTable
    from rmf.store import Store
    store = v2_store[0]
    cfg = _train_cfg(mode=mode, epochs=1, artifact__schema="v2")
    records = store.meta.to_records()
    revised = dict(records[0], asset_class="!future", calendar_id="!new", revision_id=999,
                   available_at_ns=iso_to_ns(cfg["split"]["train_end"]))
    changed = Store(store.name, MetaTable.from_records(records + [revised]), {s: store.data(s) for s in store.streams})
    def initial(st):
        run = trainer.prepare_run(cfg, tmp_path / "model", device="cpu", store=st, weights=WEIGHTS)
        return trainer.prepare_fit(run)
    a, b = initial(store), initial(changed)
    assert a.prep.meta.vocab == b.prep.meta.vocab
    assert a.ncfg.cat_vocab_sizes == b.ncfg.cat_vocab_sizes
    for k, value in a.net.state_dict().items():
        assert torch.equal(value, b.net.state_dict()[k]), k
    assert "!new" in changed.meta.vocab["calendar_id"]


def test_new_external_columns_cannot_rewrite_features_in_previous_rows():
    from rmf.external_signals import derive
    old = pd.DataFrame(dict(available_ts=[1, 2], open_interest=[100, 110], volume=[25, 25],
                            bid=[100, 101], ask=[101, 102], bid_size_1=[20, 30], ask_size_1=[10, 5]))
    new = pd.DataFrame(dict(available_ts=[3], open_interest_contracts=[50], volume=[10],
                            bid_price_1=[102], ask_price_1=[103], bid_size_2=[4], ask_size_2=[7]))
    for family in ("perp", "book"):
        a, b = derive(old, family), derive(pd.concat([old, new]), family)
        pd.testing.assert_frame_equal(a, b.iloc[:2])
        if family == "perp":
            assert np.isnan(b["oi_dlog"].iloc[-1]) and b["oi_volume"].iloc[-1] == 5.


def test_literal_code_name_cannot_unfreeze_another_market():
    from rmf.rel_acceptance import frozen_rows, stage_c_policy
    policy = stage_c_policy(names={1: "code:2", 2: "exchange"}, field="calendar_id", trained=[0, 1, 0],
                            supported=[0, 1, 1], counts=[0, 5, 5], min_rows=3)
    assert frozen_rows(policy, ["code:2", "exchange"]).tolist() == [True, False, True]


def test_rank_shuffle_guarantees_mature_pairs_without_altering_legacy_replay(monkeypatch):
    from types import SimpleNamespace
    items = trainer.AnchorArray.from_items([("a@1.0", 0, t) for t in [30, 30, 20, 15, 20, 10]])
    meta = np.ones(6), np.arange(6), np.array([False, False, True, True, True, True])
    monkeypatch.setattr(trainer, "_rank_anchor_metadata", lambda *args: meta)
    monkeypatch.setattr(trainer, "_rank_partial_pair_usable", lambda *args: True)
    r = SimpleNamespace(bsz=2, rank_maturity_version=2)
    perm = np.arange(6)
    assert trainer._repair_rank_epoch(r, items, perm, 2) is perm
    r.rank_maturity_version = 3
    fixed = trainer._repair_rank_epoch(r, items, perm, 2)
    assert sorted(fixed) == list(perm)
    assert any(set(batch) == {2, 4} for batch in fixed.reshape(-1, 2))


def test_book_new_intermediate_levels_cannot_change_past_depth_or_flow():
    from rmf.external_signals import derive
    old = pd.DataFrame(dict(available_ts=[1, 2], bid=[100, 101], bid_size_1=[5, 7], ask_size_1=[9, 8],
                            bid_size_3=[2, 7], ask_size_3=[5, 8]))
    new = pd.DataFrame(dict(available_ts=[3], ask=[103], bid_size_2=[4], ask_size_2=[7]))
    expected = derive(old, "book")
    got = derive(pd.concat([old, new]), "book").iloc[:2]
    np.testing.assert_allclose(got[["depth_slope", "ofi"]], expected[["depth_slope", "ofi"]])
    assert got.depth_slope.iloc[1] == pytest.approx(np.log(2.))


def test_median_of_separated_ensemble_lies_between_its_members():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    loc, width = [], []
    for shift, sigma in ((.002, .05), (.01, .06)):
        loc.extend([shift - np.sqrt(1-sigma**2), shift + np.sqrt(1-sigma**2)])
        width.extend([sigma, sigma])
    loc, width = np.array([loc]) * .01, np.array([width]) * .01
    logit = np.zeros_like(loc)
    members = [CalibratedMixture(np.full_like(m, .5), m, s)
               for m, s in zip(np.split(loc, 2, 1), np.split(width, 2, 1))]
    for result in [dist.gmm_quantile_np(logit, loc, width, .5),
                   PITPool(members).quantiles_rows(np.array([[.5]])),
                   dist.gmm_quantile(*map(torch.as_tensor, (logit, loc, width)), .5)]:
        assert .00002 - 1e-14 <= result.item() <= .0001 + 1e-14


def test_separated_median_batch_matches_individual_laws():
    m = torch.tensor([[-1., 1., -.95, .96]], dtype=torch.float64).repeat(3, 1)
    s = torch.full_like(m, .05)
    l = torch.zeros_like(m)
    l[2, 1] = .1
    q = dist.gmm_quantile(l, m, s, .5)
    torch.testing.assert_close(q, torch.stack([dist.gmm_quantile(*row, .5) for row in zip(l, m, s)]))
    assert 0. <= q[0] <= .005 and q[-1] > .5


def test_early_quotes_do_not_need_later_depth_publications():
    from rmf.external_signals import derive
    df = pd.DataFrame(dict(available_ts=[1, 2], bid=[100., 101.], ask=[101., 102.]))
    assert derive(df, "book").spread_bps.iloc[0] == pytest.approx(1e4 / 100.5)


def test_feedback_rejects_fractional_and_lossy_timestamps_before_cast():
    from rmf.feedback import FeedbackError, online_coverage_feedback
    for t in (10.99, 2.**60):
        with pytest.raises(FeedbackError):
            online_coverage_feedback([.5], [1.], [t], now=11)
