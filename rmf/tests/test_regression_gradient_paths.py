"""CPU reproducers for the independent direction-loss and cohort audit.

All observations are synthetic. The loss probe uses the trainer's live loss
closure, so it checks the actual option routing rather than reimplementing it.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from scipy.stats import rankdata

from rmf import trainer
from rmf.config import ConfigError, load_config
from rmf.horizon_loss import horizon_direction_cosine
from rmf.ids import CATEGORY_FIELDS
from rmf.rank_loss import cohort_lambdarank_ic_loss, cohort_rank_loss
from rmf.sampler import build_batch, eval_queries
from test_trainer_options import WEIGHTS, daily_store, release_cfg


class _ProbeReached(Exception):
    pass


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture(scope="module")
def synthetic_store():
    return daily_store()


def _prepared(config, store, path):
    run = trainer.prepare_run(config, path, device="cpu", weights=WEIGHTS, store=store)
    return trainer.prepare_fit(run)


def _closures(run):
    captured = {}

    def before_first_batch(epoch, anchors):
        frame = inspect.currentframe().f_back
        captured["loss"] = frame.f_locals["_compute_batch_loss"]
        captured["clip"] = frame.f_locals["_clip_"]
        raise _ProbeReached

    run.hooks["epoch_anchors"] = before_first_batch
    try:
        with pytest.raises(_ProbeReached):
            trainer._run_epochs(run)
    finally:
        run.hooks.pop("epoch_anchors")
    return captured


def _toy_batch(run):
    calendar = np.ones((4, len(CATEGORY_FIELDS)), dtype=np.int64)
    batch = build_batch(run.prep, run.train_items.tolist()[:4], run.panel, [0, 0, 0], [1, 2, 3], run.dcfg,
                        exit_before_ns=run.train_end, label_cfg=run.lcfg, need=run.net.batch_need())
    return {
        **batch,
        "target_sid": sorted(run.prep.streams)[:4],
        "asof": np.full(4, 1, dtype=np.int64),
        "tgt_cat": calendar,
        "queries": np.tile([[0., 1.], [0., 2.], [0., 3.]], (4, 1, 1)),
        "scale": np.array([[.008, .012, .014], [.012, .016, .02], [.017, .023, .03], [.02, .024, .04]]),
        "y": np.array([[-.018, -.009, .012], [-.006, .01, .03], [.003, .04, .01], [.017, -.025, -.06]]),
        "y_valid": np.ones((4, 3), dtype=bool),
    }


@pytest.fixture
def loss_probe(synthetic_store, tmp_path, monkeypatch):
    config = release_cfg(epochs=1, train__dir_loss_strict_detach=True, train__faithful_loc_scale_split=True)
    run = _prepared(config, synthetic_store, tmp_path)
    batch = _toy_batch(run)
    gen = torch.Generator().manual_seed(7)
    shape = (4, 3, 3)
    logits = torch.randn(shape, dtype=torch.float64, generator=gen).requires_grad_()
    locations = torch.randn(shape, dtype=torch.float64, generator=gen)
    loc = None
    spread = (.6 + torch.rand(shape, dtype=torch.float64, generator=gen)).requires_grad_()
    mult = torch.exp(.1 * torch.randn(shape[:-1], dtype=torch.float64, generator=gen)).requires_grad_()
    monkeypatch.setattr(run.net, "forward", lambda _: {"logits": logits, "mu": loc, "sigma": spread,
                                                      "scale_mult": mult, "diag": {}})
    safe_inputs = []
    live_loss_inputs = trainer.loss_inputs

    def capture(tb, out):
        result = live_loss_inputs(tb, out)
        safe_inputs.append(result)
        return result

    monkeypatch.setattr(trainer, "loss_inputs", capture)

    def grad(option=None, *, location_amplitude=.12, **extra):
        nonlocal loc
        loc = (location_amplitude * locations).requires_grad_()
        previous = dict(run.tcfg)
        weight = run.loss_opt["w_brier"]
        try:
            if option == "w_brier":
                run.loss_opt["w_brier"] = .31
            elif option is not None:
                run.tcfg[option] = .31
            run.tcfg.update(extra)
            form_loss = _closures(run)["loss"]
            loss = form_loss(batch, np.array([1, 2, 3]))[1]
            terms = safe_inputs.pop()
            nodes = (terms.effective, terms.sigma, terms.mu)
            return torch.autograd.grad(loss, nodes, retain_graph=True, materialize_grads=True)
        finally:
            run.loss_opt["w_brier"] = weight
            run.tcfg.clear()
            run.tcfg.update(previous)

    return grad


@pytest.mark.parametrize(("option", "extra"), [
    ("w_cosdir", {}),
    ("w_cosdir", {"cosdir_mode": "horizon"}),
    ("w_cosdir", {"cosdir_mode": "both"}),
    ("w_gmadl", {}),
    ("w_gmadl", {"gmadl_demean": True}),
    ("w_grpo_dir", {}),
    ("w_cost_brier", {}),
    ("w_brier", {}),
    ("w_brier", {"brier_detach_scale": True}),
    ("w_bce_dir", {}),
    ("w_rnad_dir", {}),
    ("w_ic", {}),
    ("w_ic", {"ic_cross_section": True}),
    ("w_listnet", {}),
    ("w_rank", {}),
    ("w_rank", {"rank_detach_scale": True}),
    ("w_lambdarank_ic", {}),
])
def test_direction_term_gradient_through_live_training_loss(loss_probe, option, extra):
    baseline = loss_probe()
    actual = loss_probe(option, **extra)
    eff, sigma, loc = [(a - b).abs().max().item() for a, b in zip(actual, baseline, strict=True)]
    assert loc > 1e-8
    print(f"{option} {extra}: eff={eff:.12g} sigma={sigma:.12g} loc={loc:.12g}")
    assert eff == sigma == 0.


@pytest.mark.parametrize("option", ["w_traj_cosdir"])
def test_named_objective_is_missing_from_schema(option):
    # the trajectory cosine is train.w_cosdir with train.cosdir_mode="horizon" (+ train.dir_uw)
    with pytest.raises(ConfigError, match=option):
        load_config(overrides=[f"train.{option}=0.1"])


def test_diff_sharpe_is_in_the_schema():
    # train.w_diff_sharpe exists (tests/test_multires_extras.py)
    assert load_config(overrides=["train.w_diff_sharpe=0.1"])["train"]["w_diff_sharpe"] == 0.1


@pytest.mark.parametrize("isolated", [False, True])
def test_main_nll_crps_gradient_to_direction_core(synthetic_store, tmp_path, isolated):
    config = release_cfg(epochs=1, net__dir_core="dual_stream", net__dir_core_init="tiny_lin",
                         net__dir_isolated_shift=.05 if isolated else 0., train__faithful_loc_scale_split=True)
    run = _prepared(config, synthetic_store, tmp_path)
    d, h = eval_queries(run.dcfg)
    batch = build_batch(run.prep, run.train_items.tolist()[::12][:16], run.panel, d, h, run.dcfg,
                        exit_before_ns=run.train_end, label_cfg=run.lcfg, need=run.net.batch_need())
    out = _closures(run)["loss"](batch, h)
    valid, nll, crps = out[3], out[8], out[9]
    params = tuple(run.net.dir_core.parameters())
    assert valid.any()
    grad = torch.autograd.grad((nll[valid] + crps[valid]).mean(), params,
                               materialize_grads=True, retain_graph=True)
    maximum = max(g.abs().max().item() if g.numel() else 0. for g in grad)
    print(f"isolated={isolated}: main NLL+CRPS dir_core max={maximum:.12g}")
    if isolated:
        assert maximum == 0.
        total = torch.autograd.grad(out[1], params, materialize_grads=True)
        assert any(g.count_nonzero().item() for g in total)
    else:
        assert maximum > 1e-8


def test_split_clip_perturbed_scale_preserves_location_gradient(synthetic_store, tmp_path):
    run = _prepared(release_cfg(epochs=1, net__dir_core="dual_stream", train__split_grad_clip=True),
                    synthetic_store, tmp_path)
    clip = _closures(run)["clip"]
    location = next(p for n, p in run.net.named_parameters() if n.startswith("dir_core.") and p.numel() >= 2)
    scale = next(run.net.scale_branch.parameters())

    def run_clip(scale_gain):
        raw = torch.linspace(-4., 7., location.numel()).reshape_as(location)
        location.grad = raw.clone()
        scale.grad = torch.full_like(scale, scale_gain)
        clip(list(run.net.parameters()), 1.)
        return location.grad.clone(), scale.grad.clone()

    a, scale_a = run_clip(0.)
    b, scale_b = run_clip(10_000.)
    assert torch.equal(a, b)
    assert a.norm().item() == pytest.approx(1., abs=2e-6)
    assert scale_a.count_nonzero().item() == 0 and scale_b.norm().item() == pytest.approx(1., abs=2e-6)


def test_horizon_cosine_small_and_zero_mean_gradients_are_finite_nonzero():
    mean = torch.tensor([[.01, -.01, .015], [-.014, .01, -.007]], dtype=torch.float64, requires_grad=True)
    outcome = torch.tensor([[.02, .01, .05], [-.03, .01, -.03]], dtype=torch.float64)
    valid = torch.ones_like(mean, dtype=torch.bool)
    query = torch.tensor([[0., 1.], [0., 2.], [0., 3.]], dtype=torch.float64).expand(2, -1, -1)
    horizon_loss, active = horizon_direction_cosine(mean, outcome, query, valid)
    grad, = torch.autograd.grad(horizon_loss, mean)
    assert active and grad.isfinite().all() and grad.abs().max() > 1.
    zero = torch.zeros_like(mean, requires_grad=True)
    zero_loss, active = horizon_direction_cosine(zero, outcome, query, valid)
    zero_grad, = torch.autograd.grad(zero_loss, zero)
    assert active and zero_loss == 1. and zero_grad.isfinite().all() and zero_grad.abs().max() > 1.


def test_direction_stage_freeze_resume_and_raw_location_best_checkpoint(synthetic_store, tmp_path):
    config = release_cfg(epochs=3, net__dir_core="dual_stream", net__dir_core_init="tiny_lin",
                         train__dir_stage_epochs=2, train__dir_stage_lr=.003, train__ema_decay=.9,
                         train__ema_dir_mode="raw_loc", train__selection_weights="ema")
    original, resumed = tmp_path / "original", tmp_path / "resumed"
    versions = {}

    def capture(epoch, entry):
        versions[epoch] = tuple(
            trainer.load_checkpoint_file(original / name, map_location="cpu")
            for name in ("last.pt", "best.pt")
        )

    kwargs = dict(device="cpu", weights=WEIGHTS, store=synthetic_store)
    result = trainer.train(config, original, hooks={"epoch_end": capture}, **kwargs)
    last1, best1 = versions[1]
    assert best1["state"]["best_weights"] == "ema"
    dir_names = [key for key in best1["model"] if key.startswith("dir_core.")]
    assert dir_names and any(torch.count_nonzero(best1["model"][k]) for k in dir_names)
    assert all(torch.equal(last1["model"][k], best1["model"][k]) for k in dir_names)
    assert any(not torch.equal(last1["model"][k], best1["model"][k]) for k in best1["model"]
               if k.startswith("scale_branch."))
    for epoch in (2, 3):
        current = versions[epoch][0]["model"]
        frozen = [k for k in current if not (trainer._is_loc_param(k) or k.startswith("dir_core."))]
        assert all(torch.equal(current[k], best1["model"][k]) for k in frozen)
        assert any(not torch.equal(current[k], best1["model"][k]) for k in dir_names)
    trainer.train(config, resumed, hooks={"stop_after_epoch": 2}, **kwargs)
    fresh_result = trainer.train(config, resumed, resume=True, **kwargs)
    assert fresh_result["model_id"] == result["model_id"]
    for i, name in enumerate(("last.pt", "best.pt")):
        replay = trainer.load_checkpoint_file(resumed / name, map_location="cpu")
        assert all(torch.equal(v, replay["model"][k]) for k, v in versions[3][i]["model"].items())


def test_cross_sectional_pairs_exclude_different_calendars_queries_and_aliases():
    valid = torch.ones(5, 2, dtype=torch.bool)
    asof = np.full(5, 91)
    calendar = np.array([1, 1, 1, 2, 1])
    assets = ["a", "a", "b", "c", "d"]
    gid, _, keep = trainer._cs_groups(asof, valid, valid.device, calendar, assets)
    assert gid[0, 0] != gid[0, 1]
    assert not torch.isin(gid[3], gid[0]).any()
    assert keep.tolist() == [[True, True], [False, False], [True, True], [True, True], [True, True]]
    logits = torch.zeros(5, 2, 1)
    mean = torch.arange(10.).reshape(5, 2).requires_grad_()
    target = mean.detach().clone()
    scale = torch.ones_like(target)
    _, rank_n = cohort_rank_loss(logits, mean.unsqueeze(-1), scale, target, valid, asof, calendar,
                                 [f"listing-{i}" for i in range(5)], economic_ids=assets)
    assert rank_n == 10  # four listings in calendar 1, one excluded alias pair, across two distinct query columns
    loss, lambda_n = cohort_lambdarank_ic_loss(mean, target, valid & keep, gid, min_cohort=3)
    assert lambda_n == 6
    grad, = torch.autograd.grad(loss, mean)
    assert (grad[1] == 0).all() and (grad[3] == 0).all()


def test_lambda_cohort_keeps_first_mature_alias_for_each_query():
    asof = np.full(5, 91)
    calendar = np.ones(5, dtype=np.int64)
    assets = ["a", "a", "b", "c", "d"]
    valid = torch.tensor([[False, True], [True, True], [True, True], [True, True], [True, True]])
    score = torch.arange(10.).reshape(5, 2).requires_grad_()
    gid, _, keep = trainer._cs_groups(asof, valid, valid.device, calendar, assets)
    assert keep[:2].tolist() == [[False, True], [True, False]]
    loss, eligible = cohort_lambdarank_ic_loss(score, -score.detach(), valid & keep, gid)
    assert eligible == 12
    grad, = torch.autograd.grad(loss, score)
    assert grad[0, 0] == grad[1, 1] == 0.
    assert grad[0, 1] != 0. and grad[1, 0] != 0.


def test_unknown_calendar_cannot_contribute_to_either_rank_loss_or_telemetry():
    asof = np.full(4, 91)
    unknown_calendar = np.zeros(4, dtype=np.int64)
    score = torch.arange(4.).reshape(4, 1).requires_grad_()
    valid = torch.ones_like(score, dtype=torch.bool)
    assets = [f"asset-{i}" for i in range(4)]
    gid, _, keep = trainer._cs_groups(asof, valid, valid.device, unknown_calendar, assets)
    _, lambda_n = cohort_lambdarank_ic_loss(score, -score.detach(), valid & keep, gid)
    _, pair_n = cohort_rank_loss(torch.zeros(4, 1, 1), score.unsqueeze(-1), torch.ones_like(score),
                                 -score.detach(), valid, asof, unknown_calendar, assets, economic_ids=assets)
    assert not keep.any() and lambda_n == pair_n == 0
    active, _ = trainer.cohort_activity(asof, unknown_calendar, valid=valid, economic_ids=assets)
    assert not active


def test_cohort_telemetry_requires_distinct_assets_in_same_mature_query():
    asof = np.array([91, 91, 91, 92])
    calendar = np.array([1, 1, 1, 1])
    assets = ["alias-a", "alias-a", "b", "c"]
    valid = np.array([[True, False], [True, False], [False, True], [True, True]])
    active, _ = trainer.cohort_activity(asof, calendar, valid=valid, economic_ids=assets)
    assert not active
    valid[2, 0] = True
    active, _ = trainer.cohort_activity(asof, calendar, valid=valid, economic_ids=assets)
    assert active


def test_mismatched_target_bar_seconds_is_rejected_by_sampler(synthetic_store, tmp_path):
    from dataclasses import replace

    run = _prepared(release_cfg(epochs=1), synthetic_store, tmp_path)
    hourly_panel = replace(run.panel, bar_seconds=3600.)
    with pytest.raises(ValueError, match="target stream bar_seconds differs from panel.bar_seconds"):
        build_batch(run.prep, run.train_items.tolist()[:4], hourly_panel, [0], [1], run.dcfg,
                    exit_before_ns=run.train_end, label_cfg=run.lcfg, need=run.net.batch_need())


def test_temporal_batches_can_eliminate_same_asof_pairs():
    asof = np.repeat(np.arange(32), 4)
    calendar = np.ones_like(asof)
    perm = np.random.default_rng(5).permutation(asof.size)
    order = trainer.temporal_batch_order(asof, perm, batch_size=4)

    def active_fraction(indices):
        return sum(trainer.cohort_activity(asof[b], calendar[b])[0]
                   for b in indices.reshape(-1, 4)) / 32

    assert active_fraction(perm) > 0.
    assert active_fraction(order) == 0.
    print(f"temporal rank_active_batch_frac={active_fraction(order)}, random={active_fraction(perm)}")


def test_within_day_null_can_keep_predictable_market_direction_without_leakage():
    rng = np.random.default_rng(23)
    asof = np.repeat(np.arange(70), 8)
    sids = [f"synthetic-{i % 8}" for i in range(asof.size)]
    # Previsible feature; the idiosyncratic term is drawn independently after it.
    visible_regime = (-1.) ** asof
    realised = visible_regime + rng.normal(0., .22, len(asof))
    source = trainer.within_day_shuffle_index(sids, asof, np.ones_like(asof))
    assert np.all(source != np.arange(len(asof))) and np.array_equal(asof[source], asof)
    actual = realised[source] > 0.
    size_pos = int(actual.sum())
    size_neg = len(actual) - size_pos
    auc = (rankdata(visible_regime)[actual].sum() - size_pos * (size_pos + 1) / 2) / (size_pos * size_neg)
    assert auc == 1.


def test_scorecard_can_issue_interval_with_too_short_overlap_block():
    from rmf.benchmark_ledger import DAY, scorecard

    horizon_bars, bar_seconds = 21, 86_400
    required_days = max(7, int(np.ceil(1.5 * horizon_bars * bar_seconds / 86_400)))
    asof = np.arange(24) * DAY
    result = scorecard({"scrps": np.full(24, .8)}, {"scrps": np.ones(24)}, asof,
                       block_days=1, n_boot=50)
    assert required_days == 32
    assert result["scrps"]["better"]  # a generic CI is issued, as the API has no label maturity or horizon input


@pytest.mark.parametrize(("bar_seconds", "horizon", "floor_days"), [
    (60., 60, 7), (300., 72, 7), (900., 96, 7), (3600., 24, 7), (86400., 21, 32),
])
def test_horizon_aware_block_default_for_each_supported_frequency(bar_seconds, horizon, floor_days):
    from rmf.hpo import default_block_days
    from rmf.signal_significance import block_length

    assert block_length(horizon, bar_seconds) == floor_days
    assert default_block_days(bar_seconds, horizon) == floor_days


@pytest.mark.parametrize(("option", "node"), [("w_brier", 1), ("w_cost_brier", 1), ("w_rank", 0)])
def test_strict_detach_off_keeps_legacy_gradient(loss_probe, option, node):
    baseline = loss_probe(dir_loss_strict_detach=False)
    actual = loss_probe(option, dir_loss_strict_detach=False)
    assert (actual[node] - baseline[node]).abs().max() > 1e-8


def test_cross_sectional_cosine_gradient_at_small_mean(loss_probe):
    baseline = loss_probe(location_amplitude=.01)
    actual = loss_probe("w_cosdir", location_amplitude=.01)
    grad = actual[2] - baseline[2]
    assert grad.isfinite().all() and grad.abs().max() > 1e-3


def test_direction_flip_a_finite_sample_auc_threshold_is_not_a_leakage_proof():
    asof = np.arange(80, dtype=np.int64)
    signs = trainer.direction_flip_signs(["synthetic"] * len(asof), asof).numpy()
    up = signs > 0.
    rng = np.random.default_rng(5)
    ranks = rankdata(rng.normal(size=(128, len(asof))), axis=1)
    n_pos = int(up.sum())
    n_neg = int((~up).sum())
    auc = (ranks[:, up].sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    assert np.any(auc > .52) and np.any(auc < .48)
    print(f"independent scores with flip-null AUC > .52: {int((auc > .52).sum())}/{len(auc)}")
