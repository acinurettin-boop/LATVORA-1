"""CPU-only regression witnesses for the independent multiscale core audit."""

import copy

import numpy as np
import pytest
import torch
from scipy.special import ndtri

from rmf import calibration, online_calibration
from rmf.models.dir_core import CausalSRS, DirectionCore
from rmf.models.net import NetConfig
from rmf.rank_loss import BETA_PRIOR_BARS, beta_neutral_target


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_srs_finite_in_missing_and_extreme_windows_under_cpu_autocast(dtype):
    module = CausalSRS(torch.Generator().manual_seed(5), 8)
    z = torch.tensor(
        [[0.] * 21, [0.] * 20 + [0.6], [0.6, -0.6, 1.] * 7],
        requires_grad=True,
    )
    obs = torch.tensor([[False] * 21, [False] * 20 + [True], [True] * 21])
    with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
        output = module(z, obs)
    assert torch.equal(output[:2], torch.zeros_like(output[:2]))
    assert torch.isfinite(output).all()
    assert output[2].abs().max() > 0.1
    output.sum().backward()
    assert torch.isfinite(z.grad).all()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in module.parameters())


def test_new_conformal_fit_preserves_each_forecasts_actual_zero_probability():
    u = np.tile((np.arange(100) + .5) / 100, 10)
    weights = np.ones((u.size, 1))
    loc, scale = .2 * weights, .5 * weights
    d, h = np.zeros(u.size, dtype=np.int64), np.ones(u.size, dtype=np.int64)
    record = calibration.fit_conformal_quantile(
        weights, loc, scale, .2 + ndtri(u), d, h, np.arange(u.size) * 1_000_000,
        [(0, 1)], base="raw", n_knots=41, prior_count=5, min_rows=40,
        preserve_zero_prob=True,
    )
    loc = np.array([[.2], [-.2], [0.]])
    forecast = dict(weights=weights[:3], loc=loc, scale=scale[:3], d=d[:3], h=h[:3])
    base = calibration.CalibratedMixture(weights[:3], loc, scale[:3])
    corrected = calibration.apply_calibration(forecast, "conformal_quantile", record)
    assert corrected.has_recal
    zero = np.zeros(3)
    np.testing.assert_allclose(corrected.prob_above(zero), base.prob_above(zero), rtol=0, atol=2e-15)
    np.testing.assert_allclose(corrected.cdf(zero), base.cdf(zero), rtol=0, atol=2e-15)
    assert np.min(np.abs(corrected.cdf(.25) - base.cdf(.25))) > .05

    historical = copy.deepcopy(record)
    assert historical["conformal"].pop("zero_anchor") == "forecast_cdf"
    legacy = calibration.apply_calibration(forecast, "conformal_quantile", historical)
    np.testing.assert_allclose(legacy.prob_above(zero), [.58253314, .41746686, .5], rtol=0, atol=1e-8)


@pytest.mark.parametrize("kind", [online_calibration.ConformalPIDCalibrator, online_calibration.OnlinePITTransport])
def test_direct_online_update_refuses_impossible_chronology_without_mutation(kind):
    model = kind()
    with pytest.raises(ValueError, match="label_available must be after asof"):
        model.update_matured([.99], [10], [0], now=1)
    assert model.n == 0
    # delayed feedback carries its tickets (V4-B01): forecast ids, and for PID the issued levels
    tickets = {"forecast_ids": ["a", "b"]}
    if kind is online_calibration.ConformalPIDCalibrator:
        tickets["issued"] = [.8, .8]
    model.update_matured([.8, .2], [0, 1], [1, 2], now=1, **tickets)
    assert model.n == 1


def test_beta_estimates_do_not_depend_on_which_forward_labels_exist():
    history = torch.tensor([[-1., 0., 1.], [-1., 0., 1.], [-5., 0., 5.]])
    seen = torch.ones_like(history, dtype=torch.bool)
    y = torch.ones((3, 1))
    gid = torch.zeros((3, 1), dtype=torch.long)
    valid = torch.ones_like(y, dtype=torch.bool)
    complete = beta_neutral_target(y, valid, gid, history, seen)
    valid[2] = False
    partial = beta_neutral_target(y, valid, gid, history, seen)

    # The observed cohort mean multiplier is one in both cases. Raw beta of
    # each first peer is 3/7 against the same three historical member streams.
    expected = (1 - 3 / 7) * 3 / (3 + BETA_PRIOR_BARS)
    torch.testing.assert_close(complete[:2], torch.full((2, 1), expected), rtol=0, atol=1e-7)
    torch.testing.assert_close(complete[:2], partial[:2], rtol=0, atol=0)
    assert partial[2, 0] == y[2, 0]


def _cross_sectional_batch():
    rows, peers, lookback = 4, 3, 32
    gen = torch.Generator().manual_seed(7)
    return {
        "pair_z": torch.randn(rows, peers, lookback, generator=gen),
        "pair_obs": torch.ones(rows, peers, lookback, dtype=torch.bool),
        "tgt_pair_z": torch.randn(rows, lookback, generator=gen),
        "tgt_pair_obs": torch.ones(rows, lookback, dtype=torch.bool),
        "tgt_cat": torch.ones(rows, 5, dtype=torch.long),
        "ctx_cat": torch.ones(rows, peers, 5, dtype=torch.long),
        "ctx_mask": torch.ones(rows, peers, 5, dtype=torch.bool),
        "ctx_valid": torch.ones(rows, peers, dtype=torch.bool),
        "econ_excl": torch.zeros(rows, peers, dtype=torch.bool),
    }


@pytest.mark.parametrize("explicit_history", [False, True])
def test_factor_contrast_shifted_peer_eligibility_uses_past_view(explicit_history):
    batch = _cross_sectional_batch()
    shift = 5
    series = ("tgt_pair_z", "tgt_pair_obs", "pair_z", "pair_obs")
    historic = {k: x[..., :-shift] if k in series else x for k, x in batch.items()}
    later = {key: x.clone() for key, x in batch.items()}
    later["ctx_mask"][:, 0] = False
    later["pair_obs"][:, 0, -shift:] = False
    later["pair_z"][:, 0, -shift:] = 0
    assert all(torch.equal(later[k][..., :-shift], historic[k]) for k in series)

    core = DirectionCore(NetConfig(dir_core_xs="market_gated"), "relational")
    contrasts = []
    keep = core.xs.register_forward_hook(lambda _module, _inputs, output: contrasts.append(output[0]))
    kwargs = ({"previous_batch": historic, "previous_rows": torch.arange(4)} if explicit_history else {})
    try:
        with torch.no_grad():
            for view in (batch, later):
                loss = core.factor_contrastive(view, None, shift=shift, **kwargs)
                assert torch.isfinite(loss) and loss > 0
    finally:
        keep.remove()
    full_a, past_a, full_b, past_b = contrasts
    assert not torch.equal(full_a, full_b)
    assert past_a.abs().max() > 0
    torch.testing.assert_close(past_a, past_b, rtol=0, atol=0)


def test_rel_direction_core_is_odd_to_1e_minus_6_with_active_heads_and_srs():
    core = DirectionCore(NetConfig(dir_core_xs="market_gated", dir_temporal_tcd=True,
                                   dir_odd_equivariant=True, dir_horizon_band=True,
                                   dir_core_experts=3, dir_core_srs=True), "relational")
    batch = _cross_sectional_batch()
    batch["queries"] = torch.tensor([[[0., 1.], [1., 5.], [2., 21.]]]).expand(4, -1, -1)
    logits = torch.zeros((4, 3, 3))
    mu = torch.tensor([-1., 0., 1.]).expand_as(logits)
    sigma = torch.full_like(logits, .5)
    gen = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for param in core.zero_init_params():
            param.copy_(torch.randn(param.shape, generator=gen) * .3)
        reflected = {**batch, "pair_z": -batch["pair_z"], "tgt_pair_z": -batch["tgt_pair_z"]}
        positive, _ = core(batch, None, logits, mu, sigma)
        negative, _ = core(reflected, None, logits, -mu, sigma)
    assert positive.abs().max() > 1e-3
    torch.testing.assert_close(positive + negative, torch.zeros_like(positive), rtol=0, atol=1e-6)


def test_factor_contrast_training_skips_older_rows_inside_tied_publications(tmp_path, monkeypatch):
    from dataclasses import replace

    from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store as synthetic_store
    from rmf import trainer
    from rmf.store import Store

    source, _ = synthetic_store.__wrapped__()
    streams = {}
    tied_indices = np.arange(80, 180, 10)
    for sid in source.streams:
        stream = source.data(sid)
        availability = stream.available.copy()
        availability[tied_indices] = availability[tied_indices + 1]
        streams[sid] = replace(stream, available=availability, first_avail=availability.copy())
    store = Store("tied_factor_cl", source.meta, streams)
    shift = 5
    config = _train_cfg(mode="relational", epochs=1, net__dir_core="dual_stream",
                        net__dir_core_xs="market_gated", train__w_factor_cl=.1, train__factor_cl_shift=shift)
    build_batch = trainer.build_batch
    seen = {"attempts_in_tie": 0, "past_rows": 0}

    def spy(prepared, items, panel, *args, **kwargs):
        if kwargs.get("with_labels"):
            for sid, _, asof in items:
                times = prepared.streams[sid].available
                shifted = times.searchsorted(asof, side="right") - 1 - shift
                if shifted >= 0 and times[shifted] == times[shifted + 1]:
                    seen["attempts_in_tie"] += 1
        if kwargs.get("with_labels") is False and "pair_obs" in (kwargs.get("need") or ()):
            seen["past_rows"] += len(items)
        return build_batch(prepared, items, panel, *args, **kwargs)

    monkeypatch.setattr(trainer, "build_batch", spy)
    result = trainer.train(config, tmp_path, device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(result["selection"]["raw_score"])
    assert seen["attempts_in_tie"] > 0
    assert seen["past_rows"] > 0
