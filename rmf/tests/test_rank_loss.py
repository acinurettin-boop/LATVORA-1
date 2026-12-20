"""Opt-in causal cohort ranking: no future market mean as a model feature."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rmf.config import config_hash, load_config
from rmf.rank_loss import cohort_rank_loss


def _sample():
    # Same market/calendar, one shared visible instant and one query.
    logits = torch.zeros((4, 1, 1), dtype=torch.float64, requires_grad=True)
    means = torch.tensor([[[-0.2]], [[0.2]], [[0.3]], [[-0.3]]],
                         dtype=torch.float64, requires_grad=True)
    scale = torch.full((4, 1), 0.02, dtype=torch.float64)
    labels = torch.tensor([[0.03], [-0.02], [0.01], [-0.01]], dtype=torch.float64)
    valid = torch.ones((4, 1), dtype=torch.bool)
    asof = np.array([101, 101, 101, 101], dtype=np.int64)
    group = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
    sids = ["A", "B", "C", "D"]
    return logits, means, scale, labels, valid, asof, group, sids


def test_rank_loss_differentiable_and_responds_to_correct_order():
    lg, mu, scale, y, ok, t, g, sid = _sample()
    loss, n = cohort_rank_loss(lg, mu, scale, y, ok, t, g, sid)
    assert n == 6
    loss.backward()
    assert torch.isfinite(mu.grad).all()
    # The first instrument has the largest realised outcome; increasing
    # its forecast must lower the loss.
    assert mu.grad[0, 0, 0] < 0
    assert mu.grad[1, 0, 0] > 0
    with torch.no_grad():
        improved = mu - 0.1 * mu.grad
    after, n2 = cohort_rank_loss(lg, improved, scale, y, ok, t, g, sid)
    assert n2 == n and after < loss


def test_no_time_travel_or_cross_market_pairs():
    lg, mu, sc, y, v, t, g, sid = _sample()
    t[2:] += 86_400
    g[3] = 2
    loss, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid)
    assert n == 1 and torch.isfinite(loss)
    t[1] += 1
    zero, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid)
    assert n == 0 and float(zero.detach()) == 0.0
    zero.backward()
    assert lg.grad is not None and torch.count_nonzero(lg.grad) == 0


def test_duplicate_streams_unknown_calendar_invalid_and_tied_labels_excluded():
    lg, mu, sc, y, v, t, g, sid = _sample()
    sid[1] = sid[0]  # same instrument must not be its own ranking peer
    g[2] = 0  # the unknown group cannot provide a supervised cohort
    v[3, 0] = False
    zero, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid)
    assert n == 0 and float(zero.detach()) == 0.0
    sid[1] = "B"
    y[1] = y[0]  # no artificial direction on a draw
    zero, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid)
    assert n == 0


def test_shared_economic_id_is_not_a_rank_peer():
    lg, mu, sc, y, v, t, g, sid = _sample()
    economic = ["ONE", "ONE", "THREE", "FOUR"]
    _, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid,
                            economic_ids=economic)
    assert n == 5
    with pytest.raises(ValueError, match="economic_ids"):
        cohort_rank_loss(lg, mu, sc, y, v, t, g, sid, economic_ids=["ONE"])


def test_multi_query_mask_and_label_permutation_invariance():
    lg, mu, sc, y, v, t, g, sid = _sample()
    lg = lg.expand(-1, 2, -1)
    mu = mu.expand(-1, 2, -1)
    sc = sc.expand(-1, 2)
    y = y.expand(-1, 2).clone()
    v = v.expand(-1, 2).clone()
    v[:, 1] = False
    base, n = cohort_rank_loss(lg, mu, sc, y, v, t, g, sid)
    assert n == 6
    p = [3, 1, 0, 2]
    other, count = cohort_rank_loss(lg[p], mu[p], sc[p], y[p], v[p], t[p],
                                    g[p], [sid[i] for i in p])
    assert count == n
    torch.testing.assert_close(other, base, atol=1e-15, rtol=1e-15)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ordinary_valid_rank_preserves_legacy_value_and_parameter_gradients(dtype):
    logits = torch.tensor([[[0.1, 0.2], [0.6, -0.4]], [[0.1, 0.3], [-0.2, 0.1]]],
                          dtype=dtype, requires_grad=True)
    means = torch.tensor([[[0.2, 0.4], [0.2, -0.1]], [[-0.1, 0.05], [-0.15, 0.4]]],
                         dtype=dtype, requires_grad=True)
    log_scale = torch.nn.Parameter(torch.tensor([[0.1, 0.2], [-0.1, 0.05]], dtype=dtype))
    base = torch.tensor([[0.02, 0.03], [0.025, 0.035]], dtype=dtype)
    scales = base * log_scale.exp()
    labels = torch.tensor([[0.02, -0.03], [-0.04, 0.01]], dtype=dtype)
    valid = torch.ones_like(labels, dtype=torch.bool)

    got, count = cohort_rank_loss(logits, means, scales, labels, valid, [7, 7], [1, 1], ["A", "B"])
    expected_log = (torch.softmax(logits, dim=-1) * means).sum(dim=-1) * scales
    denominator = torch.sqrt(scales[0].square() + scales[1].square()).clamp_min(1e-8)
    margin = (expected_log[0] - expected_log[1]) / denominator
    legacy = torch.nn.functional.softplus(-(labels[0] - labels[1]).sign() * margin).sum() / count
    assert count == 2 and torch.equal(got, legacy)
    parameters = (logits, means, log_scale)
    got_grad = torch.autograd.grad(got, parameters, retain_graph=True)
    legacy_grad = torch.autograd.grad(legacy, parameters)
    assert all(torch.equal(a, b) for a, b in zip(got_grad, legacy_grad, strict=True))


@pytest.mark.parametrize("dtype, tiny", [(torch.float32, 1e-30), (torch.float64, 1e-200)])
def test_mixed_rank_pairs_keep_learned_scale_gradient_finite(dtype, tiny):
    logits = torch.zeros((2, 3, 1), dtype=dtype)
    means = torch.tensor([[[0.4], [0.4], [0.4]], [[0.1], [0.1], [0.1]]], dtype=dtype)
    log_scale = torch.nn.Parameter(torch.zeros((2, 3), dtype=dtype))
    scales = torch.tensor([[1.0, 0.0, tiny], [2.0, 0.0, tiny]], dtype=dtype) * log_scale.exp()
    labels = torch.tensor([[0.1, 0.0, 0.3], [-0.1, 0.0, 0.1]], dtype=dtype)
    valid = torch.tensor([[True, False, True], [True, False, True]])
    assert scales[0, 2] > 0 and scales[0, 2].square().item() == 0

    got, count = cohort_rank_loss(logits, means, scales, labels, valid, [7, 7], [1, 1], ["A", "B"])
    with torch.no_grad():
        denominator = torch.sqrt(scales[0].square() + scales[1].square()).clamp_min(1e-8)
        expected_log = means[..., 0] * scales
        margin = (expected_log[0] - expected_log[1]) / denominator
        legacy = torch.nn.functional.softplus(-margin[[0, 2]]).sum() / 2
    assert count == 2 and torch.equal(got, legacy)
    got.backward()
    assert torch.isfinite(log_scale.grad).all()
    assert torch.equal(log_scale.grad[:, 1], torch.zeros_like(log_scale.grad[:, 1]))
    assert (log_scale.grad[:, 0] != 0).all() and (log_scale.grad[:, 2] != 0).all()

    log_scale.grad = None
    scales = torch.zeros_like(log_scale) * log_scale.exp()
    zero, empty = cohort_rank_loss(logits, means, scales, labels, torch.zeros_like(valid), [7, 7], [1, 1], ["A", "B"])
    assert empty == 0 and zero.item() == 0.0
    zero.backward()
    assert torch.equal(log_scale.grad, torch.zeros_like(log_scale))


def test_rejects_bad_shapes_and_bad_temperatures():
    lg, mu, sc, y, v, t, g, sid = _sample()
    for x in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            cohort_rank_loss(lg, mu, sc, y, v, t, g, sid, temperature=x)
    with pytest.raises(ValueError, match="asof"):
        cohort_rank_loss(lg, mu, sc, y, v, t[:2], g, sid)
    with pytest.raises(ValueError, match="effective"):
        cohort_rank_loss(lg, mu, sc[:, :0], y, v, t, g, sid)


def test_rank_configuration_is_opt_in_and_id_neutral_at_zero():
    default = load_config()
    explicit = load_config(overrides=["train.w_rank=0"])
    candidate = load_config(overrides=["train.w_rank=0.1"])
    assert default["train"]["w_rank"] == 0.0
    assert config_hash(default) == config_hash(explicit)
    assert config_hash(default) != config_hash(candidate)
    with pytest.raises(Exception):
        load_config(overrides=["train.w_rank=-0.1"])

def test_rank_loss_trains_real_causal_cohorts(tmp_path):
    """Integration: real build_batch labels, GPU-independent backward and artifact."""
    from test_relational_training import WEIGHTS, build_store, planted_parts, self_cfg
    from rmf import trainer
    from rmf.artifact import load_artifact

    frames, recs = planted_parts(seed=19)
    store = build_store(frames, recs, "rank-cohort")
    cfg = self_cfg(str(tmp_path / "store"), **{
        "train.max_epochs": 1, "train.w_rank": 0.05,
        "data.batch": 512, "data.row_stride": 2,
    })
    report = trainer.train(cfg, tmp_path / "trained", device="cpu",
                           weights=WEIGHTS, store=store)
    assert report["history"][0]["rank_pairs_scored"] > 0
    assert load_artifact(tmp_path / "trained" / "model.rmf").configs["train"]["w_rank"] == 0.05

@pytest.mark.parametrize("tensor_count", [False, True])
def test_no_cohort_has_zero_loss_with_structural_zero_weights(tensor_count):
    logits = torch.tensor([[[0.0, -torch.inf]], [[0.0, -torch.inf]]], requires_grad=True)
    scale = torch.ones(2, 1)
    loss, count = cohort_rank_loss(logits, torch.zeros_like(logits), scale, scale, scale.bool(),
                                   [7, 8], [1, 1], ["A", "B"], return_tensor_count=tensor_count)
    assert count == 0 and loss.item() == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("tensor_count", [False, True])
def test_empty_rank_cohort_can_backpropagate_with_only_location_and_scale_trainable(tensor_count):
    loc = torch.zeros(2, 1, 1, requires_grad=True)
    scale = torch.ones(2, 1, requires_grad=True)
    loss, n = cohort_rank_loss(torch.zeros_like(loc), loc, scale, scale.detach(), scale.bool(),
                               [10, 11], [1, 1], ["A", "B"], return_tensor_count=tensor_count)
    assert n == 0 and loss.item() == 0
    loss.backward()
    assert torch.equal(loc.grad, torch.zeros_like(loc)) and torch.equal(scale.grad, torch.zeros_like(scale))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator unavailable"))])
@pytest.mark.parametrize("tensor_count", [False, True])
def test_half_precision_large_cohort_matches_float_loss_and_gradient(device, tensor_count):
    b, q = 144, 12  # 123,552 valid pairs even with small, finite observations.
    def run(dtype):
        loc = torch.zeros(b, q, 1, device=device, dtype=dtype, requires_grad=True)
        scale = torch.ones_like(loc[..., 0])
        labels = torch.arange(b, device=device, dtype=dtype)[:, None].expand_as(scale)
        result, count = cohort_rank_loss(torch.zeros_like(loc), loc, scale, labels, scale.bool(),
                                        np.zeros(b), np.ones(b), list(map(str, range(b))),
                                        return_tensor_count=tensor_count)
        return int(count), result.item(), torch.autograd.grad(result, loc)[0]
    ref_count, ref, grad = run(torch.float32)
    count, loss, actual = run(torch.float16)
    assert count == ref_count == b*(b-1)*q//2
    assert loss == pytest.approx(np.log(2), abs=5.e-7) and loss == pytest.approx(ref, abs=1.e-7)
    torch.testing.assert_close(actual, grad.half(), rtol=.002, atol=1.e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator unavailable"))])
def test_rank_projection_remains_finite_at_extreme_means_and_is_scale_stationary(dtype, device):
    limit = torch.finfo(dtype).max
    loc = torch.tensor([[[-.62*limit]], [[.62*limit]]], dtype=dtype, device=device, requires_grad=True)
    scale = torch.full((2,1), limit**.6, dtype=dtype, device=device, requires_grad=True)
    labels = torch.tensor([[1.], [-1.]], dtype=dtype, device=device)
    loss, pairs = cohort_rank_loss(torch.zeros_like(loc), loc, scale, labels, scale.bool(),
                                  [11, 11], [1, 1], ["A", "B"])
    assert pairs == 1 and loss.item()/limit == pytest.approx(.62*2**.5, rel=2e-7)
    loss.backward()
    torch.testing.assert_close(loc.grad.flatten(), loc.new_tensor([-2**-.5, 2**-.5]))
    assert torch.equal(scale.grad, torch.zeros_like(scale))


def test_wide_rank_projection_first_and_second_derivatives():
    from rmf.rank_loss import _WideRankProjection

    inputs = tuple(torch.tensor([v], dtype=torch.float64, requires_grad=True) for v in (.7, -.37, 1.2, .61))
    assert torch.autograd.gradcheck(_WideRankProjection.apply, inputs, check_forward_ad=True,
                                    check_batched_grad=True, check_batched_forward_grad=True)
    assert torch.autograd.gradgradcheck(_WideRankProjection.apply, inputs)
