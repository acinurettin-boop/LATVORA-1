"""Regression tests for direction learning, masked components and scoring."""
import numpy as np
import pytest
import torch

from rmf import direction_intelligence as di
from rmf.trainer import _direction_bce


def test_empty_direction_slice_is_serializable_and_flat_labels_are_still_scored():
    import json

    with np.errstate(all="raise"):
        empty = di.direction_metrics([], [], p0=[])
        flat = di.direction_metrics([.5], [False], [False], p0=.8)
    assert empty["support"] == flat["support"] == "NO_SUPPORT"
    assert empty["n"] == 0 and flat["n"] == 1
    for key in ("p0_brier", "brier3", "up_brier_unconditional"):
        assert empty[key] is None
    json.dumps(empty, allow_nan=False)
    assert flat["p0_brier"] == pytest.approx(.04)
    assert flat["brier3"] == pytest.approx(.06)
    assert flat["up_brier_unconditional"] == pytest.approx(.01)


def _data(dtype):
    return dict(xo=torch.arange(5.).reshape(-1, 1), xe=torch.ones(5, 1), cell=torch.zeros(5, dtype=torch.long),
                base_q=torch.tensor([-3., 0., 4., 2., 1.]), base_p0=torch.zeros(5),
                moved=torch.tensor([0, 1, 1, 0, 1], dtype=dtype), up=torch.tensor([0, 1, 0, 0, 1], dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bool])
def test_sign_selection_scores_only_moving_rows(dtype):
    d = _data(dtype)
    history = di.fit_dic(di.DICNet(1, 1), d, d, mode="sign", epochs=1)
    assert history[0]["selection"] == pytest.approx(np.logaddexp(0., [0., 4., -1.]).mean())


@pytest.mark.parametrize("mode", ["sign", "kernel", "head"])
def test_parent_is_frozen_even_for_differentiable_inputs(mode):
    d = _data(torch.bool)
    parent = torch.tensor(1., requires_grad=True)
    for k in ("xo", "xe", "base_q", "base_p0"):
        d[k] = d[k] * parent
    net = di.DICNet(1, 1)
    di.fit_dic(net, d, d, mode=mode, epochs=2, batch=2)
    assert parent.grad is None


@pytest.mark.parametrize("key,value", [("moved", 2.), ("up", float("nan")), ("up", -.5),
                                        ("base_q", float("nan")), ("cell", -1)])
def test_malformed_targets_rejected_before_optimizer_step(key, value):
    d = _data(torch.float32)
    d[key][2] = value
    net = di.DICNet(1, 1)
    state = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(ValueError):
        di.fit_dic(net, d, _data(torch.bool), epochs=1, batch=1)
    for k, v in net.state_dict().items():
        assert torch.equal(v, state[k])


def test_unscored_flat_logits_do_not_contaminate_training():
    d = _data(torch.bool)
    d["base_q"][~d["moved"]] = torch.nan
    for mode in ("sign", "kernel", "head"):
        h = di.fit_dic(di.DICNet(1, 1), d, d, mode=mode, epochs=2)
        assert all(np.isfinite(e["selection"]) for e in h)


def test_direction_endpoints_preserve_ranking_and_exact_brier():
    m = di.direction_metrics([0., 1e-20, 1.], [0, 1, 1])
    assert m["auc"] == 1. and m["average_precision_down"] == 1.
    perfect = di.direction_metrics([0., 1.], [0, 1], clim=[0., 1.])
    assert perfect["brier"] == perfect["brier_clim"] == 0.
    assert perfect["brier_skill"] is None
    assert perfect["logloss"] == perfect["logloss_clim"] == 0.
    assert perfect["slope"] is None


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_invalid_climatology_rejected(bad):
    with pytest.raises(ValueError):
        di.direction_metrics([.1, .8], [0, 1], clim=bad)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_inactive_gmm_component_has_no_direction_gradient(device):
    logits = torch.tensor([[0., -torch.inf]], device=device, requires_grad=True)
    mu = torch.tensor([[0., torch.nan]], device=device, requires_grad=True)
    sigma = torch.tensor([[1., 0.]], device=device)
    loss = _direction_bce(logits, mu, sigma, mu.new_ones(1))
    loss.sum().backward()
    assert loss.item() == pytest.approx(np.log(2.))
    assert mu.grad[0, 1] == 0 and mu.grad[0, 0].item() == pytest.approx(-np.sqrt(2. / np.pi))
    assert torch.isfinite(logits.grad).all()


def test_pairing_handles_object_event_keys_and_cannot_coerce_integers_to_strings():
    keys = np.array([["A", 1], ["B", 2]], dtype=object)
    r = di.paired_block_diff([1., 2.], [2., 1.], [1, 2], keys=keys, keys_b=keys[::-1])
    assert r["lo"] == r["hi"] == 0.
    with pytest.raises(ValueError):
        di.paired_block_diff([1., 2.], [2., 1.], [1, 2], keys=[("A", 1), ("B", 2)],
                             keys_b=[("B", "2"), ("A", "1")])


@pytest.mark.parametrize("kw", [{"block_len": 1.9}, {"n_boot": True}, {"keys": 1}, {"keys": [np.nan, 2]}])
def test_invalid_paired_metadata_is_not_silently_rounded_or_mispaired(kw):
    with pytest.raises(ValueError):
        di.paired_block_diff([1., 2.], [2., 1.], [1, 2], **kw)


@pytest.mark.parametrize("length", [1, 7])
def test_chunked_paired_bootstrap_retains_seeded_draws(length):
    n, draws = 1031, 1024
    x = np.sin(np.arange(n))
    starts = np.random.default_rng(11).integers(n, size=(draws, (n + length - 1) // length))
    ix = ((starts[:, :, None] + np.arange(length)) % n).reshape(draws, -1)[:, :n]
    low, high = np.quantile(x[ix].mean(1), [.025, .975])
    r = di.paired_block_diff(x, np.zeros(n), np.arange(n), n_boot=draws, seed=11, block_len=length)
    assert (r["lo"], r["hi"]) == (low, high)


@pytest.mark.parametrize("p,ref", [([-.1], [.5]), ([.5], [1.1])])
def test_centered_direction_rejects_invalid_probabilities(p, ref):
    with pytest.raises(ValueError):
        di.centred_direction_call(p, ref)
