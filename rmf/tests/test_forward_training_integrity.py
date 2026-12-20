"""Independent forward calls, correct training counters, and stiff tail gradients."""
import math
from statistics import NormalDist

import pytest
import torch

from rmf import trainer, dist
from rmf.models.net import Net
from test_core_audit_20261206 import _equal, _fwd, _live
from test_models import make_batch, small_cfg
from test_latvora_v2 import async_world, v2_store, _train_cfg, WEIGHTS  # noqa: F401


def test_single_mature_label_cannot_generate_a_correlation_gradient():
    p = torch.zeros(2, requires_grad=True)
    loss = trainer._ic_term(p, torch.tensor([.01, .4]), torch.tensor([1.,0.]))
    assert loss.item() == 0.
    assert not torch.autograd.grad(loss, p)[0].any()


def test_interleaved_forward_cannot_overwrite_peer_exclusions(monkeypatch):
    torch.manual_seed(0)
    net = _live(Net(small_cfg(regime_head=True, cohort_fusion=True)).eval())
    visible = make_batch(seed=4, p_valid=1., p_excl=0.)
    hidden = make_batch(seed=4, p_valid=1., p_excl=1.)
    expected = _fwd(net, visible)
    assert not _equal(expected, _fwd(net, hidden))
    # Force B to run between the core and readout of A, without relying on thread timing.
    core = net._forward_core
    def interleave(*args, **kwargs):
        out = core(*args, **kwargs)
        monkeypatch.setattr(net, "_forward_core", core)
        _fwd(net, hidden)
        return out
    monkeypatch.setattr(net, "_forward_core", interleave)
    assert _equal(expected, _fwd(net, visible))


def test_no_context_release_keeps_cohort_disabled(async_world):
    from test_pooled import _net, _tb, POOLED
    net = _live(_net(async_world, **POOLED, mode="relational", context_pool="none",
                     cohort_fusion=True, regime_head=True, cross_channel=False))
    batch = _tb(async_world)
    seen = []
    net.cohort_mod.register_forward_hook(lambda m, args, out: seen.append(args[-1]))
    net(batch)
    assert not seen


def test_checkpoint_and_bf16_compose(v2_store, tmp_path, monkeypatch):
    from torch.utils import checkpoint as cp
    calls = []
    impl = cp.checkpoint
    def spy(*args, **kw):
        calls.append(torch.is_autocast_enabled("cpu"))
        return impl(*args, **kw)
    monkeypatch.setattr(cp, "checkpoint", spy)
    for enabled in (False, True):
        cfg = _train_cfg(mode="self", epochs=1, train__amp="bf16", train__grad_checkpoint=enabled)
        trainer.train(cfg, tmp_path/str(enabled), device="cpu", weights=WEIGHTS, store=v2_store[0])
        if not enabled:
            assert not calls
    assert calls and all(calls)
    a,b = [torch.load(tmp_path/str(key)/"last.pt",weights_only=True)["model"] for key in (False, True)]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_in_epoch_cohort_counters_survive_resume(v2_store, tmp_path):
    from rmf.controls import TrainingStopped
    cfg = _train_cfg(mode="self", epochs=1, train__rank_require_cohorts=True,
                     train__temporal_batches=True, train__ckpt_every_steps=1)
    kw = dict(device="cpu", weights=WEIGHTS, store=v2_store[0])
    def pause(step):
        if step == 3:
            raise TrainingStopped("pause", resumable=True)
    full = trainer.train(cfg, tmp_path/"a", **kw)
    with pytest.raises(TrainingStopped):
        trainer.train(cfg, tmp_path/"b", hooks={"step_end":pause}, **kw)
    restored = trainer.train(cfg, tmp_path/"b", resume=True, **kw)
    for key in ["rank_active_batch_frac", "mean_cohort_size"]:
        assert full["history"][0][key] == restored["history"][0][key]
    assert full["model_id"] == restored["model_id"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable")
def test_fisher_and_sam_do_not_add_phantom_rank_pairs(v2_store, tmp_path):
    from rmf.artifact import load_artifact
    kw = dict(device="cuda", weights=WEIGHTS, store=v2_store[0])
    def cfg(**args):
        return _train_cfg(mode="self", epochs=1, device__name="cuda", train__w_rank=.05, train__temporal_batches=True,
                          train__rank_batch_repair=True, **args)
    plain = trainer.train(cfg(), tmp_path/"parent", **kw)
    initial = load_artifact(tmp_path/"parent/model.rmf").tensors
    sam = trainer.train(cfg(train__sam_rho=.05), tmp_path/"sam", **kw)
    ewc = trainer.train(cfg(train__ewc_lambda=.5, train__ewc_batches=1), tmp_path/"ewc", init_tensors=initial, **kw)
    pairs = [r["history"][0]["rank_pairs_scored"] for r in (plain, sam, ewc)]
    assert pairs[0] > 0 and pairs[0] == pairs[1] == pairs[2]


def test_narrow_tail_score_and_gradient():
    mu = torch.tensor([[3.], [-3.]], dtype=torch.float64, requires_grad=True)
    sd = torch.full_like(mu, .01, requires_grad=True)
    y = torch.zeros(2, dtype=torch.float64)
    score = dist.gmm_twcrps(torch.zeros_like(mu), mu, sd, y)
    gm, gs = torch.autograd.grad(score.sum(), (mu, sd))
    expected = 3. - NormalDist().inv_cdf(.95) - .01/math.sqrt(math.pi)
    torch.testing.assert_close(score, torch.full_like(y, expected), atol=1e-9, rtol=0)
    torch.testing.assert_close(gm, mu.sign(), atol=1e-8, rtol=0)
    torch.testing.assert_close(gs, torch.full_like(sd, -1/math.sqrt(math.pi)), atol=1e-7, rtol=0)


def test_tail_gradients_with_a_mixture_and_a_large_shock():
    from scipy.integrate import quad
    from scipy.special import ndtr
    logits = torch.tensor([[.3, -.1]], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([[2.45, -.02]], dtype=torch.float64, requires_grad=True)
    sd = torch.tensor([[.002, 1.33]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([72.], dtype=torch.float64, requires_grad=True)
    w = logits.detach().softmax(-1).numpy()[0]
    def cdf(t):
        return w[0]*ndtr((t-2.45)/.002) + w[1]*ndtr((t+.02)/1.33)
    r = NormalDist().inv_cdf(.95)
    expected = quad(lambda t: cdf(t)**2, -math.inf, -r)[0]
    expected += quad(lambda t: cdf(t)**2, r, 72., points=[2.43,2.45,2.47])[0]
    score = dist.gmm_twcrps(logits, mu, sd, y)
    assert score.item() == pytest.approx(expected, abs=1e-8)
    assert torch.autograd.gradcheck(dist.gmm_twcrps, (logits, mu, sd, y), atol=1e-6)


def test_tied_scores_are_one_isotonic_constraint():
    from rmf.isotonic import IsotonicProbability, corp_brier
    for labels in ([0.,1.,0.], [1.,0.,0.]):
        p = [.5,.5,.7]
        fit = IsotonicProbability.fit(p, labels)
        assert fit.apply(p) == pytest.approx([1/3]*3)
        assert corp_brier(p,labels)["dsc"] == pytest.approx(0.)


def test_return_patch_reductions_keep_finite_half_precision_gradients():
    from rmf.models.scale_encoder import return_patches
    x = torch.full((2,64,1), -32., dtype=torch.float16)
    x[1] = torch.nan
    x.requires_grad_()
    mask = torch.isfinite(x[...,0])
    v, flags = return_patches(x,mask,64)
    assert v.dtype == x.dtype and flags.tolist() == [[True],[False]]
    assert v[0,0].tolist() == pytest.approx([-256.,math.log1p(1024),math.log1p(1024),1.], rel=.001)
    assert not v[1].any()
    v.sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[1].any()


def test_checkpoint_recomputation_does_not_retain_kl_graph(tmp_path, v2_store):
    cfg = _train_cfg(mode="self", epochs=1, net__scale_nrm_agg=True, train__w_nrm_kl=.01,
                     train__ema_decay=.99, train__grad_checkpoint=True)
    report = trainer.train(cfg, tmp_path/"kl", device="cpu", weights=WEIGHTS, store=v2_store[0])
    assert math.isfinite(report["selection"]["raw_score"])


@pytest.mark.parametrize("mature", [False, True])
def test_horizon_support_normalizes_fractional_mass(mature):
    from rmf.horizon_loss import horizon_loss_mean
    data = torch.tensor([[2., float("nan")]], requires_grad=True)
    q = torch.tensor([[[0.,21.],[0.,1.]]])
    loss = horizon_loss_mean(data, torch.tensor([[mature,False]]), q, support=(1.,32.))
    assert loss.item() == (2. if mature else 0.)
    loss.backward()
    assert data.grad.tolist() == [[float(mature),0.]]


def test_path_labels_ignore_unreachable_horizons(async_world, monkeypatch):
    import numpy as np
    from rmf.sampler import build_batch
    from test_latvora_v2 import _items
    orig = np.arange
    def guarded(*args, **kwargs):
        if len(args) >= 2 and args[0] == 1 and args[1] > 100_000:
            raise AssertionError("temporary allocation proportional to an unreachable horizon")
        return orig(*args, **kwargs)
    monkeypatch.setattr(np, "arange", guarded)
    w = async_world
    items = _items(w)
    out = build_batch(w.prepared, items, w.panel, [1,0], [3,10**9], w.dcfg, exit_before_ns=None,
                      label_cfg=w.lcfg, path_labels=True)
    assert out["y_valid"][:,0].any() and not out["y_valid"][:,1].any()
    assert not out["mae"][:,1].any()
    for (sid,k,_), row, valid in zip(items, out["mae"], out["y_valid"]):
        if valid[0]:
            logc = w.prepared.streams[sid].logc
            assert row[0] == pytest.approx(min(logc[k+1:k+5]) - logc[k+1])
