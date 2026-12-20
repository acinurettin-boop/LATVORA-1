"""Core audit: the eight model-core defects found with live PyTorch probes, fixed in place.

1. cohort fusion reads exactly the peers every other context path reads (ctx_valid & ~econ_excl & observed, context
   dropout) and never runs in self mode: invalid / excluded peers or self mode give the zero-peer output bit for bit;
2. LoRA x EMA / grad clip / EWC / resume: the EMA shadow moves with the merged LoRA weights, clipping covers the LoRA
   gradients, the EWC penalty sees the deltas, and an interrupted + resumed fit equals the uninterrupted one;
3. ModernTCN reaches the first bar of its documented receptive field and holds masked bars at 0; the closed-form size
   equals the built network; the patch encoder is causal (no later patch reaches an earlier bar's sequence output);
4. head_scale="unit" renormalisation keeps sigma >= sigma_floor and |E[z]| <= mu_bound; the learned tail keeps the
   mixture mean; the opt-in heads start differently for different seeds.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_models import CAT_V, F_DIM, S_DIM, make_batch, small_cfg, to_torch


def _live(net, seed=0, scale=0.5):
    """Make the zero-initialised opt-in outputs non-zero so the paths are observable."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        mods = [net.regime_mod.gate] + list(net.regime_mod.experts.experts)
        if net.cohort_mod is not None:
            mods.append(net.cohort_mod.isf.out)
        for m in mods:
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return net


def _fwd(net, batch):
    with torch.no_grad():
        out = net(to_torch(batch, "cpu"))
    return {k: out[k].clone() for k in ("logits", "mu", "sigma")}


def _equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_cohort_fusion_reads_only_the_valid_peers_and_never_in_self_mode():
    from rmf.models.net import Net
    torch.manual_seed(0)
    net = _live(Net(small_cfg(regime_head=True, cohort_fusion=True)).eval())
    batch = make_batch(seed=4, p_valid=1.0, p_excl=0.0)

    def without_cohort(b):
        mod, net.cohort_mod = net.cohort_mod, None
        try:
            return _fwd(net, b)
        finally:
            net.cohort_mod = mod
    assert not _equal(_fwd(net, batch), without_cohort(batch))          # valid peers do reach the fusion
    for key, value in (("ctx_valid", False), ("econ_excl", True)):
        b = dict(batch)
        b[key] = np.full_like(batch[key], value)
        if key == "econ_excl":
            b["n_pooled"] = np.zeros_like(batch["n_pooled"])
        assert _equal(_fwd(net, b), without_cohort(b)), key            # bit-equal to the zero-peer output
    with net.mode_context("self"):
        assert _equal(_fwd(net, batch), without_cohort(batch))
    one = dict(batch)                                                   # only peer 0 valid: the others are never read
    one["ctx_valid"] = np.zeros_like(batch["ctx_valid"])
    one["ctx_valid"][:, 0] = True
    noisy = dict(one)
    noisy["ctx_x"] = batch["ctx_x"].copy()
    noisy["ctx_x"][:, 1:] = np.random.default_rng(9).normal(size=noisy["ctx_x"][:, 1:].shape).astype(np.float32)
    assert _equal(_fwd(net, one), _fwd(net, noisy))


@pytest.mark.parametrize("joint", [False, True])
def test_lora_with_ema_clip_ewc_and_resume(v2_store, tmp_path, monkeypatch, joint):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import adapt_layers, trainer
    from rmf.artifact import load_artifact
    store, _ = v2_store
    parent = trainer.train(_train_cfg(mode="self", epochs=1), tmp_path / "parent", device="cpu", weights=V2_WEIGHTS,
                           store=store)
    assert parent["model_id"]
    init = load_artifact(tmp_path / "parent" / "model.rmf").tensors
    cfg = _train_cfg(mode="self", epochs=2, train__lora_rank=2, train__ema_decay=0.9, train__ewc_lambda=10.0,
                     train__ewc_batches=2, train__grad_clip=0.05, train__lr=3e-3, train__dir_uw_joint=joint)
    seen = {"ema": [], "clip": [], "ewc": []}
    upd = trainer.WeightEMA.update

    def ema_update(self, net, extra=None, **kwargs):
        if extra:
            k = sorted(extra)[0]
            seen["ema"].append((self.shadow[k].clone() if not seen["ema"] else None, k))
        upd(self, net, extra, **kwargs)
        if extra:
            seen["ema_last"] = (self.shadow[k].clone(), k)
    monkeypatch.setattr(trainer.WeightEMA, "update", ema_update)
    clip = trainer.clip_grad_norm_stable_

    def clip_spy(params, max_norm, *a, **kw):
        params = list(params)
        out = clip(params, max_norm, *a, **kw)
        lo = next(iter(adapt_layers._LORA.values()), None)
        if lo is not None:
            ids = {id(p) for p in params}
            lp = [p for p in lo.params() if p.grad is not None]
            tot = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params if p.grad is not None))
            seen["clip"].append((all(id(p) in ids for p in lo.params()), bool(lp), float(tot), float(max_norm)))
        return out
    monkeypatch.setattr(trainer, "clip_grad_norm_stable_", clip_spy)
    pen = adapt_layers.ewc_penalty

    def ewc_spy(*a, **kw):
        v = pen(*a, **kw)
        seen["ewc"].append(float(v.detach()))
        return v
    monkeypatch.setattr(adapt_layers, "ewc_penalty", ewc_spy)
    full = trainer.train(cfg, tmp_path / "full", device="cpu", weights=V2_WEIGHTS, store=store, init_tensors=init)
    first, key = seen["ema"][0]
    last, key2 = seen["ema_last"]
    assert key == key2 and not torch.equal(first, last)                 # the shadow follows the merged LoRA weight
    assert len(seen["ema"]) >= 3
    assert seen["clip"] and all(inc and has for inc, has, _, _ in seen["clip"])
    assert max(seen["ewc"]) > 0.0                                       # the deltas are penalised
    assert not adapt_layers._LORA                                       # merged before save
    # interrupted after epoch 1, resumed: the same final state as the uninterrupted fit (a warm start that never beats
    # its parent writes no model.rmf, so last.pt -- weights, LoRA factors, EMA shadow -- is compared)
    trainer.train(cfg, tmp_path / "res", device="cpu", weights=V2_WEIGHTS, store=store, init_tensors=init,
                  hooks={"stop_after_epoch": 1})
    res = trainer.train(cfg, tmp_path / "res", device="cpu", weights=V2_WEIGHTS, store=store, init_tensors=init,
                        resume=True)
    c_full, c_res = (torch.load(tmp_path / d / "last.pt", weights_only=False) for d in ("full", "res"))
    assert c_full["lora_state"] is not None and int(c_full["state"]["epoch"]) == int(c_res["state"]["epoch"])

    def flat(obj, pre=""):
        if isinstance(obj, torch.Tensor):
            yield pre, obj
        elif isinstance(obj, dict):
            for k in obj:
                yield from flat(obj[k], f"{pre}/{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from flat(v, f"{pre}/{i}")
    for part in (("model", "lora_state", "ema", "dir_uw") if joint else ("model", "lora_state", "ema")):
        a, b = dict(flat(c_full[part])), dict(flat(c_res[part]))
        assert a.keys() == b.keys() and a, part
        for k in a:
            assert torch.equal(a[k], b[k]), (part, k)
    assert res["model_id"] == full["model_id"]


def test_lora_clipping_bounds_the_lora_gradients():
    """``train_ps`` (net parameters + LoRA tensors) is what the trainer clips: the LoRA gradients end inside max_norm."""
    from rmf.adapt_layers import LoRAHooks
    from rmf.gradient_clip import clip_grad_norm_stable_
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    lo = LoRAHooks(net, rank=2, seed=3)
    lo.freeze_base()
    with torch.no_grad():
        for p in lo.params():
            p.add_(torch.randn_like(p))
    (net(torch.randn(32, 4) * 50).pow(2).sum()).backward()
    ps = list(net.parameters()) + lo.params()
    before = torch.sqrt(sum((p.grad ** 2).sum() for p in lo.params()))
    assert before > 1.0
    clip_grad_norm_stable_(ps, 0.5)
    after = torch.sqrt(sum((p.grad ** 2).sum() for p in ps if p.grad is not None))
    assert after <= 0.5 * (1 + 1e-5)
    lo.merge()


def test_moderntcn_field_mask_and_size_and_patch_causality():
    from rmf.models.encoder_patch import PatchEncoder
    from rmf.models.scale_encoder import ScaleEncoder, _ModernTCNTrunk
    from test_sizing import build, core_net
    from rmf import sizing as Z
    torch.manual_seed(0)
    dil = (1, 2, 4, 8, 16, 32)
    enc = ScaleEncoder(6, 0, kind="moderntcn", width=8, depth=1, kernel=3, dilations=dil)
    assert enc.receptive_field == 127 and enc.covers(127)
    trunk = _ModernTCNTrunk(6, 8, 1, 3, dil, 0.0, [0.0]).eval()
    x = torch.randn(2, 127, 6, requires_grad=True)
    mask = torch.ones(2, 127, dtype=torch.bool)
    trunk(x, mask).sum().backward()
    assert float(x.grad[:, 0].abs().sum()) > 0.0                        # the first bar of the field is read
    mask[:, -1] = False                                                 # a masked last bar: nothing leaks out
    assert torch.equal(trunk(x.detach(), mask), torch.zeros(2, 8))
    net, dims = core_net("SELF", 86400.0, None, scale_encoder="moderntcn", scale_encoder_width=8,
                         scale_encoder_depth=2, scale_encoder_kernel=3)
    assert Z.net_count(net, dims) == build(net, dims).n_params()
    assert build(net, dims).param_report()["parts"] == Z.net_parts(net, dims)
    cfg = small_cfg(encoder="patch", dropout=0.0)
    pe = PatchEncoder(cfg).eval()
    xb = torch.randn(3, 32, F_DIM)
    mb = torch.ones(3, 32, dtype=torch.bool)
    mb[0, :5] = False
    q = torch.randn(3, S_DIM)
    cat = torch.stack([torch.randint(0, v, (3,)) for v in CAT_V], 1)
    with torch.no_grad():
        _, seq = pe.forward_seq(xb, mb, q, cat)
        x2 = xb.clone()
        x2[:, 8:] = torch.randn_like(x2[:, 8:]) * 5
        _, seq2 = pe.forward_seq(x2, mb, q, cat)
    assert torch.isfinite(seq).all() and torch.equal(seq[:, :8], seq2[:, :8])   # the past never reads the future
    assert not torch.equal(seq[:, 8:], seq2[:, 8:])


def test_unit_renormalisation_bounds_learned_tail_mean_and_seeded_heads():
    from rmf.models.net import Net
    from rmf.models.tailguard import LearnedTail
    torch.manual_seed(0)
    net = Net(small_cfg(sigma_floor=0.15, mu_bound=0.6)).eval()
    net.cfg = dataclasses.replace(net.cfg, head_scale="unit")
    g = torch.Generator().manual_seed(1)
    b, q, k = 5, 3, 4
    out = {"logits": torch.randn(b, q, k, generator=g), "mu": torch.randn(b, q, k, generator=g) * 0.3 + 1.5,
           "sigma": torch.rand(b, q, k, generator=g) * 0.2 + 0.15, "scale_mult": torch.ones(b, q)}
    r = net._renormalise_unit(dict(out))
    w = torch.softmax(r["logits"], -1)
    assert float(r["sigma"].min()) >= 0.15 - 1e-7
    assert float((w * r["mu"]).sum(-1).abs().max()) <= 0.6 + 1e-6
    var = (w * (r["sigma"] ** 2 + r["mu"] ** 2)).sum(-1) - (w * r["mu"]).sum(-1) ** 2
    assert torch.allclose(var, torch.ones_like(var), atol=0.05)
    w0 = torch.softmax(out["logits"], -1)
    sd0 = ((w0 * (out["sigma"] ** 2 + out["mu"] ** 2)).sum(-1) - (w0 * out["mu"]).sum(-1) ** 2).sqrt()
    assert torch.allclose(r["scale_mult"], sd0, rtol=1e-4)              # the width went into scale_mult
    lt = LearnedTail(k)
    lg, mu, sg = out["logits"], out["mu"], out["sigma"]
    ol, om, _, _, _ = lt(lg, mu, sg, torch.full((b, q), 3.0))
    before = (torch.softmax(lg, -1) * mu).sum(-1)
    after = (torch.softmax(ol, -1) * om).sum(-1)
    assert torch.allclose(before, after, atol=1e-5)                     # E[Y] kept (no location shrink)
    a = Net(small_cfg(regime_head=True, cohort_fusion=True, external_families=["perp"]), seed=11)
    b2 = Net(small_cfg(regime_head=True, cohort_fusion=True, external_families=["perp"]), seed=23)
    for m in ("regime_mod.inp.weight", "cohort_mod.isf.ind", "ext_mod.inp.weight"):
        pa, pb = dict(a.named_parameters())[m], dict(b2.named_parameters())[m]
        assert not torch.equal(pa, pb), m
