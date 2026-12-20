"""Core upgrades (opt-in): Muon/AdamW hybrid optimizer, CosDir / GMADL direction losses with learnable
uncertainty weighting, DoRA (weight-decomposed LoRA) for the incremental update. Defaults stay hash-neutral."""
from __future__ import annotations

import copy

import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import config as C
from rmf.optim_muon import MuonHybrid, newton_schulz, split_muon_groups

NEW_TRAIN = ("optimizer", "muon_momentum", "muon_ns_steps", "muon_min_dim", "w_cosdir", "w_gmadl", "gmadl_a",
             "gmadl_b", "dir_uncertainty_weighting", "peft_mode")


def test_new_keys_are_hash_neutral_defaults():
    d = C.load_config()
    stripped = copy.deepcopy(d)
    for k in NEW_TRAIN:
        assert d["train"][k] == C.HASH_NEUTRAL_DEFAULTS["train." + k]
        stripped["train"].pop(k)
    assert d["update"]["peft_mode"] == C.HASH_NEUTRAL_DEFAULTS["update.peft_mode"] == "lora"
    stripped["update"].pop("peft_mode")
    assert C.config_hash(d) == C.config_hash(stripped)
    from rmf.trainer import OPTIONAL_TRAIN_ARTIFACT_DEFAULTS
    assert all(OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k] == d["train"][k] for k in NEW_TRAIN)


def test_newton_schulz_orthogonalises_and_muon_routes_and_learns():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(48, 24, generator=g, dtype=torch.float64) @ torch.diag(torch.logspace(-1, 0, 24, dtype=torch.float64))
    sv = torch.linalg.svdvals(newton_schulz(x, 5))
    assert float(sv.min()) > 0.5 and float(sv.max()) < 1.3        # the quintic NS band (not exactly 1 by design)
    net = torch.nn.Sequential(torch.nn.Embedding(10, 32), torch.nn.Linear(32, 32), torch.nn.Linear(32, 4))
    groups = split_muon_groups(net.parameters(), net, min_dim=16)
    mu = {id(p) for gr in groups if gr["muon"] for p in gr["params"]}
    assert mu == {id(net[1].weight)}                              # Linear(32, 4) is below min_dim: AdamW
    assert id(net[0].weight) not in mu and id(net[1].bias) not in mu
    # the AdamW slots are torch.optim.AdamW bit for bit
    p1 = torch.nn.Parameter(torch.randn(7, generator=g))
    p2 = torch.nn.Parameter(p1.detach().clone())
    o1, o2 = MuonHybrid([p1], lr=1e-2, weight_decay=0.1), torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.1,
                                                                             foreach=False)
    for i in range(5):
        for p, o in ((p1, o1), (p2, o2)):
            o.zero_grad()
            ((p - i) ** 2).sum().backward()
            o.step()
    assert torch.allclose(p1, p2, rtol=0, atol=1e-7)
    # Muon fits a small linear regression
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 32, bias=False)
    xb, W = torch.randn(256, 32), torch.randn(32, 32) / 6
    yb = xb @ W.t()
    opt = MuonHybrid(split_muon_groups(lin.parameters(), lin), lr=0.02, weight_decay=0.0)
    l0 = float(((lin(xb) - yb) ** 2).mean())
    for _ in range(100):
        opt.zero_grad()
        loss = ((lin(xb) - yb) ** 2).mean()
        loss.backward()
        opt.step()
    assert float(loss) < 0.2 * l0 and "momentum_buffer" in opt.state[lin.weight]


def test_dora_is_identity_at_init_and_merges_and_restores():
    from rmf.adapt_layers import LoRAHooks
    torch.manual_seed(1)
    net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
    x = torch.randn(5, 8)
    ref = net(x).detach()
    lo = LoRAHooks(net, 2, dora=True)
    assert torch.allclose(net(x), ref, atol=1e-6)
    assert len(lo.params()) == 6 and all(n.startswith("lora:") for n, _ in lo.named_params())
    with torch.no_grad():
        for _, _, A, B in lo.mods:
            B.normal_()
        for v in lo.mag.values():
            v.mul_(1.3)
    out = net(x).detach()
    st = lo.state()
    sd = {k: v.clone() for k, v in net.state_dict().items()}     # merged weights through the state-dict hook
    plain = copy.deepcopy(net)
    for m in plain:
        m._forward_hooks.clear()
        m._state_dict_hooks.clear()
        m._load_state_dict_pre_hooks.clear()
    plain.load_state_dict(sd)
    assert torch.allclose(plain(x), out, atol=1e-5)
    with torch.no_grad():
        for _, _, A, B in lo.mods:
            B.zero_()
    lo.load_state(st)
    assert torch.allclose(net(x), out, atol=1e-6)
    lo.merge()
    assert torch.allclose(net(x), out, atol=1e-5)
    with pytest.raises(ValueError):
        LoRAHooks(copy.deepcopy(plain), 2).load_state(st)        # a DoRA state does not load into plain LoRA


def test_muon_direction_losses_uw_and_dora_update_train_and_resume(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.artifact import load_artifact
    store, _ = v2_store
    kw = dict(train__optimizer="muon_hybrid", train__w_cosdir=0.1, train__w_gmadl=0.1,
              train__dir_uncertainty_weighting=True)
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "m", device="cpu", weights=V2_WEIGHTS,
                        store=store)
    assert res["model_id"]
    ck = torch.load(tmp_path / "m" / "last.pt", weights_only=False)
    assert torch.isfinite(ck["dir_uw"]).all() and bool((ck["dir_uw"][:2] != 0.0).all())   # [cosdir, gmadl, grpo]
    assert float(ck["dir_uw"][2]) == 0.0                                                    # GRPO off: untouched
    assert any("momentum_buffer" in s for s in ck["optimizer"]["state"].values())
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                       store=store, resume=True)
    assert rr["model_id"] == res["model_id"]
    init = load_artifact(tmp_path / "m" / "model.rmf").tensors
    d = trainer.train(_train_cfg(mode="self", epochs=1, train__lora_rank=2, train__peft_mode="dora"),
                      tmp_path / "dora", device="cpu", weights=V2_WEIGHTS, store=store, init_tensors=init)
    assert d is not None
    cd = torch.load(tmp_path / "dora" / "last.pt", weights_only=False)
    assert "m" in cd["lora_state"]
