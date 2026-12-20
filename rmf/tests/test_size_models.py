"""Sized LATVORA-1 networks (``rmf/sizing.py``, ``rmf/profiles.py``).  Synthetic batches, no data, no
training run.  Sizes are OPT-IN: the release default is the measured core (``tests/test_profiles.py``).

For SELF and REL at the core, about 1e6 (the width ``w1024`` and the count ``1m``), about 1e7, an odd target (2.5e6) and
small ones, under both policies (``width``: the scale MLP's width; ``balanced``: a scale encoder), with and without the
relational hidden term:

* plan -> build -> the real count equals the closed form part by part and is within 2 % of a count target;
* forward: finite at several batch sizes and window lengths; backward: a finite gradient on every parameter; after the
  zero-initialised read-outs are perturbed, a NON-ZERO gradient on every parameter (no dead parameter) -- except row 0
  (the UNKNOWN market) of the code-indexed relational tensors, which is never read by construction;
* a few optimiser steps lower the loss; a parameter update, saved and reloaded, continues bit-equal (network-level
  checkpoint / resume; the trainer's own resume is in ``test_size_lifecycle.py``);
* artifact save -> load -> bit-equal outputs; the same seed gives the same tensors;
* a REL network of any size without peers / for a market that was not admitted IS its SELF parent, bit for bit;
* CPU always, and ``cuda`` by the repository's convention (``resolve_device("cuda")``: no fallback, no skip).
"""
from __future__ import annotations

import io

import numpy as np
import pytest
import torch

from rmf import profiles as P
from rmf import sizing as Z
from rmf import trainer
from rmf.artifact import KIND_NET, load_artifact, make_scope, save_artifact
from rmf.calibration import calibration_version, identity_calibration
from rmf.device import resolve_device
from rmf.models.net import Net, NetConfig, load_parent_tensors
from rmf.synthetic import batch_loss, random_batch

BAR = 3600.0
SRC = {900.0: "fine"}                      # the measured hourly binding: the 15-minute realised variance (n_q = 16)
OUT = ("logits", "mu", "sigma", "scale_mult")
# name -> (variant, size, policy, rel_size)
CASES = {
    "self_core": ("SELF", None, None, None),
    "self_w1024": ("SELF", "w1024", None, None),
    "self_1m": ("SELF", "1m", None, None),
    "self_2.5m": ("SELF", 2_500_000, None, None),
    "self_10m": ("SELF", "10m", None, None),
    "self_20k": ("SELF", 20_000, None, None),
    "self_1m_balanced": ("SELF", "1m", "balanced", None),
    "self_2.5m_balanced": ("SELF", 2_500_000, "balanced", None),
    "self_10m_balanced": ("SELF", "10m", "balanced", None),
    "self_40k_balanced": ("SELF", 40_000, "balanced", None),
    "self_1m_tcn": ("SELF", "1m", {"allocation": "balanced", "encoder_kind": "tcn"}, None),
    "self_1m_gru": ("SELF", "1m", {"allocation": "balanced", "encoder_kind": "gru"}, None),
    "self_1m_summary": ("SELF", "1m", {"allocation": "balanced", "encoder_kind": "summary"}, None),
    "rel_core": ("REL", None, None, None),
    "rel_core_block": ("REL", None, None, "default"),
    "rel_w1024": ("REL", "w1024", None, None),
    "rel_w1024_block": ("REL", "w1024", None, "default"),
    "rel_10m_block": ("REL", "10m", None, "1m"),
    "rel_1m_balanced_block": ("REL", "1m", "balanced", "w128"),
    "rel_10m_balanced_block": ("REL", "10m", "balanced", "default"),
}
BIG = ("self_10m", "self_10m_balanced", "rel_10m_block", "rel_10m_balanced_block")


def make(name: str, seed: int = 11):
    variant, size, policy, rel = CASES[name]
    kw = dict(size=size, policy=policy, rel_size=rel)
    prof = P.release_profile(variant, BAR, sources=SRC, **kw)
    net_s, feat = P._sections(prof)
    dims = Z.make_dims(feat)
    ncfg = NetConfig.from_dict({**net_s, "cat_vocab_sizes": [3, 2, dims["n_groups"], 2, 2], "n_features": dims["n_features"],
                                "n_q": dims["n_q"], "slot_season": True})
    torch.manual_seed(seed)
    return Net(ncfg, seed=seed), ncfg, P.size_plan(variant, BAR, sources=SRC, **kw), net_s, dims


def perturb(net: Net, seed: int = 5, scale: float = 0.05) -> Net:
    """Make every zero-initialised read-out non-zero, so each block is visible in the output."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in ("scale_branch.out.weight", "scale_encoder.scale_w", "scale_encoder.shape_w", "xs.B", "xs.R",
                     "loc_own.own_weight"):
                p.add_((scale * torch.randn(p.shape, generator=g)).to(p.device))
    return net


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def dev(request):
    return resolve_device(request.param)       # cuda missing = DeviceError = a failed test (no silent fallback, no skip)


# =================================================================================================== counts
@pytest.mark.parametrize("name", sorted(CASES))
def test_plan_builds_to_its_closed_form_and_meets_its_target(name):
    net, ncfg, plan, net_s, dims = make(name)
    rep = net.param_report()
    parts = Z.net_parts(net_s, dims)
    assert rep["parts"] == parts and rep["total"] == net.n_params() == sum(parts.values())
    assert rep["blocks"] == net.block_param_counts() == Z.blocks_of(parts) and rep["trainable"] == rep["total"]
    variant, size, policy, rel = CASES[name]
    if plan is None:                                                          # the default: the measured core + L25
        assert name in ("self_core", "rel_core") and rep["total"] == (3037 if variant == "SELF" else 3037 + 80)
        assert ncfg.scale_hidden == 32 and ncfg.scale_encoder == "none" and ncfg.rel_hidden == 0 and ncfg.loc_own is True
        return
    assert plan["achieved"] == rep["total"] and plan["parts"] == rep["parts"]
    if plan["target"] is not None:
        base = rep["total"] - rep["blocks"].get("xs", 0)
        assert base == plan["base_params"] and abs(base - plan["target"]) / plan["target"] <= 0.02, (name, base)
    if size == "w1024":
        assert ncfg.scale_hidden == 1024 and rep["total"] - rep["blocks"].get("xs", 0) == 1_092_253   # 1 092 177 + L25 (76)
    if variant == "REL":
        st, rel_n = rep["stages"], rep["blocks"]["xs"]
        assert (st["base"]["trainable"], st["relational"]["trainable"], st["relational"]["frozen"], st["joint"]["trainable"]) == (
            rep["total"] - rel_n, rel_n, rep["total"] - rel_n, rep["total"])
        assert rel_n == plan["rel_params"] + plan["loading_params"]
        assert (ncfg.rel_hidden > 0) == (rel is not None) and ("xs.R[0]" in rep["never_read"]) == (rel is not None)
    else:
        assert "stages" not in rep and rep["never_read"] == {}
    if name in BIG:
        assert rep["total"] > 9_900_000


# =================================================================================================== forward / backward
@pytest.mark.parametrize("name", sorted(CASES))
def test_forward_backward_and_no_dead_parameters(name, dev):
    net, ncfg, _, _, _ = make(name)
    net = net.to(dev)
    # ---- forward: any batch size, any window length (no parameter is sized by either); finite; f_sigma = 0 at the start
    net.eval()
    for rows, window in ((1, 1), (7, 8), (33, 64), (5, 200)):
        tb = random_batch(ncfg, rows, window, 3, seed=rows, device=dev)
        with torch.no_grad():
            out = net(tb)
        assert all(out[k].shape[:2] == (rows, 3) and bool(torch.isfinite(out[k]).all()) for k in OUT), (name, rows, window)
        assert bool((out["scale_mult"] == 1.0).all())                         # every scale read-out starts at zero
    # ---- backward in training mode (dropout / stochastic depth live): a finite gradient on every parameter
    tb = random_batch(ncfg, 48, 16, 3, seed=3, device=dev)
    net.train()
    loss, _ = batch_loss(net, tb)
    assert bool(torch.isfinite(loss))
    loss.backward()
    for n, p in net.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), (name, n)
    # ---- no dead parameter: with the read-outs away from zero every tensor receives gradient
    net.zero_grad()
    perturb(net).eval()
    batch_loss(net, tb)[0].backward()
    dead = [n for n, p in net.named_parameters() if not bool(p.grad.abs().sum() > 0)]
    assert dead == [], (name, dead)
    for n in ("xs.B", "xs.R"):                                               # ... but the UNKNOWN market's row: never read
        p = dict(net.named_parameters()).get(n)
        if p is not None:
            assert bool(p.detach()[0].abs().sum() > 0)                       # even with values in it (perturbed above)
            assert not p.grad[0].any() and bool(p.grad[1:].abs().sum() > 0)
    assert sum(net.param_report()["never_read"].values()) == sum(
        int(p[0].numel()) for n, p in net.named_parameters() if n in ("xs.B", "xs.R"))


STEPS = 6


def schedule(name: str):
    """The optimiser settings the plan itself states for the size (they travel with it): learning rate, weight decay and
    the trainer's warm-up -- a wide read-out moved by an un-warmed Adam step overshoots (measured here on the 1e7 encoder
    allocation with a fixed 1e-3: the loss ROSE over the first steps), which is what ``train.warmup_steps`` is for."""
    variant, size, policy, rel = CASES[name]
    prof = P.release_profile(variant, BAR, sources=SRC, size=size, policy=policy, rel_size=rel)
    return float(prof["train.lr"]), float(prof["train.weight_decay"]), trainer._lr_lambda(int(prof["train.warmup_steps"]), 10 ** 6)


@pytest.mark.parametrize("name", [n for n in sorted(CASES) if n not in BIG] + ["self_10m", "rel_10m_balanced_block"])
def test_a_few_optimiser_steps_lower_the_loss_and_a_reloaded_checkpoint_continues_bit_equal(name, dev):
    lr, wd, factor = schedule(name)

    def run(reload_at):
        net, ncfg, _, _, _ = make(name)
        net = net.to(dev)
        rows = 16 if name in BIG else 64                                      # the 1e7 networks: a smaller batch (time)
        batches = [random_batch(ncfg, rows, 16, 3, seed=s, device=dev) for s in (0, 1)]

        def eval_loss(n: Net) -> float:                                       # no dropout: the function itself
            n.eval()
            with torch.no_grad():
                v = sum(float(batch_loss(n, tb)[0]) for tb in batches) / len(batches)
            n.train()
            return v

        before = eval_loss(net)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        losses = []
        for step in range(STEPS):
            if step == reload_at:                                             # model + optimiser through a file
                buf = io.BytesIO()
                torch.save({"model": net.state_dict(), "opt": opt.state_dict()}, buf)
                buf.seek(0)
                ck = torch.load(buf, weights_only=True)
                net, _, _, _, _ = make(name, seed=99)                         # another initialisation: everything is loaded
                net = net.to(dev).train()
                net.load_state_dict(ck["model"])
                opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
                opt.load_state_dict(ck["opt"])
            for group in opt.param_groups:
                group["lr"] = lr * factor(step)
            torch.manual_seed(1000 + step)                                    # the dropout draws of a step
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(1000 + step)
            loss, _ = batch_loss(net, batches[step % 2])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        return before, eval_loss(net), losses, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # run-to-run bit equality needs the setting the trainer applies under ``train.deterministic``: without it PyTorch
    # accumulates the gradient of a code-indexed tensor (``xs.B[group]`` / ``xs.R[group]``) in parallel once the gathered
    # tensor holds >= 32 768 elements, in an order that depends on thread timing (measured: the last bits differ)
    was, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        before, after, whole, sd_whole = run(None)
        _, after_resumed, resumed, sd_resumed = run(STEPS // 2)
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn)
    assert all(np.isfinite(whole)) and np.isfinite(before) and after < before, (name, before, after)   # the loss falls
    assert resumed == whole and after_resumed == after and all(torch.equal(sd_whole[k], sd_resumed[k]) for k in sd_whole), name


# =================================================================================================== serialization
@pytest.mark.parametrize("name", sorted(CASES))
def test_same_seed_same_tensors_and_artifact_round_trip_is_bit_equal(name, tmp_path):
    a, ncfg, _, _, _ = make(name)
    b, _, _, _, _ = make(name)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    c, _, _, _, _ = make(name, seed=12)
    assert any(not torch.equal(sa[k], c.state_dict()[k]) for k in sa)
    assert NetConfig.from_dict(ncfg.to_dict()) == ncfg
    perturb(a).eval()
    cal = identity_calibration([(0, 1)], method="none", fit_span=[0, 1], data_version="dv")
    scope = make_scope(target_bar_seconds=BAR, history_bars=64, dh=[(0, 1)], context_contract="ctx-v1:;pair=anchor-v1",
                       train_span=[0, 1], selection_span=[0, 1], available_from=0, seen_economic_ids=[], data_version="dv",
                       versions={"calibration": calibration_version(cal), "label": "lv"})
    save_artifact(tmp_path / "m.rmf", kind=KIND_NET, tensors={k: v.detach().cpu() for k, v in a.state_dict().items()},
                  configs={"net": ncfg.to_dict()}, scope=scope, calibration=cal)
    art = load_artifact(tmp_path / "m.rmf")
    back = Net(NetConfig.from_dict(art.configs["net"]), seed=3)               # the artifact's own config, another seed
    back.load_state_dict(art.state_dict())
    back.eval()
    assert sum(int(t.size) for t in art.tensors.values()) == a.n_params()
    for rows, window in ((9, 12), (3, 64)):
        tb = random_batch(ncfg, rows, window, 3, seed=7)
        with torch.no_grad():
            x, y = a(tb), back(tb)
        assert all(x[k].numpy().tobytes() == y[k].numpy().tobytes() for k in OUT), name


# =================================================================================================== REL degrades to SELF
@pytest.mark.parametrize("pair", [("self_w1024", "rel_w1024_block"), ("self_10m", "rel_10m_block"),
                                  ("self_1m_balanced", "rel_1m_balanced_block"), ("self_10m_balanced", "rel_10m_balanced_block"),
                                  ("self_core", "rel_core_block")])
def test_sized_rel_is_its_self_parent_without_peers_and_for_a_market_that_was_not_admitted(pair):
    n_self, c_self, _, _, _ = make(pair[0])
    n_rel, c_rel, _, _, _ = make(pair[1])
    perturb(n_self).eval()
    with torch.no_grad():                                                     # a trained-looking parent
        for p in n_self.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=torch.Generator().manual_seed(int(p.numel()) % 97)))
    new = load_parent_tensors(n_rel, n_self.state_dict())
    assert all(k.startswith("xs.") for k in new) and "xs.R" in new
    n_rel.eval()
    tb = random_batch(c_rel, 80, 16, 3, seed=4)
    with torch.no_grad():
        o_self = n_self(tb)
        o_start = n_rel(tb)                                                   # zero loading, zero read-out
        assert all(o_self[k].numpy().tobytes() == o_start[k].numpy().tobytes() for k in OUT)
        g = torch.Generator().manual_seed(2)
        n_rel.xs.B.add_(0.1 * torch.randn(n_rel.xs.B.shape, generator=g))
        n_rel.xs.R.add_(0.1 * torch.randn(n_rel.xs.R.shape, generator=g))
        n_rel.xs.B[2].zero_()                                                 # market 2 was not admitted
        n_rel.xs.R[2].zero_()
        o_rel = n_rel(tb)
    on = ((tb["xs_n"] >= c_rel.rel_min_peers) & (tb["tgt_cat"][:, 2] != 0)).numpy()
    same = ~on | (tb["tgt_cat"][:, 2] == 2).numpy()                           # no peers / UNKNOWN market / not admitted
    assert same.any() and (~same).any()
    for k in OUT:
        assert o_self[k].numpy()[same].tobytes() == o_rel[k].numpy()[same].tobytes(), k
    assert not np.array_equal(o_self["scale_mult"].numpy()[~same], o_rel["scale_mult"].numpy()[~same])
