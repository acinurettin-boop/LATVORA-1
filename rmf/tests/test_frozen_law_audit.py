"""Frozen REL must rank trial weights with the same law used in prediction."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import dist, relational as R, trainer
from rmf.models.net import Net
from rmf.models.fourier import termstruct_basis
from test_models import make_batch, small_cfg
from test_relational_training import planted  # noqa: F401


@pytest.mark.parametrize("bar", [60, 300, 900, 3600, 14400, 86400])
def test_frozen_parent_preserves_shared_hybrid_network(bar):
    from rmf import profiles as P
    from test_profiles import SPLIT

    cfg = P.profile_config("REL", bar, panels=[{"name": "P-TEST", "path": "unused", "bar_seconds": bar}],
                           split=SPLIT, extra={"net.head_shape": "hybrid", "train.rel_stage": "frozen_base",
                                               "net.variance_persistence": bar == 86400,
                                               "net.dir_lag_prior": bar == 3600,
                                               "net.dir_lag_prior_history": "all" if bar == 3600 else "train"})
    parent = P.self_base_config(cfg)
    assert parent["net"]["mode"] == "self"
    for key, value in cfg["net"].items():
        if key not in R.REL_NET_KEYS:
            assert parent["net"].get(key) == value, key


@pytest.mark.parametrize("drift,external,persistence,reserve", [
    (True, False, False, False), (False, True, False, False), (True, True, False, False),
    (True, False, True, False), (True, False, False, True), (True, False, True, True)])
def test_frozen_loss_tracks_forward_across_trial_loadings(monkeypatch, drift, external, persistence, reserve):
    n = 8
    raw = make_batch(seed=10, B=n, Nc=5, Lp=32, p_valid=1., p_excl=0., p_obs=1.)
    raw["tgt_cat"].fill(1)
    raw["queries"][:] = [(0, 1), (0, 2), (0, 3)]
    raw["y"].fill(.01)
    raw["scale"].fill(.01)
    raw["y_valid"].fill(True)
    raw.update(tgt_scale_state=np.zeros(n, np.float32), ctx_scale_state=np.zeros((n, 5), np.float32),
               asof=np.arange(n), xs_stat=np.ones((n, 1), np.float32), xs_n=np.full(n, 20, np.int32))
    cfg = small_cfg(family="D", mode="self", head_scale="unit", loc_mode="structured",
                    return_drift_term=drift, head_shape="pooled", context_pool="none",
                    external_families=("perp",) if external else ())
    if persistence or reserve:
        raw["queries"][:] = [(0, 1), (0, 21), (1, 21)]
        for key in ("tgt_x", "ctx_x"):
            x = raw[key]
            raw[key] = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, 12 - x.shape[-1])])
        raw["tgt_x"][:, -1, 10] = np.linspace(-1., 1., n)
        cfg = cfg.replace(head_shape="hybrid", variance_persistence=persistence, long_scale_recovery=reserve,
                          n_features=12)
    base = Net(cfg).eval()
    rel = Net(cfg.replace(mode="relational", rel="xs", rel_stats=("ret",), rel_min_peers=1, rel_loc=True)).eval()
    with torch.no_grad():
        if drift:
            base.ret_drift.a.fill_(.1)
            base.ret_drift.b.fill_(.25)
            base.ret_drift.ref.fill_(.01)
        if external:
            base.ext_mod.out.bias.fill_(1.)
            raw["ext"] = np.ones((n, base.ext_mod.inp.in_features), np.float32)
    rel.load_state_dict(base.state_dict(), strict=False)
    token = object()
    def build(*args, **kwargs):
        return {k: v for k, v in raw.items() if k != "ext" or kwargs.get("external") is token}
    monkeypatch.setattr(R, "build_batch", build)
    dev = torch.device("cpu")
    batch = trainer.batch_to_torch(raw, dev)
    dcfg = SimpleNamespace(eval_dh=raw["queries"][0])
    if reserve:
        with torch.no_grad():
            deployed = base(batch)
            before = base(dict(batch, _fit_location=True))
        for key in ("logits", "mu", "sigma"):
            assert torch.equal(before[key], deployed[key])
        assert torch.equal(before["scale_mult"][:, 0], deployed["scale_mult"][:, 0])
        assert (deployed["scale_mult"][:, 1] > before["scale_mult"][:, 1]).any()
    cache = R.base_cache(base, None, None, range(n), dcfg, None, 100, dev,
                         **({"external": token} if external else {}))
    monkeypatch.setattr(trainer, "protocol_scale", lambda prep, b, h, scm: scm)
    scores = R.score_rows({"self": base}, None, None, range(n), dcfg, None, 100, dev,
                          external=token if external else None)
    with torch.no_grad():
        out = base(batch)
        expected = dist.gmm_brier_up(out["logits"].double(), out["mu"].double(), out["sigma"].double(),
                                     batch["y"].double())
    np.testing.assert_allclose(scores["D"]["self"], expected.numpy(), atol=1e-8)
    psi = termstruct_basis(batch["queries"])[0]
    xs = batch["xs_stat"]
    group = torch.zeros(n, dtype=torch.long)
    kw = dict(w_nll=1., w_crps=.3, w_brier=.7, clip=cfg.sigma_term_clip, dev=dev, chunk=3)
    for weight in (0., -.3, .3):
        with torch.no_grad():
            rel.xs.B[1, 0, 0] = weight
            rel.xs.loc_B[1, 0, 0] = .08
            out = rel(batch)
            mult = out["scale_mult"].double()
            y = batch["y"].double()
            z = y / (batch["scale"].double() * mult)
            law = [out[k].double() for k in ("logits", "mu", "sigma")]
            truth = (dist.gmm_nll(*law, z) + mult.log() + .3 * dist.gmm_crps(*law, z) * mult
                     + .7 * dist.gmm_brier_up(*law, y)).mean()
        p = rel.xs.B[1:2].detach().double().requires_grad_()
        loc = dict(P=rel.xs.loc_B[1:2].detach().double().requires_grad_(), bound=rel.xs.loc_bound)
        def score(p, backward=False):
            return R.data_loss(cache, xs, group, psi, p, location=loc, backward=backward, **kw)
        assert score(p, True) == pytest.approx(float(truth), abs=1e-6)
        d = torch.zeros_like(p)
        d[0, 0, 0] = 1e-5
        assert p.grad[0, 0, 0].item() == pytest.approx((score(p + d) - score(p - d)) / 2e-5, abs=1e-6)
        loc_p = loc["P"]
        loc["P"] = loc_p + d
        hi = score(p)
        loc["P"] = loc_p - d
        assert loc_p.grad[0, 0, 0].item() == pytest.approx((hi - score(p)) / 2e-5, abs=1e-6)



def test_stage_external_prefix_and_unpublished_alias(tmp_path):
    import pandas as pd
    cfg = dict(net=dict(external_families=["perp"]), train=dict(external_dir=str(tmp_path)))
    (tmp_path / "perp").mkdir()
    pd.DataFrame(dict(available_ts=[1, 2, 3], funding=[.01, .02, .03])).to_csv(
        tmp_path / "perp/A_B.csv", index=False)
    prep = SimpleNamespace(streams={"A:B": SimpleNamespace(available=[1]), "A_B": SimpleNamespace(available=[3])})
    early = R._stage_feed(cfg, prep, 2)
    late = R._stage_feed(cfg, prep, 3)
    assert list(early._table("perp", "A:B").available_ts) == [1]
    assert list(late._table("perp", "A:B").available_ts) == [1, 2]
    with pytest.raises(ValueError, match="ambiguous"):
        R._stage_feed(cfg, prep, 4).features(["A:B"], [3])
    cfg["train"]["external_dir"] = str(tmp_path / "missing")
    with pytest.raises(R.RelationalError, match="external_dir"):
        R._stage_feed(cfg, prep, 4)


def test_frozen_scope_excludes_peers_first_published_after_selection(planted, tmp_path):
    from rmf.artifact import load_artifact
    from test_relational_training import N_DAYS, WEIGHTS, _stream, build_store, rel_cfg
    df, rec = _stream("FUTURE", "XA", 21, np.full(N_DAYS, .01), np.random.default_rng(11), first=N_DAYS-3)
    store = build_store([*planted["frames"], df], [*planted["recs"], rec])
    parent = planted["art"]["self"]
    out = tmp_path / "child"
    R.train_relational(parent, rel_cfg(planted["spath"]), out, store=store, device="cpu", weights=WEIGHTS)
    seen = set(load_artifact(out / "model.rmf").scope["seen_economic_ids"])
    assert "FUTURE" not in seen
    assert set(load_artifact(parent).scope["seen_economic_ids"]) <= seen


@pytest.mark.parametrize("index", [0, 1])
def test_sub_ulp_external_shift_has_one_activation_rule(index):
    from rmf.models.regime_head import ExternalBranch
    layer = ExternalBranch(3)
    with torch.no_grad():
        layer.out.bias[index] = 1e-9
    for dt in (torch.float32, torch.float64):
        mu = torch.tensor([[[1.], [0.]], [[1.], [0.]]], dtype=dt)
        ext = torch.tensor([[1., 1., 0.], [1., 0., 0.]], dtype=dt)
        sigma = torch.ones_like(mu)
        changed_mu, changed_sigma, live = layer.to(dt)(ext, mu, sigma, return_live=True)
        assert live.tolist() == [[True, True], [False, False]]
        a, b = layer(ext, mu, sigma)
        assert torch.equal(a, changed_mu) and torch.equal(b, changed_sigma)


def test_trained_external_projection_cancellation_does_not_select_the_floor_by_precision():
    from rmf.models.regime_head import ExternalBranch
    layer = ExternalBranch(3)
    with torch.no_grad():
        layer.inp.weight.zero_()
        layer.inp.bias.fill_(.1)
        layer.out.weight[1, 0] = 1.
        layer.out.bias[1] = -torch.tensor(.1).tanh()
    for dt in (torch.float32, torch.float64):
        ext = torch.tensor([[1., 1., 0.], [1., 0., 0.]], dtype=dt)
        x = torch.ones(2, 2, 3, dtype=dt)
        _, _, live = layer.to(dt)(ext, x, x, return_live=True)
        assert live.tolist() == [[True, True], [False, False]]


def test_external_adapter_can_move_a_frozen_zero_readout():
    from rmf.models.regime_head import ExternalBranch
    layer = ExternalBranch(3)
    layer.out.register_forward_hook(lambda module, args, out: out + .05)
    ext = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    x = torch.ones(2, 2, 3)
    mu, sigma, live = layer(ext, x, x, return_live=True)
    assert live.tolist() == [[True, True], [False, False]]
    assert torch.all(mu[0] > 1.) and torch.all(sigma[0] > 1.)
    assert torch.equal(mu[1], x[1]) and torch.equal(sigma[1], x[1])


@pytest.mark.parametrize("dora", [False, True])
def test_zero_hidden_activation_does_not_change_external_mask_at_adapter_merge(dora):
    from rmf.adapt_layers import LoRAHooks
    from rmf.models.regime_head import ExternalBranch
    layer = ExternalBranch(3)
    hooks = LoRAHooks(layer, rank=2, dora=dora)
    with torch.no_grad():
        layer.inp.weight.zero_()
        layer.inp.bias.zero_()
        layer.inp.weight[:, 0] = 1.
        for name, _, _, b in hooks.mods:
            if name == "out":
                b.fill_(.01)
    ext = torch.tensor([[0., 1., 0.], [0., 0., 0.]])
    x = torch.ones(2, 2, 3)
    before = layer(ext, x, x, return_live=True)
    hooks.merge()
    after = layer(ext, x, x, return_live=True)
    for a, b in zip(before, after):
        assert torch.equal(a, b)
    assert before[-1].tolist() == [[True, True], [False, False]]


def test_cancelled_adapter_uses_the_zero_projection_even_before_merge():
    from rmf.adapt_layers import LoRAHooks
    from rmf.models.regime_head import ExternalBranch
    layer = ExternalBranch(3)
    hooks = LoRAHooks(layer, rank=2)
    with torch.no_grad():
        layer.inp.bias.fill_(.3)
        layer.inp.weight.zero_()
        for name, module, a, b in hooks.mods:
            if name == "out":
                b.fill_(.01)
                module.weight.copy_(-(hooks.scale * b @ a))
    ext = torch.tensor([[1., 1., 0.]])
    x = torch.ones(1, 2, 3)
    before = layer(ext, x, x, return_live=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not layer(ext, x, x, return_live=True)[-1].any()
    hooks.merge()
    after = layer(ext, x, x, return_live=True)
    assert not before[-1].any() and not after[-1].any()
    for a, b in zip(before[:2], after[:2]):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0.)
