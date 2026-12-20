"""Direction training regression tests using public training and the same fixtures as the released core."""
from types import SimpleNamespace

import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401 (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401 (fixture)

from rmf import config, profiles, trainer
from rmf.horizon_loss import horizon_direction_cosine
from rmf.models.dir_core import sign_information


def test_identity_and_preset():
    cfg = config.load_config()
    old = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    for key in ("net.dir_core_info_feats", "net.dir_core_init", "train.cosdir_mode", "train.dir_uw_joint",
                "train.rnad_temp"):
        section, name = key.split(".")
        assert old[section].pop(name) == config.HASH_NEUTRAL_DEFAULTS[key]
    assert config.config_hash(old) == config.config_hash(cfg)
    with pytest.raises(config.ConfigError):
        config.load_config(overrides=["train.rnad_temp=0"])
    for variant in ("SELF", "REL"):
        for bar in (60, 300, 900, 3600, 86400):
            boost = profiles.preset_overrides("dir_boost", variant, bar)
            assert boost["train.cosdir_mode"] == "both" and boost["net.dir_core_experts"] == 3
            full = profiles.preset_overrides("full-hybrid", variant, bar)
            daily_self = variant == "SELF" and bar == 86400
            daily = bar == 86400                        # daily REL adopted the FLSDA E1 core
            assert (full.get("net.dir_core") == "dual_stream") == daily
            # 1.40.0: daily SELF moved from the isolated shift to the FLSDA E1 core + SHASH-MC
            assert full.get("net.dir_isolated_shift", 0.) == 0.
            assert (full.get("net.dir_core_skew_mode") == "shash_mc") == daily
            assert boost.get("net.dir_isolated_shift", 0.) == 0. and boost["net.dir_core_skew"]


def test_horizon_cosine_sorted_groups_mask_scale_and_gradient():
    q = torch.tensor([[(0, 5), (2, 1), (0, 1), (2, 21), (1, 1), (0, 21)]])
    valid = torch.tensor([[True, True, True, True, True, False]])
    y = torch.tensor([[2., -1., 1., 3., -5., float("nan")]])
    m = torch.tensor([[4., 1., 2., -3., 100., 11.]], requires_grad=True)
    loss, on = horizon_direction_cosine(m, y, q, valid)
    assert on and loss.item() == pytest.approx(1.)  # one aligned and one opposite curve
    assert horizon_direction_cosine(m * 5, y * 2, q, valid)[0].item() == pytest.approx(loss.item())
    zero = torch.zeros_like(m, requires_grad=True)
    loss, _ = horizon_direction_cosine(zero, y, q, valid)
    loss.backward()
    assert torch.isfinite(zero.grad).all() and zero.grad.abs().sum() > 0
    assert zero.grad[0, 4:].abs().sum() == 0
    loss, on = horizon_direction_cosine(m[:, :2], y[:, :2], q[:, :2], valid[:, :2])
    assert not on and loss.item() == 0


def test_info_features_ignore_padding_and_are_even():
    z = torch.tensor([[1., -1.] * 11])
    obs = torch.ones_like(z, dtype=torch.bool)
    info = sign_information(z, obs)
    assert 0.99 < info[0, 0] <= 1 and info[0, 1] == pytest.approx(-1)
    assert torch.equal(info, sign_information(-z, obs))
    z[0, 0] = 1e8
    assert torch.equal(info, sign_information(z, obs))
    obs[:, 1::2] = False
    assert torch.equal(sign_information(z.masked_fill(~obs, float("nan")), obs), torch.zeros((1, 2)))


@pytest.mark.parametrize("init", ["zero", "tiny_lin"])
def test_step_zero_gradient_to_temporal_and_peer_paths(rel_world, init):
    from rmf.models.dir_core import XS_MIN_PEERS
    w = rel_world
    net = _net(w, mode="relational", head_shape="pooled", dir_core="dual_stream", dir_core_xs="market_gated",
               dir_core_info_feats=True, dir_core_init=init, **SU)
    b = trainer.batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    # The fixture has few same-class peers. Tile observed histories into a deterministic eligible cohort.
    n = XS_MIN_PEERS + 2
    torch.manual_seed(17)
    b["pair_z"] = torch.randn(len(b["tgt_pair_z"]), n, b["tgt_pair_z"].size(-1))
    b["pair_obs"] = torch.ones_like(b["pair_z"], dtype=torch.bool)
    b["ctx_cat"] = torch.ones_like(b["tgt_cat"])[:, None].expand(-1, n, -1)
    b["tgt_cat"] = torch.ones_like(b["tgt_cat"])
    valid = torch.ones(b["pair_z"].shape[:2], dtype=torch.bool)
    b["econ_excl"] = torch.zeros_like(valid)  # rebuilt peers are distinct from the target
    core = net.dir_core
    h, e = core.features(b, valid)
    core.heads[0](h, e).sum().backward()
    for module in [core.branches, core.xs]:
        mass = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
        assert (mass > 0) == (init == "tiny_lin")
    # The shifted view must discard the newest target AND peer bars.
    seen = []
    def record_inputs(module, args):
        seen.append(tuple(args[0][key].clone() for key in ("tgt_pair_z", "tgt_pair_obs", "pair_z", "pair_obs")))
    with core.xs.register_forward_pre_hook(record_inputs):
        core.factor_contrastive(b, valid, shift=5)
    assert len(seen) == 2
    assert all(torch.equal(before[..., :-5], after) for before, after in zip(*seen))
    ids = torch.zeros(len(h), dtype=torch.long)
    assert core.factor_contrastive(b, valid, economic_ids=ids).item() == 0
    assert core.factor_contrastive(b, valid, economic_ids=torch.arange(len(h))).item() > 0


@pytest.mark.parametrize("patience", [0, 1])
def test_stage_schedule_starts_at_peak_and_resumes(patience):
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=.02)
    r = SimpleNamespace(opt=opt, tcfg={"dir_stage_lr": .003, "plateau_lr_patience": patience})
    old = torch.optim.lr_scheduler.LambdaLR(opt, trainer._lr_lambda(0, 3))
    for _ in range(3):
        opt.step()
        old.step()
    assert opt.param_groups[0]["lr"] == 0.
    sched = trainer._direction_scheduler(r, 3, 4)
    assert opt.param_groups[0]["lr"] == .003
    opt.step()
    sched.step()
    if patience:
        sched.observe(False)
    lr = opt.param_groups[0]["lr"]
    opt_state, sched_state = opt.state_dict(), sched.state_dict()
    opt.step()
    sched.step()
    expected = opt.param_groups[0]["lr"]
    restored = trainer._direction_scheduler(r, *sched_state["direction_stage"])
    opt.load_state_dict(opt_state)
    restored.load_state_dict(sched_state)
    assert opt.param_groups[0]["lr"] == lr
    opt.step()
    restored.step()
    assert opt.param_groups[0]["lr"] == expected


def test_joint_losses_train_and_resume_inside_direction_stage(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=3, net__dir_core="dual_stream", net__dir_core_init="tiny_lin",
                     net__dir_core_info_feats=True, train__cosdir_mode="horizon", data__delays=[0],
                     data__horizons_per_step=4, train__w_cosdir=.2, train__dir_uw_joint=True,
                     train__dir_stage_epochs=2, train__dir_stage_lr=.002, train__plateau_lr_patience=1,
                     train__w_rnad_dir=.1, train__rnad_temp=.1, train__rank_require_cohorts=True)
    kw = dict(device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    base = trainer.train(cfg, tmp_path / "base", **kw)
    trainer.train(cfg, tmp_path / "resume", hooks={"stop_after_epoch": 2}, **kw)
    ck = torch.load(tmp_path / "resume" / "last.pt", weights_only=True)
    assert ck["dir_uw"].shape == (4,)
    assert ck["dir_uw"][0] != 0 and ck["dir_uw"][3] != 0 and ck["dir_uw"][1:3].abs().sum() == 0
    assert "direction_stage" in ck["scheduler"]
    resumed = trainer.train(cfg, tmp_path / "resume", resume=True, **kw)
    assert resumed["model_id"] == base["model_id"]
    a, b = [torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("base", "resume")]
    assert torch.equal(a["dir_uw"], b["dir_uw"])
    assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())


def test_factor_contrast_runs_through_training(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="relational", epochs=1, net__dir_core="dual_stream", net__dir_core_xs="market_gated",
                     train__w_factor_cl=.1)
    out = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    assert torch.isfinite(torch.tensor(out["selection"]["raw_score"]))


def test_lambdarank_singleton_cannot_poison_an_eligible_cohort():
    from rmf.rank_loss import cohort_lambdarank_ic_loss
    scores = torch.arange(5.).view(-1, 1).requires_grad_()
    y = -scores.detach()
    g = torch.tensor([[2], [2], [2], [2], [3]])
    ok = torch.ones_like(g, dtype=torch.bool)
    ref, _ = cohort_lambdarank_ic_loss(scores[:4], y[:4], ok[:4], g[:4])
    loss, n = cohort_lambdarank_ic_loss(scores, y, ok, g)
    assert torch.equal(ref, loss) and n == 6
    loss.backward()
    assert scores.grad[-1] == 0 and torch.isfinite(scores.grad).all()


def test_beta_masked_nan_equivalent_to_missing():
    from rmf.rank_loss import beta_neutral_target
    hist = torch.tensor([[1., 2., 3.], [3., 2., 4.], [-1., 0., 1.]])
    obs = torch.ones_like(hist, dtype=torch.bool)
    obs[1, 1] = False
    y = torch.tensor([[.5], [.1], [.2]])
    g = torch.zeros_like(y, dtype=torch.long)
    ok = torch.ones_like(g, dtype=torch.bool)
    ref = beta_neutral_target(y, ok, g, hist, obs)
    actual = beta_neutral_target(y, ok, g, hist.masked_fill(~obs, float("nan")), obs)
    assert torch.equal(ref, actual)


def test_self_ablation_on_rel_core_cannot_read_peers(rel_world):
    w = rel_world
    net = _net(w, mode="relational", head_shape="pooled", dir_core="dual_stream", dir_core_init="tiny_lin",
               dir_core_xs="market_gated", **SU)
    items = _its(w, n=12)
    with net.mode_context("self"), torch.no_grad():
        full = trainer.batch_to_torch(_nb(w, items), "cpu")
        reduced = trainer.batch_to_torch(_nb(w, items, need=net.batch_need()), "cpu")
        assert "pair_z" not in reduced
        assert torch.equal(net(full)["mu"], net(reduced)["mu"])


def test_srs_constant_returns_with_uneven_observations_have_no_slope():
    from rmf.models.dir_core import CausalSRS, SRS_PATCH
    module = CausalSRS(torch.Generator().manual_seed(2), 4)
    z = torch.ones(2, SRS_PATCH)
    obs = torch.ones_like(z, dtype=torch.bool)
    obs[:, 1:SRS_PATCH // 2] = False
    z[0, 1:SRS_PATCH // 2] = float("nan")
    out = module(z, obs)
    assert torch.isfinite(out).all() and torch.equal(out[0], out[1]) and torch.all(out[:, 1] == 0)
    assert torch.equal(module(-z, obs), -out)


def test_rnad_temperature_controls_initial_gradient_and_preserves_default():
    mean = torch.zeros(3, requires_grad=True)
    y = torch.tensor([-1., 1., 3.])
    mask = torch.tensor([True, True, False])
    cold = trainer._rnad_direction_loss(mean, y, mask, .25, .05)
    warm = trainer._rnad_direction_loss(mean, y, mask, .25, .2)
    gc, = torch.autograd.grad(cold, mean)
    gw, = torch.autograd.grad(warm, mean)
    assert cold.item() == pytest.approx(2 ** -.5 * torch.log(torch.tensor(2.)).item())
    assert torch.equal(gc, 4 * gw) and gc[0] > 0 and gc[1] < 0 and gc[2] == 0


