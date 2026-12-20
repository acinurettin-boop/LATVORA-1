"""Package B research components: online calibration, twCRPS, ModernTCN, HAR init, log-signature,
patch encoder, coverage report helper. All default-off."""
import numpy as np
import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import config as C
from rmf import dist as D
from rmf.online_calibration import AgACICalibrator, ConformalPIDCalibrator, OnlinePITTransport
from rmf.feedback import online_coverage_feedback
from rmf.models.path_signatures import lead_lag, truncated_log_signature, truncated_signature
from rmf.models.scale_encoder import ScaleEncoder
from rmf.trainer import _selection_coverage_err


def test_online_calibrators_track_too_narrow_intervals():
    rng = np.random.default_rng(0)
    u = np.clip(0.5 + 0.5 * np.tanh(rng.standard_normal(4000) * 1.4), 0, 1)   # over-dispersed PITs
    s = np.abs(2 * u - 1)
    for cal in (ConformalPIDCalibrator(target=0.8), AgACICalibrator(target=0.8)):
        hits = []
        for x, sx in zip(u, s):                              # sequential: interval issued before the outcome
            hits.append(sx <= cal.level())
            cal.update(x)
        assert cal.level() > 0.8                             # asks for a wider nominal level
        assert abs(np.mean(hits[-2000:]) - 0.8) < 0.04, type(cal)
    tr = OnlinePITTransport(decay=0.999)
    tr.update(u)
    assert np.all(np.diff(tr.transport(np.linspace(0, 1, 11))) >= 0)
    rep = online_coverage_feedback(u, np.zeros(4000), np.r_[np.ones(3000), np.full(1000, 10)], now=5)
    assert rep["n"] == 3000 and rep["level"] > 0.8
    for issued in (90, 200):
        with pytest.raises(ValueError, match="after asof"):
            online_coverage_feedback([.99], [issued], [90], now=100)


def test_twcrps_matches_quadrature_and_is_tail_only():
    torch.manual_seed(0)
    lg, mu, sg = torch.zeros(4, 2), torch.zeros(4, 2), torch.ones(4, 2)
    y = torch.tensor([0.0, 0.5, 2.5, -3.0])
    tw = D.gmm_twcrps(lg, mu, sg, y, tail_q=0.05, n=400)
    t = torch.linspace(-8, 8, 20001)
    r = 1.6448536
    w = ((t <= -r) | (t >= r)).float()
    F = 0.5 * (1 + torch.erf(t / 2 ** 0.5))
    ref = (((F - (y[:, None] <= t).float()) ** 2) * w).sum(-1) * (t[1] - t[0])
    assert torch.allclose(tw, ref, atol=1e-2, rtol=1e-2)
    assert tw[2] > tw[0] and tw[3] > tw[0]


def test_moderntcn_and_har_init():
    a = dict(kind="moderntcn", width=16, depth=2, kernel=3, dilations=(1, 2, 4))
    e = ScaleEncoder(6, 0, **a)
    assert e.n_params() == ScaleEncoder.param_count(6, 0, **a)
    e.har_init_()
    t = ScaleEncoder(6, 0, kind="tcn", width=8, depth=1, kernel=3, dilations=(1, 2))
    t.har_init_()
    conv = t.trunk.convs[0][0]
    assert torch.allclose(conv.weight.sum(0), torch.full((8,), 1.0))
    with pytest.raises(ValueError):
        ScaleEncoder(6, 0, kind="gru", width=8, depth=1).har_init_()
    d = C.load_defaults()["net"]
    assert d["scale_encoder_har_init"] is False


def test_log_signature_levels():
    torch.manual_seed(1)
    p = torch.randn(3, 9, 2).cumsum(1)
    s1, s2, s3 = truncated_signature(p, 3)
    assert torch.allclose(s1, p[:, -1] - p[:, 0], atol=1e-5)
    assert torch.allclose(s2 + s2.transpose(1, 2), s1[:, :, None] * s1[:, None, :], atol=1e-4)   # shuffle identity
    ls = truncated_log_signature(p, 3)
    lev2 = ls[:, 2:6].view(3, 2, 2)
    assert torch.allclose(lev2, -lev2.transpose(1, 2), atol=1e-4)                               # Levy area
    assert lead_lag(p).shape == (3, 17, 4)


def test_coverage_err_helper_and_defaults():
    cal = {"conformal": {"conformal_cells": [{"coverage_err_after": -0.03}, {"coverage_err_after": 0.01}]}}
    assert _selection_coverage_err(cal) == pytest.approx(0.03)
    assert _selection_coverage_err({"method": "sigma_scale"}) is None
    t = C.load_defaults()["train"]
    assert t["w_twcrps"] == 0.0 and t["accum_steps"] == 1


def test_skew_t_regime_scale_and_tmm():
    from rmf.models.tailguard import LearnedTail
    lt = LearnedTail(4, regimes=2, skew=True)
    b, q = 3, 2
    half = torch.randn(b, q, 2)
    l, m = torch.cat((half, half), -1), torch.cat((torch.ones(b, q, 2), -torch.ones(b, q, 2)), -1) * 0.1
    s = torch.rand(b, q, 4) + 0.5
    h = torch.tensor([[1.0, 6.0]] * b)
    ol, om, os_, nu, pi = lt(l, m, s, h)
    assert torch.allclose((torch.softmax(ol, -1) * om).sum(-1), torch.zeros(b, q), atol=1e-6)   # zero start: symmetric
    with torch.no_grad():
        lt.raw_g.fill_(1.0)
    ol, om, *_ = lt(l, m, s, h)
    assert ((torch.softmax(ol, -1) * om).sum(-1) > 0).all()                                   # skew moves the mean
    dd = torch.float64          # lgamma at nu = 1e4 needs double precision
    lg, mu, sg = torch.zeros(1, 2, dtype=dd), torch.zeros(1, 2, dtype=dd), torch.ones(1, 2, dtype=dd)
    big = torch.full((1, 2), 1e4, dtype=dd)
    y = torch.tensor([0.7], dtype=dd)
    assert torch.allclose(D.tmm_nll(lg, mu, sg, big, y), D.gmm_nll(lg, mu, sg, y), atol=1e-3)
    assert abs(float(D.tmm_cdf(lg, mu, sg, torch.full((1, 2), 3.0, dtype=dd), torch.tensor([0.0], dtype=dd))) - 0.5) < 1e-5
    assert torch.allclose(D.tmm_crps(lg, mu, sg, big, y), D.gmm_crps(lg, mu, sg, y), atol=2e-3)


def test_decision_opt_in_isotonic_and_venn_abers_keep_default_selection():
    from rmf.decision import NetProbabilityCalibration as NPC
    rng = np.random.default_rng(4)
    n = 600
    p = rng.uniform(size=n)
    y = (rng.uniform(size=n) < p ** 2).astype(float)
    asof = np.arange(n, dtype=np.int64) * 86_400_000_000_000
    base = NPC.fit("long", p, y, asof, cost_bps=10.0)
    assert base.method in ("identity", "platt", "climatology")
    for m in ("isotonic", "venn_abers"):
        cal = NPC.fit("long", p, y, asof, cost_bps=10.0, methods=(m,))
        assert cal.method == m
        out = cal.apply(np.linspace(0, 1, 11))
        assert np.all((out >= 0) & (out <= 1))
        again = NPC.from_json(cal.to_json()) if hasattr(cal, "to_json") else cal
        assert np.allclose(again.apply(p[:20]), cal.apply(p[:20]))


def test_logsig_scale_term_and_forward_objective():
    from rmf.models.path_signatures import LOGSIG_DIM, logsig_features, signature_scale_term
    x = torch.randn(4, 64)
    obs = torch.ones(4, 64, dtype=torch.bool)
    assert logsig_features(x, obs).shape == (4, LOGSIG_DIM)
    w = torch.zeros(4 + LOGSIG_DIM, 2)
    assert torch.equal(signature_scale_term(x, obs, torch.ones(4, 3), w), torch.zeros(4, 3))
    from rmf.hpo import OBJECTIVES, selection_forward_score
    assert OBJECTIVES["sel_score_forward"] is selection_forward_score
    assert selection_forward_score({"selection": {"forward_score": 0.5}}) == 0.5


def test_forward_blocks_and_accum_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(
        mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
        net__drift_mode="zero", net__mixture_k=4, net__scale_encoder="moderntcn", net__scale_encoder_width=8,
        net__scale_encoder_depth=1, net__scale_encoder_har_init=True, net__head_symmetric=True,
        net__cross_channel=False, net__scale_pool_stats=["mean"], train__selection_forward_blocks=3,
        train__accum_steps=2, train__w_twcrps=0.1,
    )
    rep = trainer.train(cfg, tmp_path / "pb", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"]) and np.isfinite(rep["selection"]["forward_score"])
    assert rep["selection"]["forward_rows"] > 0
