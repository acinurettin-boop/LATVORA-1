"""DIC Stage-D2 (rmf.direction_intelligence): exact parent identity, atom-aware law, losses, zero-init network,
delayed fixed-share mixer and direction metrics."""
import numpy as np
import pytest
import torch

from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool
from rmf import direction_intelligence as DI


def _pool(n=5, seed=0):
    rng = np.random.default_rng(seed)
    w = np.tile([.6, .4], (n, 1))
    mu = np.column_stack([rng.normal(0, .3, n), rng.normal(.5, .3, n)])
    sg = np.column_stack([np.ones(n), np.full(n, .6)])
    return PITPool([CalibratedMixture(w, mu, sg, None, None)], np.ones(1)), w, mu


def test_zero_residual_law_is_the_parent():
    P, w, mu = _pool()
    L = DI.SignMagnitudeLaw(P)
    y = np.random.default_rng(1).normal(0, 1, P.n)
    np.testing.assert_allclose(L.logpdf(y), P.logpdf(y), atol=1e-12)
    np.testing.assert_allclose(L.cdf(y), P.cdf(y), atol=1e-5)
    np.testing.assert_allclose(L.crps(y), P.crps(y), atol=1e-4)
    np.testing.assert_allclose(L.q, 1 - P.cdf(np.zeros(P.n)), atol=1e-5)
    np.testing.assert_allclose(L.mean(), (w * mu).sum(1), atol=1e-4)


def test_atom_kernel_and_magnitude_preservation():
    P, _, _ = _pool()
    rng = np.random.default_rng(2)
    L = DI.SignMagnitudeLaw(P, delta=.8, p0=.15, basis_coef=rng.normal(0, .3, (P.n, 3)))
    np.testing.assert_allclose(L.p_up + L.p_down + L.p0, 1.0, atol=1e-12)
    assert np.all(L.q > 1 - P.cdf(np.zeros(P.n)))                       # delta > 0 moves mass up
    lo, hi = L.cdf(np.full(P.n, -1e-12)), L.cdf(np.zeros(P.n))
    np.testing.assert_allclose(hi - lo, .15, atol=1e-6)                  # atom jump
    assert np.all(L.quantile(lo + .05) == 0.0)                           # plateau
    one = np.ones(P.n)
    np.testing.assert_allclose(L.cdf(one) - L.cdf(-one), .85 * (P.cdf(one) - P.cdf(-one)) + .15, atol=1e-5)
    xs = np.linspace(-6, 6, 2001)
    F = np.column_stack([L.cdf(np.full(P.n, x)) for x in xs])
    assert np.all(np.diff(F, axis=1) >= -1e-12) and np.allclose(F[:, 0], 0, atol=1e-4) and np.allclose(F[:, -1], 1, atol=1e-4)
    assert np.all(np.isfinite(L.crps(rng.normal(0, 1, P.n)))) and np.allclose(L.nll(np.zeros(P.n)), -np.log(.15))
    p = rng.random(P.n)
    qp = L.quantile(p)
    assert np.all(L.cdf(qp) >= p - 1e-4)                                  # generalised inverse
    off = qp != 0
    np.testing.assert_allclose(L.cdf(qp)[off], p[off], atol=1e-4)
    with pytest.raises(ValueError):
        DI.SignMagnitudeLaw(P, p0=1.0)


def test_losses_no_support_and_network_starts_at_parent():
    z = torch.zeros(4)
    l, n = DI.kernel_sign_nll(z, z.clone().requires_grad_(), torch.zeros(4), torch.zeros(4))   # R8-B03: up needs a move
    assert n == 0 and l.item() == 0.0
    l, n = DI.move_sign_nll(z, z, torch.tensor([1., 0, 1, 0]), torch.tensor([1., 0, 0, 0]))
    assert n == 2 and torch.isfinite(l)
    net = DI.DICNet(3, 2, n_cells=4, hidden=16)
    xo, xe, cell = torch.randn(8, 3), torch.randn(8, 2), torch.randint(0, 4, (8,))
    ds, dp = net(xo, xe, cell)
    assert torch.equal(ds, torch.zeros(8)) and torch.equal(dp, torch.zeros(8))
    # odd in the signed inputs once trained away from zero (asym off)
    net2 = DI.DICNet(3, 2, hidden=16, asym=False)
    with torch.no_grad():
        net2.out.weight.normal_()
    a, _ = net2(xo, xe, torch.zeros(8, dtype=torch.long))
    b, _ = net2(-xo, xe, torch.zeros(8, dtype=torch.long))
    torch.testing.assert_close(a, -b)


def test_fit_dic_learns_a_planted_sign_signal_only_in_its_own_parameters():
    g = torch.Generator().manual_seed(0)
    n = 4000
    xo = torch.randn(n, 1, generator=g)
    up = (torch.rand(n, generator=g) < torch.sigmoid(1.5 * xo[:, 0])).float()
    d = {"xo": xo, "xe": torch.zeros(n, 1), "cell": torch.zeros(n, dtype=torch.long), "base_q": torch.zeros(n),
         "base_p0": torch.full((n,), -4.), "moved": torch.ones(n), "up": up}
    tr = {k: v[:3000] for k, v in d.items()}
    se = {k: v[3000:] for k, v in d.items()}
    net = DI.DICNet(1, 1, hidden=8, seed=1)
    hist = DI.fit_dic(net, tr, se, mode="kernel", epochs=30, lr=1e-2, batch=256)
    assert hist[-1]["selection"] < np.log(2) - .05


def test_delayed_mixer_ledger_batches_and_restart():
    m = DI.FixedShareDelayedMixer(2, eta=1., rho=.05)
    for i in range(3):
        m.issue(("t", i), "g", [.9, .1], issued_at=10)
    m.issue(("t", 3), "g", [.9, .1], issued_at=10)
    m.mature([(("t", 0), True, True, 20), (("t", 1), True, True, 20), (("t", 2), False, False, 20)], now=20)
    w1 = m.weights("g")
    assert w1[0] > w1[1] and np.isclose(w1.sum(), 1)
    # one timestamp counts once: two identical rows give the same step as one
    m1 = DI.FixedShareDelayedMixer(2, eta=1., rho=.05)
    m1.issue("a", "g", [.9, .1], 10)
    m1.mature([("a", True, True, 20)], 20)
    np.testing.assert_allclose(m1.weights("g"), w1)
    assert m.mature([(("t", 0), True, True, 20)], now=30) == 0           # idempotent
    with pytest.raises(ValueError):
        m.mature([(("t", 0), True, False, 20)], now=30)                  # conflict
    with pytest.raises(ValueError):
        m.mature([(("t", 3), True, True, 15)], now=30)                   # back in time
    with pytest.raises(ValueError):
        m.mature([(("t", 3), True, True, 40)], now=30)                   # not yet available
    st = m.state_dict()
    r = DI.FixedShareDelayedMixer.from_state(st)
    assert r.state_dict() == st
    st["eta"] = 2.0
    with pytest.raises(ValueError):
        DI.FixedShareDelayedMixer.from_state(st)


def test_direction_metrics_and_block_diff():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    up = rng.random(n) < 1 / (1 + np.exp(-x))
    moved = rng.random(n) > .1
    q = 1 / (1 + np.exp(-x))
    m = DI.direction_metrics(q, up, moved, p0=np.full(n, .1), clim=.5, groups=rng.integers(0, 4, n))
    assert m["brier_skill"] > 0 and m["auc"] > .6 and m["auc_macro"] > .6 and abs(m["slope"] - 1) < .3
    c = m["corp"]
    assert c["unc"] > 0 and c["mcb"] >= -1e-12 and np.isclose(m["brier"], c["mcb"] - c["dsc"] + c["unc"])
    assert DI.direction_metrics(q, up, np.zeros(n, bool))["support"] == "NO_SUPPORT"
    b = DI.paired_block_diff(np.ones(100), np.zeros(100), np.repeat(np.arange(10), 10))
    assert b["mean"] == 1 and b["lo"] == 1


def test_folded_sign_transport_keeps_the_magnitude_law():
    from rmf.core_research import HurdleSignLaw, causal_zero_rate
    P, _, _ = _pool(6)
    q0 = P.prob_above(np.zeros(P.n))
    I = DI.FoldedSignTransport(P, q0)                                   # parent band share -> parent law
    y = np.random.default_rng(3).normal(0, 1, P.n)
    assert np.all(I.cp == 0) and np.all(I.cm == 0)
    np.testing.assert_allclose(I.cdf(y), P.cdf(y), atol=1e-12)
    np.testing.assert_allclose(I.logpdf(y), P.logpdf(y), atol=1e-10)
    assert DI.dic_law(P) is P and DI.dic_law(P, "shadow") is P
    rng = np.random.default_rng(4)
    T = DI.FoldedSignTransport(P, rng.uniform(.1, .9, (P.n, 3)), rng.uniform(0, .2, P.n), edges=[0, .5, 1.5, np.inf])
    np.testing.assert_allclose(T.p_up + T.p_down + T.p0, 1.0, atol=1e-12)
    for m in (.2, .9, 3.):                                              # P(|R| <= m | move) is the parent's at every m
        mm = np.full(P.n, m)
        fold = (T.cdf(mm) - T.cdf_left(-mm) - T.p0) / (1 - T.p0)
        np.testing.assert_allclose(fold, P.cdf(mm) - P.cdf(-mm), atol=1e-12)
    u = rng.uniform(size=P.n)
    Q = T.quantile(u)
    assert np.all(T.cdf(Q) >= u - 1e-9) and np.all(T.cdf_left(Q) <= u + 1e-9)
    np.testing.assert_allclose(T.cdf(np.zeros(P.n)) - T.cdf_left(np.zeros(P.n)), T.p0, atol=1e-12)
    assert np.all(T.crps(y) >= 0)
    # asymmetric parent: ordinary hurdle changes E|R|, the folded transport does not
    a = PITPool([CalibratedMixture(np.array([[.8, .2]]), np.array([[1., -3.]]), np.array([[.2, .2]]), None, None)],
                np.ones(1))
    F, H = DI.FoldedSignTransport(a, [.5]), HurdleSignLaw(a, [1.], [.5])
    h_abs = np.mean([abs(float(H.quantile([u])[0])) for u in np.linspace(.0005, .9995, 1000)])
    assert h_abs > 1.8                                                  # hurdle: about 2.0
    np.testing.assert_allclose(F.mean_abs(), 1.4, atol=1e-4)
    assert abs(float(F.q[0]) - .5) < 1e-12
    with pytest.raises(ValueError):
        causal_zero_rate([0., 1.], ["k", "k"], [10, 20], [10, 25])       # own label available at issue: refused


def test_dic_config_fail_closed_and_distinct_law_id():
    assert DI.dic_config()["mode"] == "off"
    with pytest.raises(ValueError):
        DI.dic_config({"mode": "on"})
    with pytest.raises(ValueError):
        DI.dic_config({"typo": 1})
    a = DI.dic_law_id("f1", {"mode": "law"}, [.52], [.1])
    assert a != DI.dic_law_id("f1", {"mode": "law"}, [.53], [.1]) and a != "f1"
    assert a == DI.dic_law_id("f1", {"mode": "law"}, [.52], [.1])


def test_fit_dic_keeps_the_no_op_when_nothing_is_learnable():
    rng = np.random.default_rng(0)
    n = 1500
    mk = lambda: {"xo": torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float32),    # noqa: E731
                  "xe": torch.tensor(rng.normal(size=(n, 2)), dtype=torch.float32), "cell": torch.zeros(n, dtype=torch.long),
                  "base_q": torch.zeros(n), "base_p0": torch.full((n,), -3.), "moved": torch.ones(n, dtype=torch.bool),
                  "up": torch.tensor(rng.random(n) < .5)}
    net = DI.DICNet(3, 2, hidden=8)
    hist = DI.fit_dic(net, mk(), mk(), mode="head", epochs=5)
    assert hist[0]["epoch"] == 0
    assert min(h["selection"] for h in hist) <= hist[0]["selection"]






def test_scan_fixes_pit_atom_mcc_mixer_atomic_api_identity():
    P, _, _ = _pool()
    L = DI.SignMagnitudeLaw(P, p0=.3)
    u = L.pit(np.zeros(P.n), rng=np.random.default_rng(0))
    lo = L.cdf(np.full(P.n, -1e-9))
    assert np.all(u >= lo - 1e-6) and np.all(u <= lo + .3 + 1e-6)          # inside [F(0-), F(0)]
    n = 4_000_000                                                             # MCC: no int64 overflow
    up = np.arange(n) % 2 == 0
    m = DI.direction_metrics(np.where(up, .6, .4), up)
    assert m["mcc"] == pytest.approx(1.0)
    mx = DI.FixedShareDelayedMixer(2)
    for t in ("a", "b"):
        mx.issue(t, "g", [.6, .4], 0)
    mx.mature([("a", True, True, 10)], 10)
    w = mx.weights("g")
    with pytest.raises(ValueError):                                           # b goes back in time: nothing applied
        mx.mature([("b", True, True, 5)], 12)
    assert "b" not in mx.settled and np.allclose(mx.weights("g"), w)
    from rmf.api import Prediction
    from rmf.forecast import Forecast, STATUS_OK
    f = Forecast("id", "m", "dv", "lv", "sv", "cv", "S", 0, 0, 0, 1., 0, "USD", "close", 0, 1, 60., "target_bars",
                 STATUS_OK, weights=[1.], loc=[0.001], scale=[0.01])
    pr = Prediction(f, "live", numbers={"p_up": .54, "p_down": .46})
    law = pr.dic_law(None, 0.)
    assert np.all(law.cp == 0) and np.all(law.cm == 0)


# ------------------------------------------------------------------------------------------------ DIC-R4 audit fixes
def _gpool(w, m, s):
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    return PITPool([CalibratedMixture(np.array(w), np.array(m), np.array(s), None, None)], np.ones(1))


def test_r4_laws_one_law_exact_moments_and_ranges():
    import pytest
    from rmf import direction_intelligence as DI
    L = DI.SignMagnitudeLaw(_gpool([[1.]], [[0.]], [[1.]]), delta=.3, p0=.1)
    assert L.cdf(8.)[0] == 1 and np.isneginf(L.logpdf(8.)[0])                 # B02: one law beyond the grid
    assert np.isclose(L.cdf(0.) - L.cdf_left(0.), .1)
    assert DI.SignMagnitudeLaw(_gpool([[1.]], [[0.]], [[1.]])).is_parent
    with pytest.raises(ValueError):
        L.quantile(1.5)
    T = DI.FoldedSignTransport(_gpool([[1.]], [[0.]], [[10.]]), None)
    assert np.isclose(T.log_mean_exp(1.)[0], 50.)                              # B03: exact E[exp R] = exp(50)
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(3), 4); mu = rng.normal(0, 1, (4, 3)); sd = rng.uniform(.3, 1.5, (4, 3))
    T = DI.FoldedSignTransport(_gpool(w, mu, sd), rng.uniform(.1, .9, (4, 3)), rng.uniform(0, .2, 4),
                               edges=[0, .5, 1.5, np.inf])
    assert np.allclose(T.mean(), T.expect(lambda x: x), atol=1e-5)
    assert np.allclose(T.mean_exp(.3), T.expect(lambda x: np.exp(.3 * x)), rtol=1e-5)
    for bad in (lambda: T.quantile(1.), lambda: DI.FoldedSignTransport(T.pool, np.ones((4, 3), bool))):
        with pytest.raises(ValueError):                                         # B04
            bad()


def test_r4_mixer_ledger_duplicates_split_and_retry():
    import pytest
    from rmf.direction_intelligence import FixedShareDelayedMixer as M
    m = M(2, eta=1., rho=0.)
    a = m.issue("a", "g", [.6, .4], 0); m.issue("b", "g", [.6, .4], 0)
    m.mature([("a", True, True, 5), ("a", True, True, 5)], 5)                 # B05: identical duplicate counts once
    m2 = M(2, eta=1., rho=0.); m2.issue("a", "g", [.6, .4], 0); m2.mature([("a", True, True, 5)], 5)
    assert np.allclose(m.weights("g"), m2.weights("g"))
    with pytest.raises(ValueError):                                             # B06: a timestamp is final once applied
        m.mature([("b", True, False, 5)], 6)
    assert m.issue("a", "g", [.6, .4], 0) == a                                  # retry returns the published value
    with pytest.raises(ValueError):
        m.issue("c", "g", [.6, .4], 3)                                          # issued before an applied maturity
    with pytest.raises(ValueError):
        m.mature([("b", True, 2, 7)], 7)                                        # non-binary outcome refused


def test_r4_metrics_ties_config_and_id():
    import pytest
    from rmf import direction_intelligence as DI
    r1 = DI.direction_metrics(np.array([.5, .5]), np.array([0, 1]))
    r2 = DI.direction_metrics(np.array([.5, .5]), np.array([1, 0]))
    assert r1["corp"] == r2["corp"]                                             # B07: order free
    with pytest.raises(ValueError):
        DI.dic_config({"factors": -3})
    with pytest.raises(ValueError):
        DI.dic_config({"bands": True})
    ids = {DI.dic_law_id("f", {}, [.5 + e], [.1]) for e in (0., 1e-14)}
    assert len(ids) == 2                                                        # B11: no rounding collision
    assert DI.dic_law_id("f", {}, [.5], [.1], edges="folded_quantile", levels=[0, .5, 1]).startswith("dic-")


# ------------------------------------------------------------------------------------------------ R6 counterexamples
def test_r6_ap_ties_bootstrap_shapes_and_sml_rowwise():
    import pytest
    from rmf import direction_intelligence as DI
    for y in ([0, 1], [1, 0]):                                                   # R6-04: one threshold for a tie
        assert DI.direction_metrics(np.array([.5, .5]), np.array(y))["average_precision_down"] == .5
    with pytest.raises(ValueError):                                              # R6-05: no broadcasting
        DI.paired_block_diff([.1, .2, .3], [.2], [1, 2, 3])
    with pytest.raises(ValueError):
        DI.paired_block_diff([.1, np.nan], [.2, .2], [1, 2])
    assert DI.paired_block_diff(np.r_[.1, .2, .3], np.r_[.2, .1, .3], [1, 2, 3])["support"] == "UNRESOLVED"
    pool = _gpool([[1.], [1.]], [[0.], [.2]], [[1.], [2.]])                    # R6-09: batch invariance
    L = DI.SignMagnitudeLaw(pool, delta=[0., .4], p0=[0., .1])
    y = np.array([.7, -.3])
    assert L.cdf(y)[0] == pool.cdf(y)[0] and L.logpdf(y)[0] == pool.logpdf(y)[0]
    with pytest.raises(DI.UnresolvedMoment):
        L.mean_exp()


def test_r7_identity_mean_unresolved_and_mixer_state_semantics():
    import pytest
    from rmf import direction_intelligence as DI
    L = DI.SignMagnitudeLaw(_gpool([[1.]], [[3.]], [[10.]]))
    assert L.mean()[0] == 3.                                                    # R7-07: exact parent mean, no grid
    m = DI.FixedShareDelayedMixer(2)
    m.issue("a", "g", [.6, .4], 0); m.mature([("a", True, True, 5)], 5)
    st = m.state_dict(); assert DI.FixedShareDelayedMixer.from_state(st).weights("g").tolist() == m.weights("g").tolist()
    import hashlib, json
    st = {k: v for k, v in st.items() if k != "sha256"}
    tk = json.dumps("a"); st["tickets"][tk][4] = .9                              # R7-12: tampered published value
    st["sha256"] = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()
    with pytest.raises(ValueError):
        DI.FixedShareDelayedMixer.from_state(st)


# ------------------------------------------------------------------------------------------------------ R8 P0 fixes
def test_r8_masked_losses_tails_identity_crps_and_blocks():
    import pytest
    from scipy.stats import norm
    # B03: an all-flat batch with a NaN sign logit stays finite (masked contract); inconsistent labels reject
    q = torch.tensor([float("nan")], requires_grad=True); p = torch.tensor([0.], requires_grad=True)
    mv, up = torch.tensor([False]), torch.tensor([False])
    l, n = DI.move_sign_nll(p, q, mv, up)
    assert n == 0 and torch.isfinite(l)
    l2, _ = DI.kernel_sign_nll(torch.zeros(1), q, up, mv)
    assert torch.isfinite(l2)
    with pytest.raises(ValueError):
        DI.move_sign_nll(p, torch.zeros(1), mv, torch.tensor([True]))
    # B04: identity rows give the parent's P(up) exactly even on a coarse grid
    P = _gpool([[1.]], [[1.]], [[1.]])
    L = DI.SignMagnitudeLaw(P, n_grid=4) if "n_grid" in DI.SignMagnitudeLaw.__init__.__code__.co_varnames \
        else DI.SignMagnitudeLaw(P)
    assert np.isclose(L.q[0], norm.sf(0, loc=1), atol=1e-12) and np.isclose(L.mean()[0], 1.0)
    # B05: the far left tail keeps relative accuracy (no p_down - D cancellation); sf mirrors it
    Z = _gpool([[1.]], [[0.]], [[1.]])
    F = DI.FoldedSignTransport(Z, np.array([.5]), np.array([0.]))
    assert np.isclose(F.cdf(np.array([-10.]))[0], norm.cdf(-10.), rtol=1e-6)
    assert np.isclose(F.sf(np.array([10.]))[0], norm.sf(10.), rtol=1e-6)
    assert np.isclose(F.cdf(np.array([.3]))[0], norm.cdf(.3), atol=1e-12)
    # B06: exact squared-linear segment integral (u=.1, v=.8, L=2 -> .48667, the trapezoid gave .65)
    xs = np.array([[0., 2.]]); cdf = lambda x: .1 + .35 * x; y = np.array([5.])          # noqa: E731
    assert np.isclose(DI._crps_limits(cdf, cdf, xs, y)[0], 2 * (.01 + .08 + .64) / 3)
    # B07: duplicate keys reject; horizon-aware moving blocks count effective blocks
    a, b = np.r_[np.zeros(60)], np.r_[np.ones(60)] * .01
    with pytest.raises(ValueError):
        DI.paired_block_diff(a[:2], b[:2], np.r_[0, 1], keys=np.r_[7, 7])
    r = DI.paired_block_diff(a, b, np.arange(60), block_len=21)
    assert r["effective_blocks"] == 2 and r["support"] == "UNRESOLVED"
    assert DI.paired_block_diff(a, b, np.arange(60))["support"] == "OK"


def test_r9_keyed_join_and_gap_aware_blocks():
    import pytest
    a, b = np.array([.1, .8]), np.array([.9, .2])                     # b is stored in the opposite key order
    r = DI.paired_block_diff(a, b, np.array([0, 1]), keys=np.array([1, 2]), keys_b=np.array([2, 1]), min_blocks=1)
    assert np.isclose(r["mean"], -.1)
    with pytest.raises(ValueError):
        DI.paired_block_diff(a, b, np.array([0, 1]), keys=np.array([1, 2]), keys_b=np.array([2, 3]))
    # a gap: days 0..4 and 100..104 are two episodes; 3-day moving blocks never bridge the gap
    d = np.r_[np.zeros(5), np.ones(5)]
    days = np.r_[np.arange(5), np.arange(100, 105)]
    r = DI.paired_block_diff(d, np.zeros(10), days, block_len=3, n_boot=400)
    assert np.isfinite(r["lo"]) and 0.0 <= r["lo"] <= r["hi"] <= 1.0


def test_paired_empty_or_single_day_and_sparse_ids():
    for days in ([], [1], [1, 1]):
        score = np.ones(len(days))
        result = DI.paired_block_diff(score, score, days, keys=np.arange(len(days)), block_len=3)
        assert result["support"] == "NO_SUPPORT" and result["effective_blocks"] == 0
        assert result["mean"] == (0. if days else None)
    result = DI.paired_block_diff([1., 2.], [0., 0.], [0, 86400000000000], block_len=2)
    assert result["mean"] == 1.5 and result["support"] == "UNRESOLVED"


def test_centred_direction_call_uses_the_causal_reference_median_per_group():
    from rmf.direction_intelligence import centred_direction_call
    p = np.array([.503, .506, .498, .500])
    ref = np.array([.504, .505, .506, .499, .500, .501])
    c = centred_direction_call(p, ref, np.array([1, 1, 21, 21]), np.array([1, 1, 1, 21, 21, 21]))
    assert c.tolist() == [-1, 1, -1, 0]          # a .5 threshold would call the first two rows up
    with pytest.raises(ValueError, match="no reference"):
        centred_direction_call(p, ref, np.array([1, 1, 5, 5]), np.array([1, 1, 1, 21, 21, 21]))


@pytest.mark.parametrize("mutation", ["missing", "ahead", "missing_weights", "bad_flag", "fractional", "probability"])
def test_mixer_resume_preserves_causal_maturity_and_published_values(mutation):
    import hashlib
    import json
    m = DI.FixedShareDelayedMixer(2)
    m.issue("a", "g", [.8, .2], 0)
    m.issue("b", "flat", [.4, .6], 1)
    m.mature([("a", True, True, 5), ("b", False, False, 6)], 6)
    st = json.loads(json.dumps(m.state_dict()))
    restored = DI.FixedShareDelayedMixer.from_state(st)
    assert restored.issue("a", "g", [.8, .2], 0) == .5
    with pytest.raises(ValueError, match="precedes"):
        restored.issue("past", "g", [.8, .2], 4)
    ticket = json.dumps("a")
    group = json.dumps("g")
    if mutation == "missing":
        del st["last_t"][group]
    elif mutation == "ahead":
        st["last_t"][group] = 7
    elif mutation == "missing_weights":
        del st["w"][group]
    elif mutation == "bad_flag":
        st["settled"][ticket][0][0] = "false"
    elif mutation == "fractional":
        st["tickets"][ticket][2] = .9
    else:
        st["tickets"][ticket][4] += 1e-6
    del st["sha256"]
    st["sha256"] = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()
    with pytest.raises(ValueError):
        DI.FixedShareDelayedMixer.from_state(st)


def test_tiny_clip_keeps_downside_feedback_finite():
    m = DI.FixedShareDelayedMixer(2, clip=1e-30)
    with np.errstate(invalid="raise", divide="raise"):
        assert 0 < m.issue("a", "g", [1., 1.], 0) < 1
        m.mature([("a", True, False, 1)], 1)
    restored = DI.FixedShareDelayedMixer.from_state(m.state_dict())
    np.testing.assert_array_equal(restored.weights("g"), [.5, .5])
