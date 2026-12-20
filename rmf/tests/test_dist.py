"""GMM distribution math: torch twin vs numpy twin vs scipy / quadrature / Monte Carlo."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import integrate, stats

from rmf import dist


def rand_mix(rng, shape=(), k=4, sigma_lo=0.3, sigma_hi=3.0):
    logits = rng.normal(size=shape + (k,))
    mu = rng.normal(scale=1.5, size=shape + (k,))
    sigma = np.exp(rng.uniform(np.log(sigma_lo), np.log(sigma_hi), size=shape + (k,)))
    return logits, mu, sigma


def t64(*arrs, **kw):
    return tuple(torch.as_tensor(np.asarray(a), dtype=torch.float64, **kw) for a in arrs)


def scipy_pdf_cdf(logits, mu, sigma, y):
    w = np.exp(logits - logits.max())
    w /= w.sum()
    return (w * stats.norm.pdf(y, mu, sigma)).sum(), (w * stats.norm.cdf(y, mu, sigma)).sum()


# ---------------------------------------------------------------------------------------------------------------------
def test_logpdf_cdf_vs_scipy_both_twins():
    rng = np.random.default_rng(0)
    logits, mu, sigma = rand_mix(rng, (6,), 4)
    y = rng.normal(scale=2.0, size=6)
    lt, mt, st, yt = t64(logits, mu, sigma, y)
    lp_t, cdf_t = dist.gmm_logpdf(lt, mt, st, yt).numpy(), dist.gmm_cdf(lt, mt, st, yt).numpy()
    lp_n, cdf_n = dist.gmm_logpdf_np(logits, mu, sigma, y), dist.gmm_cdf_np(logits, mu, sigma, y)
    for i in range(6):
        pdf, cdf = scipy_pdf_cdf(logits[i], mu[i], sigma[i], y[i])
        assert lp_t[i] == pytest.approx(math.log(pdf), abs=1e-10)
        assert lp_n[i] == pytest.approx(math.log(pdf), abs=1e-10)
        assert cdf_t[i] == pytest.approx(cdf, abs=1e-12)
        assert cdf_n[i] == pytest.approx(cdf, abs=1e-12)
    assert np.allclose(dist.gmm_nll_np(logits, mu, sigma, y), -lp_n)
    assert np.allclose(dist.gmm_nll(lt, mt, st, yt).numpy(), -lp_t)
    # survival function is the complement (and tail accurate)
    assert np.allclose(dist.gmm_prob_above_np(logits, mu, sigma, y), 1 - cdf_n, atol=1e-12)
    assert np.allclose(dist.gmm_prob_above(lt, mt, st, yt).numpy(), 1 - cdf_t, atol=1e-12)
    far = np.full(6, 40.0)
    assert np.all(dist.gmm_prob_above_np(logits, mu, sigma, far) < 1e-30)
    assert np.all(dist.gmm_prob_above_np(logits, mu, sigma, far) >= 0)


def test_logpdf_integrates_to_one():
    rng = np.random.default_rng(1)
    logits, mu, sigma = rand_mix(rng, (), 4)
    xs = np.linspace(-60, 60, 400001)
    pdf = np.exp(dist.gmm_logpdf_np(np.broadcast_to(logits, (xs.size, 4)), np.broadcast_to(mu, (xs.size, 4)),
                                    np.broadcast_to(sigma, (xs.size, 4)), xs))
    assert np.trapezoid(pdf, xs) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_crps_vs_numerical_integration(seed):
    rng = np.random.default_rng(seed)
    logits, mu, sigma = rand_mix(rng, (), 4)

    def cdf_at(xs):
        return dist.gmm_cdf_np(np.broadcast_to(logits, (xs.size, 4)), np.broadcast_to(mu, (xs.size, 4)),
                               np.broadcast_to(sigma, (xs.size, 4)), xs)

    for y in rng.normal(scale=2.0, size=3):
        left, right = np.linspace(-80, y, 320001), np.linspace(y, 80, 320001)     # split at the jump of 1{x >= y}
        ref = np.trapezoid(cdf_at(left) ** 2, left) + np.trapezoid((1 - cdf_at(right)) ** 2, right)
        assert dist.gmm_crps_np(logits, mu, sigma, y) == pytest.approx(ref, abs=1e-6)
        lt, mt, st, yt = t64(logits, mu, sigma, y)
        assert float(dist.gmm_crps(lt, mt, st, yt)) == pytest.approx(ref, abs=1e-6)


def test_crps_single_gaussian_closed_form_and_mc():
    rng = np.random.default_rng(3)
    m, s, y = 0.4, 1.7, -0.9
    z = (y - m) / s
    ref = s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
    assert dist.gmm_crps_np(np.zeros(1), np.array([m]), np.array([s]), y) == pytest.approx(ref, abs=1e-12)
    # Monte Carlo of the definition E|X-y| - 0.5 E|X-X'| for a genuine mixture
    logits, mu, sigma = rand_mix(rng, (), 3)
    n = 600_000
    xs = dist.gmm_sample_np(rng, logits, mu, sigma, n)
    xs2 = dist.gmm_sample_np(rng, logits, mu, sigma, n)
    for y in (-1.0, 0.3, 2.5):
        mc = np.abs(xs - y).mean() - 0.5 * np.abs(xs - xs2).mean()
        assert dist.gmm_crps_np(logits, mu, sigma, y) == pytest.approx(mc, abs=6e-3)


def test_moments_vs_monte_carlo_and_arithmetic_moments():
    rng = np.random.default_rng(4)
    logits, mu, sigma = rand_mix(rng, (), 4, 0.2, 1.0)
    n = 1_500_000
    x = dist.gmm_sample_np(rng, logits, mu, sigma, n)
    assert dist.gmm_mean_np(logits, mu, sigma) == pytest.approx(x.mean(), abs=6e-3)
    assert dist.gmm_var_np(logits, mu, sigma) == pytest.approx(x.var(), rel=1e-2)
    lt, mt, st = t64(logits, mu, sigma)
    assert float(dist.gmm_mean(lt, mt, st)) == pytest.approx(dist.gmm_mean_np(logits, mu, sigma), abs=1e-12)
    assert float(dist.gmm_var(lt, mt, st)) == pytest.approx(dist.gmm_var_np(logits, mu, sigma), abs=1e-12)
    # log-return space with small scale: E[e^r - 1], Var[e^r], P(e^r - 1 > thr)
    scale = 0.05
    loc, s = dist.to_log_return_np(mu, sigma, np.array(scale), 1.3)
    assert np.allclose(loc, mu * scale) and np.allclose(s, sigma * 1.3 * scale)
    r = dist.gmm_sample_np(rng, logits, loc, s, n)
    am, av = dist.gmm_arith_mean_np(logits, loc, s), dist.gmm_arith_var_np(logits, loc, s)
    assert am == pytest.approx(np.expm1(r).mean(), abs=2e-4)
    assert av == pytest.approx(np.exp(r).var(), rel=2e-2)
    thr = 0.01
    p = dist.gmm_prob_above_np(logits, loc, s, np.log1p(thr))
    assert p == pytest.approx((np.expm1(r) > thr).mean(), abs=2e-3)
    ltr, mtr, st_r = t64(logits, loc, s)
    assert float(dist.gmm_arith_mean(ltr, mtr, st_r)) == pytest.approx(am, abs=1e-12)
    assert float(dist.gmm_arith_var(ltr, mtr, st_r)) == pytest.approx(av, rel=1e-9)


def test_to_log_return_torch_numpy_agree_with_broadcast_cal():
    rng = np.random.default_rng(5)
    logits, mu, sigma = rand_mix(rng, (3, 2), 4)
    scale = rng.uniform(0.01, 0.2, size=(3, 2))
    cal = rng.uniform(0.8, 1.2, size=(3, 2))
    loc_n, s_n = dist.to_log_return_np(mu, sigma, scale, cal)
    mt, st, sc, cl = t64(mu, sigma, scale, cal)
    loc_t, s_t = dist.to_log_return(mt, st, sc, cl)
    assert np.allclose(loc_t.numpy(), loc_n) and np.allclose(s_t.numpy(), s_n)
    loc1, s1 = dist.to_log_return(mt, st, sc)           # cal defaults to 1
    assert np.allclose(s1.numpy(), sigma * scale[..., None])
    loc2, s2 = dist.to_log_return(mt, st, sc, torch.tensor(1.5, dtype=torch.float64))
    assert np.allclose(s2.numpy(), sigma * 1.5 * scale[..., None])


def test_quantile_monotone_inverts_cdf_and_twins_agree():
    rng = np.random.default_rng(6)
    logits, mu, sigma = rand_mix(rng, (5,), 4)
    ps = np.array([1e-9, 1e-4, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1 - 1e-4, 1 - 1e-9])
    q_n = dist.gmm_quantile_np(logits, mu, sigma, ps)
    assert q_n.shape == (5, ps.size)
    assert np.all(np.diff(q_n, axis=-1) > 0)
    cdf_back = dist.gmm_cdf_np(np.repeat(logits[:, None], ps.size, 1), np.repeat(mu[:, None], ps.size, 1),
                               np.repeat(sigma[:, None], ps.size, 1), q_n)
    assert np.allclose(cdf_back, ps[None, :], atol=1e-10)
    lt, mt, st = t64(logits, mu, sigma)
    q_t = dist.gmm_quantile(lt, mt, st, ps).numpy()
    assert np.allclose(q_t, q_n, atol=1e-9)
    # scalar p -> no trailing axis; float32 input comes back as float32
    assert dist.gmm_quantile_np(logits, mu, sigma, 0.5).shape == (5,)
    q32 = dist.gmm_quantile(lt.float(), mt.float(), st.float(), 0.5)
    assert q32.dtype == torch.float32 and q32.shape == (5,)
    assert np.allclose(q32.numpy(), dist.gmm_quantile_np(logits, mu, sigma, 0.5), atol=1e-5)
    with pytest.raises(ValueError):
        dist.gmm_quantile_np(logits, mu, sigma, 0.0)
    with pytest.raises(ValueError):
        dist.gmm_quantile(lt, mt, st, 1.0)
    # monotone also for a heavy two-scale mixture
    lg2 = np.array([0.0, 0.0])
    q2 = dist.gmm_quantile_np(lg2, np.array([0.0, 0.0]), np.array([0.05, 50.0]), np.linspace(0.001, 0.999, 999))
    assert np.all(np.diff(q2) > 0)


def test_union_is_equal_weight_mixture_of_members():
    rng = np.random.default_rng(7)
    mixes = [rand_mix(rng, (4,), k) for k in (2, 3, 4)]
    lg, mu, sg = dist.union(mixes)
    assert lg.shape == (4, 9) and mu.shape == (4, 9)
    w = np.exp(lg)
    assert np.allclose(w.sum(-1), 1.0)
    y = rng.normal(size=4)
    cdf_u = dist.gmm_cdf_np(lg, mu, sg, y)
    cdf_m = np.mean([dist.gmm_cdf_np(*m, y) for m in mixes], axis=0)
    assert np.allclose(cdf_u, cdf_m, atol=1e-12)
    crps_u = dist.gmm_crps_np(lg, mu, sg, y)
    assert np.all(np.isfinite(crps_u))
    lt = dist.union([t64(*m) for m in mixes])
    assert np.allclose(dist.gmm_cdf(*lt, torch.as_tensor(y)).numpy(), cdf_m, atol=1e-12)
    wl = dist.union(mixes, weights=[1, 1, 2])
    assert np.allclose(np.exp(wl[0]).sum(-1), 1.0)
    with pytest.raises(ValueError):
        dist.union([])


def test_numpy_and_torch_twins_agree_all_functions():
    rng = np.random.default_rng(8)
    logits, mu, sigma = rand_mix(rng, (3, 5), 4)
    y = rng.normal(size=(3, 5))
    lt, mt, st, yt = t64(logits, mu, sigma, y)
    pairs = [(dist.gmm_crps, dist.gmm_crps_np), (dist.gmm_nll, dist.gmm_nll_np), (dist.gmm_cdf, dist.gmm_cdf_np),
             (dist.gmm_logpdf, dist.gmm_logpdf_np), (dist.gmm_prob_above, dist.gmm_prob_above_np)]
    for ft, fn in pairs:
        assert np.allclose(ft(lt, mt, st, yt).numpy(), fn(logits, mu, sigma, y), atol=1e-11), fn.__name__
    for ft, fn in [(dist.gmm_mean, dist.gmm_mean_np), (dist.gmm_var, dist.gmm_var_np),
                   (dist.gmm_arith_mean, dist.gmm_arith_mean_np), (dist.gmm_arith_var, dist.gmm_arith_var_np)]:
        assert np.allclose(ft(lt, mt, st).numpy(), fn(logits, mu, sigma), atol=1e-11), fn.__name__


@pytest.mark.parametrize("fn", ["gmm_nll", "gmm_crps", "gmm_cdf", "gmm_prob_above"])
def test_gradcheck_float64(fn):
    rng = np.random.default_rng(9)
    logits, mu, sigma = rand_mix(rng, (3,), 3)
    y = rng.normal(size=3)
    lt, mt, st, yt = t64(logits, mu, sigma, y)
    for t in (lt, mt, st):
        t.requires_grad_(True)
    f = getattr(dist, fn)
    assert torch.autograd.gradcheck(lambda a, b, c: f(a, b, c, yt), (lt, mt, st), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_float32_extremes_finite_and_close_to_float64():
    ys = [-30.0, -3.0, 0.0, 0.7, 30.0]
    sigmas = [0.05, 0.5, 5.0, 50.0]
    rng = np.random.default_rng(10)
    n_bad = 0
    for sg in sigmas:
        for y in ys:
            logits = rng.normal(size=(1, 4))
            mu = rng.uniform(-3, 3, size=(1, 4))
            sigma = np.full((1, 4), sg) * rng.uniform(1.0, 1.0, size=(1, 4))
            sigma[0, 1] = max(0.05, sg / 3)                       # mixed scales inside one mixture
            lt, mt, st = (torch.tensor(a, dtype=torch.float32, requires_grad=True) for a in (logits, mu, sigma))
            yt = torch.tensor([y], dtype=torch.float32)
            nll, crps = dist.gmm_nll(lt, mt, st, yt), dist.gmm_crps(lt, mt, st, yt)
            cdf = dist.gmm_cdf(lt, mt, st, yt)
            (nll.sum() + crps.sum() + cdf.sum()).backward()
            for t in (nll, crps, cdf, lt.grad, mt.grad, st.grad):
                assert torch.isfinite(t).all(), (sg, y)
            ref_nll = dist.gmm_nll_np(logits, mu, sigma, np.array([y]))
            ref_crps = dist.gmm_crps_np(logits, mu, sigma, np.array([y]))
            assert np.allclose(nll.detach().numpy(), ref_nll, rtol=2e-4, atol=2e-4), (sg, y)
            assert np.allclose(crps.detach().numpy(), ref_crps, rtol=2e-4, atol=2e-3), (sg, y)
            assert 0.0 <= float(cdf.detach()) <= 1.0
            n_bad += int(float(crps.detach()) < -1e-3)
    assert n_bad == 0


def test_float32_extremes_batched_values_and_grads_finite():
    g = torch.Generator().manual_seed(0)
    b, k = 4096, 4
    logits = torch.randn(b, k, generator=g)
    mu = torch.rand(b, k, generator=g) * 6 - 3
    sigma = torch.exp(torch.rand(b, k, generator=g) * (math.log(50) - math.log(0.05)) + math.log(0.05))
    y = torch.rand(b, generator=g) * 60 - 30
    for t in (logits, mu, sigma):
        t.requires_grad_(True)
    loss = dist.gmm_nll(logits, mu, sigma, y).mean() + dist.gmm_crps(logits, mu, sigma, y).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(t.grad).all() for t in (logits, mu, sigma))
    crps = dist.gmm_crps(logits, mu, sigma, y).detach()
    assert (crps >= -1e-3).all()

@pytest.mark.parametrize("inactive", [False, True])
def test_nll_tail_gradients_preserve_responsibilities(inactive):
    # A normal return after a flat prefix can be about 5000 model-scale units.
    values = [0.0, -1.0, -torch.inf] if inactive else [0.0, -1.0]
    logits = torch.tensor(values, requires_grad=True)
    mu = torch.tensor([0.0, 0.0, 5000.0] if inactive else [0.0, 0.0], requires_grad=True)
    sigma = torch.ones_like(mu, requires_grad=True)
    y = torch.tensor(5000.0)
    loss = dist.gmm_nll(logits, mu, sigma, y)
    loss.backward()
    weights = logits.detach().softmax(dim=-1)
    torch.testing.assert_close(loss, y.square() / 2 + math.log(2 * math.pi) / 2)
    torch.testing.assert_close(mu.grad, -y * weights, rtol=2e-7, atol=0)
    torch.testing.assert_close(sigma.grad, (1 - y.square()) * weights, rtol=2e-7, atol=0)
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits), atol=1e-7, rtol=0)
    numpy_score = dist.gmm_nll_np(logits.detach().numpy(), mu.detach().numpy(), sigma.detach().numpy(), y.numpy())
    assert numpy_score == pytest.approx(5000.0 ** 2 / 2 + math.log(2 * math.pi) / 2, abs=2e-9, rel=0)


@pytest.mark.parametrize(("dtype", "margin"), [(torch.float32, 6.0), (torch.float64, 10.0)])
def test_brier_uses_the_correct_tail_in_value_and_gradient(dtype, margin):
    mu = torch.tensor([[margin], [-margin]], dtype=dtype, requires_grad=True)
    logits, sigma = torch.zeros_like(mu), torch.ones_like(mu)
    y = torch.tensor([1.0, 0.0], dtype=dtype)
    score = dist.gmm_brier_up(logits, mu, sigma, y)
    score.sum().backward()
    p_wrong = 0.5 * math.erfc(margin / math.sqrt(2))
    grad = -2 * p_wrong * math.exp(-0.5 * margin ** 2) / math.sqrt(2 * math.pi)
    torch.testing.assert_close(score, torch.full_like(y, p_wrong ** 2), atol=0, rtol=1e-5)
    torch.testing.assert_close(mu.grad, mu.new_tensor([[grad], [-grad]]), atol=0, rtol=1e-5)
    numpy_score = dist.gmm_brier_up_np(logits.numpy(), mu.detach().numpy(), sigma.numpy(), y.numpy())
    np.testing.assert_allclose(numpy_score, p_wrong ** 2, atol=0, rtol=1e-12)

@pytest.mark.parametrize("width", [1e-24, 1e20])
def test_crps_pair_width_keeps_representable_value_and_gradient(width):
    sigma = torch.tensor([width], dtype=torch.float32, requires_grad=True)
    logits, mu = torch.zeros_like(sigma), torch.zeros_like(sigma)
    score = dist.gmm_crps(logits, mu, sigma, torch.tensor(0.0))
    score.backward()
    factor = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    torch.testing.assert_close(score, torch.tensor(width * factor), atol=0, rtol=5e-7)
    torch.testing.assert_close(sigma.grad, torch.tensor([factor]), atol=0, rtol=5e-7)

@pytest.mark.parametrize("tempered", [False, True])
def test_nll_distinguishes_close_tail_components(tempered):
    from rmf.loss_options import temper_nll_z

    def gradients(dtype, implementation):
        logits = torch.tensor([0.0, -0.25, 0.0], dtype=dtype, requires_grad=True)
        mu = torch.tensor([0.0, 0.0001, -0.0001], dtype=dtype, requires_grad=True)
        sigma = torch.tensor([1.0, 1.0, 1.0 + 2**-23], dtype=dtype, requires_grad=True)
        y = torch.tensor(5000.0, dtype=dtype, requires_grad=True)
        value = implementation(logits, mu, sigma, y)
        if tempered:
            value = temper_nll_z(value, soft_cap=40.0, tau=5.0)
        return torch.autograd.grad(value, (logits, mu, sigma, y))

    def reference(logits, mu, sigma, y):
        z = (y - mu) / sigma
        return -torch.logsumexp(torch.log_softmax(logits, -1) - z.square() / 2 -
                                sigma.log() - math.log(2 * math.pi) / 2, dim=-1)

    want = gradients(torch.float64, reference)
    got = gradients(torch.float32, dist.gmm_nll)
    for actual, expected in zip(got, want, strict=True):
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=0)
