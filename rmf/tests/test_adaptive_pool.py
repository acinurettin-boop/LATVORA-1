import numpy as np
import pytest
from rmf import dist as D
from rmf.adaptive_pool import (
    ARMS, DAY_NS, RAW_FLOOR, candidate_laws, causal_weights,
    pool_candidates, score_candidates,
)


def _history():
    n = 100
    a = np.arange(n, dtype=np.int64) * DAY_NS
    d = np.ones(n, dtype=np.int64)
    h = np.ones(n, dtype=np.int64)
    loss = np.tile([.9, .8, .7, 1., 1.1], (n, 1))
    return a, d, h, loss


def _weights(q, a, d, h, loss, label=None, qd=None, qh=None):
    q = np.asarray(q, dtype=np.int64)
    return causal_weights(q, np.ones_like(q) if qd is None else qd,
                          np.ones_like(q) if qh is None else qh,
                          history_asof=a, label_available=a + DAY_NS if label is None else label,
                          history_d=d, history_h=h, history_loss=loss, half_life_days=21)


def test_strict_maturity_and_cold_start():
    a, d, h, loss = _history()
    w = _weights([32 * DAY_NS, 33 * DAY_NS, 70 * DAY_NS], a, d, h, loss)
    np.testing.assert_array_equal(w[0], [1., 0., 0., 0., 0.])
    assert w[1, 2] > 0. and w[2, 2] > w[2, 3]
    assert np.all(w[:, 0] >= RAW_FLOOR - 1e-12)
    np.testing.assert_allclose(w.sum(1), 1.)


def test_no_future_labels_same_time_or_cross_cell_leakage():
    a, d, h, loss = _history()
    q = np.array([70, 70, 80]) * DAY_NS
    before = _weights(q, a, d, h, loss)
    changed = loss.copy()
    changed[a + DAY_NS >= q[0]] += np.arange(len(ARMS)) * 100.
    after = _weights(q, a, d, h, changed)
    np.testing.assert_array_equal(before[:2], after[:2])
    np.testing.assert_array_equal(before[0], before[1])
    h2 = h.copy()
    h2[:] = 2
    np.testing.assert_array_equal(_weights(q, a, d, h2, loss),
                                  np.tile([1., 0., 0., 0., 0.], (len(q), 1)))


def test_unsorted_history_and_archived_prefix():
    a, d, h, loss = _history()
    q = np.array([50, 80]) * DAY_NS
    w = _weights(q, a, d, h, loss)
    ix = np.random.default_rng(11).permutation(len(a))
    np.testing.assert_array_equal(w, _weights(q, a[ix], d[ix], h[ix], loss[ix]))
    keep = a + DAY_NS < q[-1]
    np.testing.assert_array_equal(w, _weights(q, a[keep], d[keep], h[keep], loss[keep]))


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_convex_pool_probability_and_scoring(seed):
    rng = np.random.default_rng(seed)
    l, m = rng.normal(size=(24, 4)), rng.normal(size=(24, 4))
    s = np.exp(rng.normal(size=l.shape))
    l[0, -1], m[0, -1], s[0, -1] = -np.inf, np.nan, -1.
    laws = candidate_laws(l, m, s)
    w = np.tile([.3, .2, .1, .2, .2], (len(l), 1))
    w[0] = [1., 0., 0., 0., 0.]
    out = pool_candidates(laws, w)
    y = rng.normal(size=len(l))
    np.testing.assert_allclose(D._np_softmax(out[0]).sum(1), 1., atol=1e-13)
    expected = sum(w[:, j] * D.gmm_cdf_np(*v, y) for j, v in enumerate(laws))
    np.testing.assert_allclose(D.gmm_cdf_np(*out, y), expected, atol=1e-13)
    for fn in (D.gmm_crps_np, D.gmm_nll_np, D.gmm_brier_up_np):
        val = fn(*out, y)
        assert np.isfinite(val).all()
        np.testing.assert_allclose(val[0], fn(*laws[0], y)[0], atol=1e-12)
    assert score_candidates(laws, y).shape == (len(l), len(ARMS))


@pytest.mark.parametrize("bad", [-1., np.inf, np.nan])
def test_invalid_pool_mass_rejected(bad):
    laws = candidate_laws([[0.]], [[0.]], [[1.]])
    with pytest.raises(ValueError):
        pool_candidates(laws, [[.5, bad, .2, .1, .2]])


def test_invalid_maturity_and_cells_rejected():
    a, d, h, loss = _history()
    with pytest.raises(ValueError):
        _weights([40 * DAY_NS], a, d, h, loss, label=a - 1)
    with pytest.raises(ValueError):
        _weights([40 * DAY_NS], a, d.astype(float), h, loss)
    with pytest.raises(ValueError):
        _weights([40 * DAY_NS], a, d, h, np.full_like(loss, np.nan))


def test_nanosecond_maturity_boundary():
    a, d, h, loss = _history()
    t = 80 * DAY_NS + 1
    label = np.full_like(a, t)
    # At t no label from this history is usable, even at large epoch times.
    w = _weights([t, t + 1], a[:40], d[:40], h[:40], loss[:40], label=label[:40])
    np.testing.assert_array_equal(w[0], [1., 0., 0., 0., 0.])
    assert w[1, 2] > 0.

@pytest.mark.parametrize("seed", [11, 23, 47])
def test_compressed_pool_is_exact(seed):
    from rmf.adaptive_pool import pool_forecast
    rng = np.random.default_rng(seed)
    l = rng.normal(size=(64, 4))
    m = rng.normal(size=l.shape)
    s = np.exp(rng.normal(size=l.shape))
    l[0, -1], m[0, -1], s[0, -1] = -np.inf, np.nan, -1.
    w = rng.dirichlet(np.ones(len(ARMS)), size=len(l)) * .75
    w[:, 0] += .25
    w[0] = [1., 0., 0., 0., 0.]
    full = pool_candidates(candidate_laws(l, m, s), w)
    compact = pool_forecast(l, m, s, w)
    assert full[0].shape[1] == 25 and compact[0].shape[1] == 17
    y = rng.normal(size=len(l))
    for fn in (D.gmm_crps_np, D.gmm_nll_np, D.gmm_brier_up_np, D.gmm_cdf_np):
        np.testing.assert_allclose(fn(*compact, y), fn(*full, y), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(D.gmm_mean_np(*compact), D.gmm_mean_np(*full), atol=1e-12)
    np.testing.assert_allclose(D.gmm_var_np(*compact), D.gmm_var_np(*full), atol=1e-12)
    np.testing.assert_allclose(D.gmm_quantile_np(*compact, [.05, .5, .95]),
                               D.gmm_quantile_np(*full, [.05, .5, .95]), atol=1e-11)

def test_same_timestamp_maturity_is_rejected():
    a,d,h,loss=_history()
    with pytest.raises(ValueError,match="history"):
        _weights([40*DAY_NS],a,d,h,loss,label=a)

def test_compressed_pool_does_not_evaluate_disabled_extreme_transforms():
    # The wide transform overflows; a cold raw-only row must still serve.
    from rmf.adaptive_pool import pool_forecast
    l=np.zeros((2,1));m=np.array([[1.6e308],[0.]])
    s=np.array([[1.6e308],[np.nextafter(0.,1.)]])
    w=np.zeros((2,5));w[:,0]=1.
    out=pool_forecast(l,m,s,w)
    np.testing.assert_array_equal(out[0][:,0],0.)
    np.testing.assert_array_equal(out[1][:,0],m[:,0])
    np.testing.assert_array_equal(out[2][:,0],s[:,0])
    assert (out[0][:,1:]==-np.inf).all()
    w[0,0]=.5;w[0,3]=.5
    with pytest.raises(ValueError):
        pool_forecast(l,m,s,w)
