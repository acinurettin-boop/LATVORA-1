import unittest
import numpy as np
from rmf.dist import gmm_cdf_np, gmm_crps_np, gmm_nll_np
from rmf.reflection_shrinkage import reflect_mixture


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.t = (np.array([[2., -1.], [-2., 3.], [0., -np.inf]]),
                  np.array([[.5, -2.], [1., -3.], [2., 0.]]),
                  np.array([[.3, 1.], [2., .5], [.7, 1.]]))
        self.zeros = np.zeros(3)

    def test_zero_exact(self):
        for a in (0., np.zeros(3)):
            for before, after in zip(self.t, reflect_mixture(*self.t, a)):
                np.testing.assert_array_equal(before, after)

    def test_direction_identity(self):
        p = 1 - gmm_cdf_np(*self.t, self.zeros)
        for a in (.125, .375, .5, np.array([0., .25, .5])):
            q = 1 - gmm_cdf_np(*reflect_mixture(*self.t, a), self.zeros)
            np.testing.assert_allclose(q, (1-2*a)*p+a, rtol=1e-12, atol=1e-12)

    def test_absolute_law(self):
        for a in (.25, .5, np.array([0., .375, .125])):
            u = reflect_mixture(*self.t, a)
            for r in (.1, 1., 3., 10.):
                x = np.full(3, r)
                np.testing.assert_allclose(
                    gmm_cdf_np(*u, x)-gmm_cdf_np(*u, -x),
                    gmm_cdf_np(*self.t, x)-gmm_cdf_np(*self.t, -x),
                    atol=1e-12, rtol=1e-12)

    def test_structural_zero_and_shift(self):
        l, m, s = (x.copy() for x in self.t)
        m[2, 1], s[2, 1] = np.nan, -1.
        a = np.array([0., .375, .5])
        u = reflect_mixture(l, m, s, a)
        v = reflect_mixture(l+1000., m, s, a)
        for score in (gmm_crps_np, gmm_nll_np, gmm_cdf_np):
            y = np.array([-1., .4, 2.])
            result = score(*u, y)
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_allclose(result, score(*v, y), atol=1e-12)

    def test_scalar_and_batched_shapes(self):
        for t, a in ((tuple(x[0] for x in self.t), .25),
                     (tuple(x[None] for x in self.t), np.array([[0., .25, .5]]))):
            u = reflect_mixture(*t, a)
            self.assertEqual(u[0].shape, t[0].shape[:-1] + (4,))

    def test_reject_invalid(self):
        for a in (-.1, .51, np.nan, np.inf, [0., .25]):
            with self.assertRaises(ValueError):
                reflect_mixture(*self.t, a)
        l, m, s = (x.copy() for x in self.t)
        l[0, :] = -np.inf
        with self.assertRaises(ValueError):
            reflect_mixture(l, m, s, .25)
        l, m, s = (x.copy() for x in self.t)
        s[0, 0] = 0.
        with self.assertRaises(ValueError):
            reflect_mixture(l, m, s, .25)
        with self.assertRaises(ValueError):
            reflect_mixture(l[:, :1], m, s, .25)

if __name__ == "__main__":
    unittest.main()