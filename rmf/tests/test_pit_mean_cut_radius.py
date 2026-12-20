"""Mean bounds use the actually computed cut within the checked root interval."""
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import pytest

from rmf import _mapped_moments as M
from rmf.calibration import CalibratedMixture


CASES = json.loads((Path(__file__).parent / "fixtures/pit_mean_cut_radius.json").read_text())['cases']


def _law(case, exponent=0):
    return CalibratedMixture(case['weights'], np.ldexp(case['loc'], exponent),
                             np.ldexp(case['scale'], exponent), case['recal_u'], case['recal_g'])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"s{c['seed']}-r{c['row']}")
def test_previously_refused_real_mean_and_variance_match_independent_oracle(case):
    mean, variance = M.moment_arrays((_law(case)._moment_member(),), ('log_mean', 'log_variance'))
    assert mean[0] == pytest.approx(float(case['mean_oracle']), rel=1e-8, abs=0.)
    assert variance[0] == pytest.approx(float(case['variance_oracle']), rel=1e-8, abs=0.)


@pytest.mark.parametrize("exponent", [-500, -200, -50, 50, 200, 500])
def test_cut_radius_mean_retains_relative_units(exponent):
    case = CASES[0]
    actual, = M.moment_arrays((_law(case, exponent)._moment_member(),), ('log_mean',))
    assert actual[0] == pytest.approx(math.ldexp(float(case['mean_oracle']), exponent), rel=1e-8, abs=0.)


def test_cut_radius_is_an_outward_bound_even_for_asymmetric_and_subnormal_cuts():
    tiny = math.ulp(0.)
    cases = [(0., -tiny, tiny), (tiny, 0., tiny), (0., 0., 0.),
             (0., -1e308, 1e308), (.125, -2., .25), (1e308, -1e308, 1e308)]
    rng = np.random.default_rng(23)
    for exponent in (-1000, -500, -10, 0, 10, 500, 1000):
        for _ in range(25):
            values = np.ldexp(np.sort(rng.uniform(-1., 1., 3)), exponent)
            cases.append((float(values[1]), float(values[0]), float(values[2])))
    for used, lower, upper in cases:
        got = M._cut_error_radius(used, lower, upper)
        exact = max(Fraction(used) - Fraction(lower), Fraction(upper) - Fraction(used))
        assert math.isinf(got) or Fraction(got) >= exact
        if lower == upper:
            assert got == 0.
    # Dividing width by two is unsafe when the actually used cut is off-center.
    assert M._cut_error_radius(.125, -2., .25) >= 2.125


@pytest.mark.parametrize("cut,lo,hi", [(-2., -1., 1.), (2., -1., 1.), (0., 1., -1.),
    (math.nan, -1., 1.), (0., -math.inf, 1.), (0., -1., math.inf), (math.inf, math.inf, math.inf)])
def test_invalid_cut_enclosure_cannot_produce_a_finite_bound(cut, lo, hi):
    assert M._cut_error_radius(cut, lo, hi) == math.inf


def test_invalid_traced_cut_keeps_the_moment_bound_unresolved():
    law = _law(CASES[0]);member = law._moment_member()
    origin = float(law.loc[0, np.argmax(law.weights[0])])
    cuts = M._knot_enclosures((member,), (np.array([origin]),), 0)[0][0]
    used, lo, hi = (x.copy() for x in cuts)
    used[0] = math.nextafter(float(hi[0]), math.inf)
    assert M._refined_knot_bound(member, 0, origin, 0., (used, lo, hi)) == math.inf
