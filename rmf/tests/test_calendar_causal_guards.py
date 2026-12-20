"""Time and probability grid regressions for the optional calibration paths."""
import numpy as np
import pandas as pd
import pytest

from rmf import calibration as C
from rmf.external_signals import derive


def test_later_observations_cannot_reclassify_earlier_open_interest():
    frame = pd.DataFrame({"available_ts": np.array([0, 10, 11, 12, 12, 13, 90, 91]) * 3600 * 10**9,
                          "open_interest": np.arange(10., 18.)})
    all_rows = derive(frame, "perp")
    for n in range(2, len(frame)):
        pd.testing.assert_frame_equal(derive(frame.iloc[:n], "perp"), all_rows.iloc[:n])
    assert all_rows.oi_dlog.iloc[1] == pytest.approx(np.log(1.1))
    assert np.isnan(all_rows.oi_dlog.iloc[6])


@pytest.mark.parametrize("n", [99, 197, 207, 215])
def test_odd_zero_anchored_grid_always_has_a_centre(n):
    x = np.linspace(.01, .99, 240)
    u, g = C.pit_ecdf_map_zero_anchored(x, n, 10.)
    assert u[n//2] == g[n//2] == .5
    assert np.all(np.diff(g) > 0)
    y = np.ones((len(x), 1))
    t = np.arange(len(x))
    fit = C.fit_conformal_quantile(y, y*0, y, x, t*0, t*0+1, t, [(0, 1), (0, 5)],
                                    base="raw", n_blocks=2, n_knots=n, min_rows=100,
                                    fit_fraction=.5, preserve_zero_prob=True)
    for knot in fit["knots"]:
        assert knot["pit_u"][n//2] == knot["pit_g"][n//2] == .5
    with pytest.raises(C.CalibrationError, match="odd"):
        C.pit_ecdf_map_zero_anchored(x, n+1, 10.)


def test_interpolated_symmetric_maps_remain_symmetric_and_between_parents():
    rng = np.random.default_rng(47)
    u = C._sterbenz_unit_knots(41)
    for _ in range(50):
        parents = []
        for j in range(2):
            right = np.sort(rng.uniform(.51, .99, size=19))
            parents.append(np.r_[0., 1.-right[::-1], .5, right, 1.])
        cal = {"knots": [dict(d=0, h=h, pit_u=u, pit_g=g) for h, g in zip((1, 5), parents)]}
        for h in (2, 3, 4):
            _, mixed = C.conformal_map(cal, 0, h)
            assert (np.diff(mixed) > 0).all() and mixed[20] == .5
            assert (mixed >= np.minimum(*parents)).all() and (mixed <= np.maximum(*parents)).all()
            np.testing.assert_array_equal(mixed[:20], 1.-mixed[-20:][::-1])
