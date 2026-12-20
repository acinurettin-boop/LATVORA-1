import copy

import numpy as np
import pytest
from scipy import special

from rmf import calibration as C
from rmf import trainer
from rmf.config import load_defaults
from rmf.profiles import FULL_HYBRID_PRESET, preset_overrides


def test_native_fit_uses_mature_blocks_and_preserves_sign_and_short_horizons():
    # Four assets observe the same days. A late target is purged at the right edge.
    pairs = [(0, 1), (0, 5), (0, 21), (1, 21)]
    start = np.repeat(np.arange(101), 4*len(pairs))
    d, h = np.tile(np.repeat(pairs, 4, axis=0), (101, 1)).T
    exit_at = start+d+h
    n = len(start)
    rng = np.random.default_rng(23)
    rows = dict(w=np.tile([.7, .3], (n, 1)), mu=np.tile([-.25, .7], (n, 1)),
                sigma=np.tile([.8, 1.2], (n, 1)), z=rng.normal(size=n), d=d, h=h, asof=start, label_avail=exit_at)
    cc = load_defaults()["calibration"].copy()
    cc.update(method=C.CONFORMAL, conformal_base="sigma_scale", fit_rows="dense", support_shrink=8.,
              conformal_min_rows=200, group_by="none", sparse_interval_horizons=[21])
    def fit(conf):
        return trainer._fit_one_calibration(C.CONFORMAL, conf, rows, pairs, C.EqualEvalWeights(),
                                            [0, 113], "test")
    with pytest.raises(C.CalibrationError, match="labels must be available"):
        fit(cc)
    rows = {key:value[exit_at<113] for key,value in rows.items()}
    control = fit(dict(cc, sparse_interval_horizons=[]))
    candidate = fit(cc)
    restored = copy.deepcopy(candidate)
    terms = restored["conformal"].pop("sparse_interval_scales")
    assert restored == control
    assert [(v["d"], v["h"]) for v in terms] == [(0, 21), (1, 21)]
    for knot in terms:
        mask = (d==knot["d"]) & (h==21) & (exit_at<113)
        blocks = C.independent_blocks(start[mask], exit_at[mask])
        assert knot["blocks"] == blocks
        assert knot["factor"] == pytest.approx(special.stdtrit(blocks+8,.9)/special.ndtri(.9))

    # The base may interpolate. The new support estimate only applies to its measured cell.
    req = {"weights":rows["w"][:6], "loc":rows["mu"][:6], "scale":rows["sigma"][:6],
           "d":np.array([0,0,0,1,0,9]), "h":np.array([1,5,21,21,20,21])}
    before = C.apply_calibration(req,C.CONFORMAL,control)
    after = C.apply_calibration(req,C.CONFORMAL,candidate)
    a = np.array([1.,1.,terms[0]["factor"],terms[1]["factor"],1.,1.])
    np.testing.assert_array_equal(after.loc[a==1.],before.loc[a==1.])
    np.testing.assert_array_equal(after.scale[a==1.],before.scale[a==1.])
    # New records ("center": "mean") widen about the mixture mean: E[r] is kept and the centred law is dilated by a.
    assert all(t["center"] == "mean" for t in terms)
    m0 = before.mean().reshape(-1)
    np.testing.assert_allclose(after.mean().reshape(-1), m0, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(after.scale, before.scale*a[:, None], rtol=1e-15)
    y = np.linspace(-1.5,1.5,len(a))
    np.testing.assert_allclose(after.nll(m0+a*y), before.nll(m0+y)+np.log(a), rtol=1e-12, atol=1e-12)
    # An earlier record without "center" dilates the whole law, loc included, exactly as before.
    legacy = copy.deepcopy(candidate)
    for t in legacy["conformal"]["sparse_interval_scales"]:
        t.pop("center")
    old = C.apply_calibration(req,C.CONFORMAL,legacy)
    np.testing.assert_allclose(old.nll(a*y), before.nll(y)+np.log(a), rtol=2e-14)
    np.testing.assert_allclose(old.prob_above(0.), before.prob_above(0.), atol=2e-15, rtol=0.)
    np.testing.assert_allclose(old.quantile(.9), before.quantile(.9)*a[:, None], atol=2e-14)
    np.testing.assert_allclose(old.crps(a*y), before.crps(y)*a, atol=2e-14)


def test_supported_maps_other_fallbacks_and_absent_scale_estimates_are_unchanged():
    base = {"fit":{"support_shrink":8.}, "knots":[{"d":0, "h":21, "support_blocks":3}]}
    def records(fallback,accepted=False):
        return {"knots":[{"d":0, "h":21, "accepted":accepted, "fallback":fallback}]}
    assert not C.sparse_interval_scales(records(None,True),base,[21])
    assert not C.sparse_interval_scales(records("check_slice_no_gain"),base,[21])
    assert not C.sparse_interval_scales(records("too_few_rows"),{"knots":[]},[21])
    assert not C.sparse_interval_scales(records("too_few_rows"),base,[])
    base["knots"][0]["fallback"] = "forward_gate_no_gain"
    assert not C.sparse_interval_scales(records("too_few_rows"),base,[21])


def test_sparse_interval_default_is_specific_to_daily_full_hybrid_rel():
    for seconds in (60.,300.,900.,3600.,86400.):
        for variant in ("SELF","REL"):
            got = preset_overrides(FULL_HYBRID_PRESET,variant,seconds)
            expected = [21] if variant=="REL" and seconds==86400. else []
            assert got.get("calibration.sparse_interval_horizons",[]) == expected
    assert "sparse_interval_horizons" not in trainer.artifact_calibration_config({"sparse_interval_horizons":[]})
