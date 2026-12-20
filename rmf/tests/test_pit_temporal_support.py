import numpy as np
import pytest
from scipy.special import ndtri
from rmf import calibration as C


def _fit(shape="ecdf", prior=None, *, late=1.8, limit=0.):
    # Repeating each issue time across targets does not add time support.
    n = 240
    q = ndtri((np.arange(n) + .5) / n)
    z = np.r_[q * 1.8 + .2, q * late + .2]
    if shape != "ecdf":
        z = np.r_[q * 1.8, q * late]
    t = np.repeat([0, 100], n)
    w = np.ones((len(t),1))
    return C.fit_conformal_quantile(w, w*0, w, z, t*0, t*0+21, t, [(0,21)], base="raw", n_blocks=2,
                                     n_knots=41, min_rows=100, fit_fraction=.5, conformal_shape=shape,
                                     label_avail=t+21, pit_support=prior, pit_center_limit=limit)["knots"][0]


def test_selected_horizons_need_positive_prior_and_unique_entries():
    from rmf.config import ConfigError, validate_config, load_defaults
    cfg = load_defaults()
    cfg["calibration"].update(pit_support_horizons=[21], support_shrink=0.)
    with pytest.raises(ConfigError, match="support_shrink"):
        validate_config(cfg)
    cfg["calibration"].update(support_shrink=8., pit_support_horizons=[21, 21])
    with pytest.raises(ConfigError, match="distinct"):
        validate_config(cfg)
    cfg["calibration"]["pit_support_horizons"] = [21]
    validate_config(cfg)


def test_overlap_weight_is_fixed_on_purged_training_slice():
    original = _fit()
    adjusted = _fit(prior={21:8.})
    assert original["accepted"] and adjusted["accepted"]
    assert adjusted["pit_support"] == {"blocks":1,"prior":8.,"weight":1/9}
    u = np.asarray(original["pit_u"])
    np.testing.assert_allclose(adjusted["pit_g"], u + (original["pit_g"]-u)/9, atol=2e-16, rtol=0)
    assert _fit(prior={5:8.}) == original
    assert _fit(prior={21:8.},late=.5) == _fit(late=.5)
    assert not _fit(late=.5)["accepted"]
    with pytest.raises(C.CalibrationError):
        _fit(prior={21:float("inf")})


def test_intermediate_map_remains_strict_for_adjacent_floats():
    u = [0., .25, .75, 1.]
    g = [0., .09, np.nextafter(.09, 1.), 1.]
    cal = {"knots":[dict(d=0,h=h,pit_u=u,pit_g=g) for h in (1,5)]}
    left, mixed = C.conformal_map(cal,0,2)
    np.testing.assert_array_equal(mixed,g)
    assert np.all(np.diff(mixed)>0)
    cal["knots"][1]["pit_g"] = [0., np.nextafter(.09,0.), .09, 1.]
    assert np.all(np.diff(C.conformal_map(cal,0,2)[1])>0)


def test_shrinking_a_symmetric_map_preserves_exact_complements():
    k = _fit("smooth_probit",{21:8.})
    assert k["accepted"] and k["pit_shape"]=="smooth_probit_sym"
    g = np.asarray(k["pit_g"])
    np.testing.assert_array_equal(g[:20],1.-g[-20:][::-1])


@pytest.mark.parametrize("n", [40, 41])
def test_limit_pit_center_preserves_spread_and_endpoints(n):
    u = np.linspace(0., 1., n)
    g = u**2
    b = C._limit_pit_center(u, g, .04)
    assert np.interp(.5, u, b) == pytest.approx(.46)
    assert b[0] == 0 and b[-1] == 1 and np.all(np.diff(b) > 0)
    if n % 2:
        tails = [.025, .1, .9, .975]
        np.testing.assert_array_equal(np.interp(tails, b, u), np.interp(tails, g, u))
    else:
        np.testing.assert_allclose(b - b[::-1], g - g[::-1], atol=2e-16)
    np.testing.assert_allclose(C._limit_pit_center(u, 1.-g[::-1], .04), 1.-b[::-1], atol=2e-16)
    assert C._limit_pit_center(u, g, 0.) is g


def test_bounded_pit_rechecks_and_caps_the_refit():
    raw = _fit()
    limited = _fit(limit=.02)
    assert limited["accepted"] and raw["accepted"]
    assert abs(limited["pit_g"][20] - .5) == pytest.approx(.02)
    assert limited["holdout_nll_after"] != raw["holdout_nll_after"]
    assert _fit(limit=1.) == raw
    assert _fit("smooth_probit", limit=.02) == _fit("smooth_probit")
    assert _fit(late=.5, limit=.02) == _fit(late=.5)


@pytest.mark.parametrize("limit", [-.01, 1.01, np.inf, np.nan])
def test_invalid_pit_limits_fail_closed(limit):
    with pytest.raises(C.CalibrationError, match="pit_center_limit"):
        _fit(limit=limit)


def test_pit_limit_neutral_unless_enabled():
    from rmf.config import config_hash, load_defaults, validate_config
    from rmf.trainer import artifact_calibration_config
    cfg = load_defaults()
    base = config_hash(cfg)
    cfg["calibration"]["pit_center_limit"] = 0.
    validate_config(cfg)
    assert config_hash(cfg) == base
    assert "pit_center_limit" not in artifact_calibration_config(cfg["calibration"])
    cfg["calibration"]["pit_center_limit"] = .04
    validate_config(cfg)
    assert config_hash(cfg) != base
    assert artifact_calibration_config(cfg["calibration"])["pit_center_limit"] == .04


def test_pit_limit_scoped_to_daily_self():
    from rmf.profiles import HYBRID_PRESETS, preset_overrides
    for name in HYBRID_PRESETS:
        if name != "full-hybrid":
            assert "calibration.pit_center_limit" not in preset_overrides(name, "SELF", 86400)
    for variant in ("SELF", "REL"):
        for bar in (60, 300, 900, 3600, 14400, 86400, 172800):
            cfg = preset_overrides("full-hybrid", variant, bar)
            enabled = variant == "SELF" and bar == 86400
            assert cfg.get("calibration.pit_center_limit", 0.) == (.04 if enabled else 0.)
