"""calibration.support_shrink."""
import math

import numpy as np
import pytest

from rmf.calibration import fit_sigma_scale, independent_blocks

DAY = 86_400_000_000_000


def _rows(days=120, assets=8):
    rng = np.random.default_rng(3)
    asof = np.repeat(np.arange(days, dtype=np.int64) * DAY, assets * 2)
    h = np.tile(np.repeat([1, 21], assets), days)
    n = len(asof)
    return (np.ones((n, 1)), np.zeros((n, 1)), np.ones((n, 1)), rng.standard_normal(n) * 1.8,
            np.ones(n, dtype=int), h, asof, asof + (h + 1) * DAY)


def test_off_is_bit_equal_and_on_shrinks_by_independent_blocks():
    w, mu, sig, z, d, h, asof, avail = _rows()
    dh = [(1, 1), (1, 21)]
    raw = fit_sigma_scale(w, mu, sig, z, d, h, dh, asof=asof, label_avail=avail)
    assert fit_sigma_scale(w, mu, sig, z, d, h, dh, asof=asof, label_avail=avail, support_shrink=0.0) == raw
    rec = fit_sigma_scale(w, mu, sig, z, d, h, dh, asof=asof, label_avail=avail, support_shrink=8.0)
    for k, k0 in zip(rec["knots"], raw["knots"]):
        m = h == k["h"]
        b = independent_blocks(asof[m], avail[m])
        assert k["support_blocks"] == b and k["scale_unshrunk"] == k0["scale"]
        assert k["scale"] == pytest.approx(math.exp(math.log(k0["scale"]) * b / (b + 8.0)), rel=1e-12)
        assert 1.0 < k["scale"] < k0["scale"]
    assert rec["knots"][1]["support_weight"] < rec["knots"][0]["support_weight"]     # h=21 rests on fewer outcomes


def test_full_hybrid_profile_scope_is_daily_rel_only():
    from rmf.profiles import FULL_HYBRID_PRESET, preset_overrides
    assert preset_overrides(FULL_HYBRID_PRESET, "REL", 86400.0)["calibration.support_shrink"] == 8.0
    assert preset_overrides(FULL_HYBRID_PRESET, "REL", 86400.0)["net.tailguard"] is True
    for bar in (14400.0, 3600.0, 900.0, 300.0, 60.0):
        assert preset_overrides(FULL_HYBRID_PRESET, "REL", bar)["net.tailguard"] is True, bar
    for bar in (604800.0,):
        assert not preset_overrides(FULL_HYBRID_PRESET, "REL", bar).get("net.tailguard", False), bar
    assert not preset_overrides(FULL_HYBRID_PRESET, "SELF", 86400.0).get("net.tailguard", False)
    # 4h REL carries the shrink
    assert preset_overrides(FULL_HYBRID_PRESET, "REL", 14400.0)["calibration.support_shrink"] == 8.0
    # intraday REL carries it
    for bar in (3600.0, 60.0):
        assert preset_overrides(FULL_HYBRID_PRESET, "REL", bar)["calibration.support_shrink"] == 8.0
    for variant, bar in [("SELF", 86400.0), ("REL", 604800.0), ("SELF", 14400.0), ("SELF", 3600.0), ("SELF", 60.0)]:
        assert "calibration.support_shrink" not in preset_overrides(FULL_HYBRID_PRESET, variant, bar)
