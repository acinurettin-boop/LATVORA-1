"""Section C gaps: raw selection coverage error, HPO retries / top-k registration, adapt router and history floor."""
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import adapt, hpo, trainer
from rmf.config import load_config


def test_raw_coverage_err_is_zero_for_a_calibrated_law_and_large_for_a_narrow_one():
    rng = np.random.default_rng(0)
    n = 20000
    z = rng.normal(size=n)
    rows = {"w": np.ones((n, 1)), "mu": np.zeros((n, 1)), "sigma": np.ones((n, 1)), "z": z}
    assert trainer._raw_coverage_err(rows, (.5, .8, .95)) < .015
    narrow = dict(rows, sigma=np.full((n, 1), .5))
    assert trainer._raw_coverage_err(narrow, (.5, .8, .95)) > .2
    assert trainer._raw_coverage_err(None, (.5,)) is None


def test_hpo_retry_key_and_register_contract(tmp_path):
    cfg = load_config()
    assert cfg["hpo"]["max_resource_retries"] == hpo.OOM_LADDER_STEPS
    assert not any("not provided" in s and "max_resource_retries" in s for s in hpo.NOT_IMPLEMENTED)
    with pytest.raises(hpo.HPOError):
        hpo.top_k_register(tmp_path, tmp_path / "reg", 0)


def test_adapt_router_and_new_stream_history_floor():
    with pytest.raises(adapt.AdaptError, match="kind must be"):
        adapt.adapt(None, {}, "x", device="cpu", what_is_new="n", kind="nope")
    H = 3600 * 10**9
    rec = {"A": SimpleNamespace(asset_class="crypto"), "B": SimpleNamespace(asset_class="equity")}
    prep = SimpleNamespace(
        streams={"A@3600": SimpleNamespace(close_time=np.arange(1, 50) * H),
                 "B@3600": SimpleNamespace(close_time=np.arange(1, 500) * H)},
        meta=SimpleNamespace(as_of=lambda iid, t: rec[iid]))
    assert adapt.short_history_streams(prep, {"asset_class": ["crypto"]}, 200, 1000 * H) == {"A@3600": 49}
    assert adapt.short_history_streams(prep, {"asset_class": ["equity"]}, 200, 1000 * H) == {}
