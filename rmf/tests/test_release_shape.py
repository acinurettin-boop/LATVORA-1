"""The release-shape fixture helper (``tests/release_shape.py``) is the network of the release profiles: for every
variant and every release bar size the structural keys equal ``rmf.profiles.release_profile`` (the profile's own value of
``net.context_pool`` for SELF is ``state``, which a ``mode=self`` network never reads: the helper leaves it at the
default), and the override form loads through the schema."""
from __future__ import annotations

import pytest

import release_shape as RS
from rmf import profiles as P
from rmf.config import load_config


@pytest.mark.parametrize("variant", RS.VARIANTS)
@pytest.mark.parametrize("bar_seconds", P.RELEASE_BARS)
def test_the_fixture_shape_is_the_release_profile(variant, bar_seconds):
    prof = P.release_profile(variant, bar_seconds)
    for k, v in RS.net_section(variant).items():
        assert prof[f"net.{k}"] == v, (variant, bar_seconds, k)
    for k, v in RS.data_section(variant).items():
        assert prof[f"data.{k}"] == v, (variant, bar_seconds, k)
    for k, v in RS.feature_section(variant).items():
        assert prof[f"feature.{k}"] == v, (variant, bar_seconds, k)
    if variant == "self":
        assert "context_pool" not in RS.net_section("self") and prof["net.mode"] == "self"


def test_the_overrides_load_and_name_the_same_values():
    for variant in RS.VARIANTS:
        cfg = load_config(overrides=["label.span_slack_seconds=0"] + RS.overrides(variant))
        for k, v in RS.net_section(variant).items():
            assert cfg["net"][k] == v, (variant, k)
        assert cfg["data"]["xs_stats"] is (variant == "rel")
    assert RS.net_section("relational") == RS.net_section("rel") == RS.net_kwargs("rel")
    with pytest.raises(ValueError):
        RS.net_section("pooled")
