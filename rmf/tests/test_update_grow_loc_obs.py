"""``update.grow`` adopts ``net.loc_own_obs`` (the zero-initialised ``loc_own.miss_weight`` of the L25
own-return shift; ``rmf/update.py`` ``GROW_NET_KEYS``): a parent trained with ``net.loc_own=true`` grows the term, the grown
network starts bit-equal to the parent, and the update runs.  CPU; the level-shift panel of ``test_update_gate``."""
from __future__ import annotations

import pytest
import torch

from rmf import artifact as art
from rmf import update
from test_update_gate import _parent, _update, panel_store
from test_update_grow import OUT, _bits, _grown_and_parent


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("grow_loc_obs")
    store = panel_store(3, phi_after=0.8)
    return {"root": root, "store": store, "p1": _parent(root, store, name="p", net__loc_own=True)}


def test_loc_own_obs_is_a_growth_key():
    assert "loc_own_obs" in update.GROW_NET_KEYS


def test_growing_the_observability_term_starts_bit_equal_and_updates(world, tmp_path):
    extra = dict(net__loc_own=True, net__loc_own_obs=True)
    p_net, c_net, info, batch, parent = _grown_and_parent(world, extra)
    assert info["new_tensors"] == ["loc_own.miss_weight"] and info["padded_rows"] == {}
    assert not c_net.state_dict()["loc_own.miss_weight"].any()
    with torch.no_grad():
        a, b = p_net(batch), c_net(batch)
    for k in OUT:
        assert _bits(a[k].numpy(), b[k].numpy()), k
    rep = _update(world["p1"], tmp_path / "u", world["store"], update__grow=True, update__replay_fraction=0.0, **extra)
    assert rep.growth["net_keys"] == ["loc_own_obs"] and rep.growth["new_tensors"] == ["loc_own.miss_weight"]
    assert all(rep.growth["epoch0_equals_parent"][k]["equal"] for k in ("new", "old"))
    if rep.outcome == "updated":
        assert art.load_artifact(tmp_path / "u" / "model.rmf").configs["net"]["loc_own_obs"] is True
