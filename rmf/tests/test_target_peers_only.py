"""Original LATVORA XS REL: exclude context-only, non-tradable streams from peers."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from conftest import small_overrides
from rmf import config as C
from rmf.sampler import DataConfig, build_batch, data_config_dict, xs_rows
from rmf.xs import xs_reference
from test_xs_stats import FEATURE_ON, _world, assert_bits, item_at, sid


def _cfg(*extra):
    return C.load_config(
        overrides=small_overrides(net="defaults") + FEATURE_ON +
        ["net.family=D", "net.head_shape=pooled", "net.loc_mode=structured",
         "net.head_scale=unit", "net.drift_mode=zero",
         "net.rel=xs", "data.xs_stats=true", "net.rel_min_peers=1"] +
        list(extra)
    )


def test_default_hash_and_artifact_compatibility():
    default = _cfg()
    assert default["data"]["xs_target_peers_only"] is False
    previous = copy.deepcopy(default)
    del previous["data"]["xs_target_peers_only"]
    assert C.config_hash(previous) == C.config_hash(default)
    d0 = DataConfig.from_config(default)
    assert "xs_target_peers_only" not in data_config_dict(d0)
    assert DataConfig(**data_config_dict(d0)) == d0
    changed = _cfg("data.xs_target_peers_only=true",
                   'data.xs_peer_universe=["N0@86400.0","N1@86400.0"]')
    assert C.config_hash(changed) != C.config_hash(default)
    d1 = DataConfig.from_config(changed)
    assert d1.xs_target_peers_only
    assert DataConfig(**data_config_dict(d1)) == d1


def test_target_only_vs_context_universe():
    world = _world()
    panel = copy.copy(world.panel)
    # N2 and other full-market symbols are context, but no longer admissible
    # price peers for N0/N1.
    panel.target_streams = [sid("N0"), sid("N1")]
    items = [item_at(world, "N0", 12), item_at(world, "N1", 12)]
    full = DataConfig.from_config(_cfg())
    only = DataConfig.from_config(_cfg("data.xs_target_peers_only=true",
                   'data.xs_peer_universe=["N0@86400.0","N1@86400.0"]'))
    old_stat, old_n, _ = xs_rows(world.prepared, panel, full, items)
    new_stat, new_n, _ = xs_rows(world.prepared, panel, only, items)
    assert np.all(new_n == 1)
    assert np.all(old_n > new_n)
    ref = xs_reference(
        world.prepared, items, context_sids=panel.target_streams,
        stats=only.xs_stat_names, rel_min_peers=1)
    assert_bits((new_stat, new_n), ref)


def test_batch_and_augment_filter_same_universe():
    world = _world()
    panel = copy.copy(world.panel)
    panel.target_streams = [sid("N0"), sid("N1")]
    items = [item_at(world, "N0", 12), item_at(world, "N1", 12)]
    dcfg = DataConfig.from_config(_cfg("data.xs_target_peers_only=true",
                   'data.xs_peer_universe=["N0@86400.0","N1@86400.0"]'))
    kwargs = dict(exit_before_ns=None, with_labels=False)
    batch = build_batch(world.prepared, items, panel,
                        np.array([0], np.int64), np.array([1], np.int64), dcfg, **kwargs)
    assert batch["xs_n"].tolist() == [1, 1]
    augment = build_batch(
        world.prepared, items, panel,
        np.array([0], np.int64), np.array([1], np.int64),
        dcfg, rng=np.random.default_rng(11), augment=True, **kwargs)
    assert (augment["xs_n"] <= 1).all()
    assert (augment["xs_n"] >= 0).all()
    # The augmentation mask over all contexts is projected, not redrawn.
    second = build_batch(
        world.prepared, items, panel,
        np.array([0], np.int64), np.array([1], np.int64),
        dcfg, rng=np.random.default_rng(11), augment=True, **kwargs)
    assert_bits((augment["xs_n"], augment["xs_stat"]),
                (second["xs_n"], second["xs_stat"]))


def test_flag_rejects_inconsistent_configuration():
    with pytest.raises(C.ConfigError):
        C.load_config(overrides=["data.xs_target_peers_only=true"])
    d0 = DataConfig.from_config(_cfg())
    with pytest.raises(ValueError):
        dataclasses.replace(d0, xs_target_peers_only=1)


def test_frozen_peer_set_is_invariant_to_api_target_subset():
    """An API request for ENS01 alone must not erase ENS02..ENS10 peers."""
    world = _world()
    train_panel = copy.copy(world.panel)
    train_panel.target_streams = [sid("N0"), sid("N1")]
    inference_panel = copy.copy(train_panel)
    inference_panel.target_streams = [sid("N0")]
    inference_panel.context_streams = [sid("N0")]  # API subset must not redefine the stored peer set
    cfg = DataConfig.from_config(
        _cfg("data.xs_target_peers_only=true",
             'data.xs_peer_universe=["N0@86400.0","N1@86400.0"]'))
    item = [item_at(world, "N0", 12)]
    kw = dict(exit_before_ns=None, with_labels=False)
    train = build_batch(world.prepared, item, train_panel,
                        np.array([0]), np.array([1]), cfg, **kw)
    single = build_batch(world.prepared, item, inference_panel,
                         np.array([0]), np.array([1]), cfg, **kw)
    assert train["xs_n"].tolist() == [1]
    assert_bits((train["xs_n"], train["xs_stat"]),
                (single["xs_n"], single["xs_stat"]))
