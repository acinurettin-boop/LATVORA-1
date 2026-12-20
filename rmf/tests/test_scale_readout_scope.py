"""``train.scale_readout_scope``: which scale encoders' read-outs ``train.scale_readout_lr_mult`` (and
``train.decay_encoder_readout``) reach.

The daily REL preset has two scale encoders (``scale_encoder`` and the four-bar ``patch_scale_encoder``); both scale
terms add into one log-scale.  The default ``"scale_encoder"`` keeps the earlier name list exactly (the optimizer
groups, hashes and artifacts of existing configs); ``"all"`` gives every encoder's read-out the read-out rate.
Network construction only, nothing is trained.
"""
from __future__ import annotations

import pytest

from rmf import config as C
from rmf import latvora
from rmf import profiles as P
from rmf import sizing as Z
from rmf import trainer as T
from rmf.ids import CATEGORY_FIELDS
from rmf.models.net import Net, NetConfig
from rmf.xs import group_field


def _preset(variant: str, bar: float):
    prof = latvora.profile(variant, bar)["overrides"]
    cfg = C.merge(C.load_defaults(), prof)
    _, feat = P._sections(prof)
    d = Z.make_dims(feat)
    sizes = [2] * len(CATEGORY_FIELDS)
    sizes[0] = int(d["n_classes"])
    sizes[CATEGORY_FIELDS.index(group_field(str(cfg["net"].get("rel_group", "calendar"))))] = int(d["n_groups"])
    ncfg = NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": sizes, "n_features": int(d["n_features"]),
                                "n_q": int(d["n_q"]), **({"slot_season": True} if d.get("slot_season") else {})})
    return Net(ncfg, seed=0), cfg["train"]


def _groups(net, t, scope):
    lr = float(t["lr"])
    g = T.optimizer_param_groups(net, t["param_groups"], float(t["weight_decay"]), lr=lr,
                                 loc_lr_mult=float(t["loc_lr_mult"]), decay_loc=bool(t["decay_loc"]),
                                 decay_encoder_readout=bool(t["decay_encoder_readout"]),
                                 cross_loc_lr=bool(t["cross_loc_lr_mult"]), readout_scope=scope)
    g = T.split_lr_group(g, net, T.readout_names(net, T.SCALE_READOUTS, scope), float(t["scale_readout_lr_mult"]), lr)
    names = {id(p): n for n, p in net.named_parameters()}
    return {names[id(p)]: (grp["lr"] / lr, grp["weight_decay"]) for grp in g for p in grp["params"]}


def test_the_default_scope_is_the_earlier_name_list_and_neutral():
    assert C.load_defaults()["train"]["scale_readout_scope"] == "scale_encoder"
    assert C.HASH_NEUTRAL_DEFAULTS["train.scale_readout_scope"] == "scale_encoder"
    assert T.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["scale_readout_scope"] == "scale_encoder"
    net, _ = _preset("REL", 86400.0)
    assert T.readout_names(net, T.SCALE_READOUTS) == T.SCALE_READOUTS
    assert T.readout_names(net, T.ENCODER_READOUTS) == T.ENCODER_READOUTS
    assert "scale_readout_scope" not in T.artifact_train_section({"scale_readout_scope": "scale_encoder"})
    assert T.artifact_train_section({"scale_readout_scope": "all"}) == {"scale_readout_scope": "all"}


def test_all_scales_every_encoder_readout_and_nothing_else():
    net, t = _preset("REL", 86400.0)
    assert net.patch_scale_encoder is not None and float(t["scale_readout_lr_mult"]) == 0.25
    old, new = _groups(net, t, "scale_encoder"), _groups(net, t, "all")
    assert old["scale_encoder.scale_w"] == new["scale_encoder.scale_w"] == (0.25, 0.0)
    assert old["patch_scale_encoder.scale_w"] == (1.0, 0.0)            # the gap the scope closes
    assert new["patch_scale_encoder.scale_w"] == (0.25, 0.0)
    assert {n for n in old if old[n] != new[n]} == {"patch_scale_encoder.scale_w"}
    assert T.readout_names(net, T.ENCODER_READOUTS, "all") == (
        "scale_encoder.scale_w", "scale_encoder.shape_w", "patch_scale_encoder.scale_w")


def test_one_encoder_networks_are_unchanged_by_the_scope():
    net, t = _preset("SELF", 86400.0)
    assert net.patch_scale_encoder is None
    assert T.readout_names(net, T.SCALE_READOUTS, "all") == ("scale_encoder.scale_w",)
    t = dict(t, scale_readout_lr_mult=0.25)
    assert _groups(net, t, "scale_encoder") == _groups(net, t, "all")


def test_decay_encoder_readout_follows_the_scope():
    net, _ = _preset("REL", 86400.0)
    old = set(T.no_decay_param_names(net, decay_encoder_readout=True))
    new = set(T.no_decay_param_names(net, decay_encoder_readout=True, readout_scope="all"))
    assert "patch_scale_encoder.scale_w" in old and old - new == {"patch_scale_encoder.scale_w"}


def test_an_unknown_scope_is_refused():
    net, _ = _preset("SELF", 86400.0)
    with pytest.raises(T.TrainingError, match="scale_readout_scope"):
        T.readout_names(net, T.SCALE_READOUTS, "patch")
    with pytest.raises(C.ConfigError, match="scale_readout_scope='patch'"):
        C.load_config(C.merge(C.load_defaults(), {"train.scale_readout_scope": "patch"}), command="train")
