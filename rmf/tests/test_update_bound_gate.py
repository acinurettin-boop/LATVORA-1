"""the one-sided forgetting bound of ``update.gate="se_bound"`` and the acceptance block of
``update.accept_fraction`` (``rmf/update.py``).  Synthetic panels of ``test_update_gate`` only; CPU; tiny networks.

* ``se``'s old-block rule ``delta_old <= +k SE_old`` admits a LARGER mean degradation the more uncertain the old block is;
  ``se_bound`` promotes only when the upper one-sided bound ``delta_old + k SE_old`` lies within the pre-declared
  ``update.forget_max``, and answers ``"inconclusive"`` (parent kept, no exception) when a block has fewer than
  ``update.gate_min_blocks`` time blocks;
* ``update.accept_fraction``: the trainer selects the epoch on the first part of the validation block (its selection rows
  end before the acceptance block, labels purged there) and the gate's new-side statistic is taken on the acceptance block;
* the keys are hash-neutral at their defaults and the default update is unchanged (``test_update_gate`` pins it).
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from rmf import artifact as art
from rmf import update
from rmf.adapt import AdaptError, fine_tune
from rmf.config import ConfigError, HASH_NEUTRAL_DEFAULTS, config_hash, iso_to_ns, load_config
from rmf.update import UpdateError, bound_gate, se_gate
from test_update_gate import OLD_REGIME, SPANS, WEIGHTS, _parent, _update, gate_cfg, panel_store

NEW_KEYS = {"forget_max": 0.0, "gate_min_blocks": 2, "accept_fraction": 0.0}


def _stat(mean, se, clusters=40, rows=400):
    return {"mean_delta": mean, "se": se, "clusters": clusters, "rows": rows}


# ================================================================================================ keys
def test_keys_default_and_hash_neutral():
    cfg = load_config()
    for k, v in NEW_KEYS.items():
        assert cfg["update"][k] == v == HASH_NEUTRAL_DEFAULTS[f"update.{k}"] == update.UPDATE_DEFAULTS[k]
        assert type(cfg["update"][k]) is type(v)
    old = copy.deepcopy(cfg)
    for k in NEW_KEYS:
        del old["update"][k]
    assert config_hash(cfg) == config_hash(old)
    assert update.update_options(old["update"]) == update.update_options(cfg["update"])
    assert config_hash(load_config(overrides=["update.gate=se_bound"])) != config_hash(cfg)
    for bad in ("update.gate_min_blocks=1", "update.forget_max=-0.1", "update.accept_fraction=1.0", "update.gate=bound"):
        with pytest.raises(ConfigError):
            load_config(overrides=[bad])
    with pytest.raises(UpdateError, match="accept_fraction"):
        update.update_options({**cfg["update"], "accept_fraction": 0.3})          # the strict gate has no paired statistic


# ================================================================================================ the decision rule
def test_bound_gate_decision_rule():
    kw = dict(se_mult=2.0, forget_tol_se=2.0, forget_max=0.01, min_blocks=5)
    better = _stat(-0.05, 0.01)
    ok = bound_gate(better, _stat(0.001, 0.002), **kw)                  # bound 0.005 <= 0.01
    assert ok["decision"] == "promoted" and ok["promoted"] and ok["old"]["upper_bound"] == pytest.approx(0.005)
    far = bound_gate(better, _stat(0.008, 0.002), **kw)                 # bound 0.012 > 0.01
    assert far["decision"] == "rejected" and not far["promoted"] and far["new"]["pass"] and not far["old"]["pass"]
    worse = bound_gate(_stat(-0.001, 0.01), _stat(0.0, 0.001), **kw)    # not better by 2 SE
    assert worse["decision"] == "rejected" and not worse["new"]["pass"] and worse["old"]["pass"]
    # the old rule admits more mean damage as the old block grows uncertain; the bound does the opposite
    noisy_old = _stat(0.05, 0.1)
    assert se_gate(better, noisy_old, se_mult=2.0, forget_tol_se=2.0)["promoted"] is True
    assert bound_gate(better, noisy_old, **kw)["decision"] == "rejected"
    # too few time blocks, or no finite SE, on either side: inconclusive (never promoted, never an exception)
    for new, old in ((better, _stat(0.0, 0.001, clusters=4)), (_stat(-0.05, 0.01, clusters=3), _stat(0.0, 0.001)),
                     (better, _stat(0.0, float("nan"), clusters=1)), (_stat(-0.05, None, clusters=0), _stat(0.0, 0.001))):
        res = bound_gate(new, old, **kw)
        assert res["decision"] == "inconclusive" and res["promoted"] is False
    assert math.isnan(bound_gate(better, _stat(0.0, float("nan"), clusters=1), **kw)["old"]["upper_bound"])


# ================================================================================================ on a panel
@pytest.fixture(scope="module")
def shifted(tmp_path_factory):
    """``test_update_gate``'s level-shift panel and its parent (trained before the shift)."""
    root = tmp_path_factory.mktemp("bound_gate")
    store = panel_store(3, phi_after=0.8)
    parent = _parent(root, store)
    return {"root": root, "store": store, "parent": parent, "sha": art.file_sha256(parent)}


def test_se_bound_promotes_rejects_and_is_inconclusive(shifted, tmp_path):
    kw = dict(update__gate="se_bound", update__replay_fraction=0.0)
    # the selection-span old block: the child does not damage it beyond a loose tolerance -> promoted
    rep = _update(shifted["parent"], tmp_path / "ok", shifted["store"], update__forget_max=1.0, **kw)
    g = rep.gate
    assert rep.outcome == "updated" and g["decision"] == "promoted" and g["promoted"] is True and g["mode"] == "se_bound"
    assert g["old"]["upper_bound"] == pytest.approx(g["old"]["mean_delta"] + 2.0 * g["old"]["se"])
    assert g["old"]["upper_bound"] <= 1.0 and g["new"]["pass"]
    child = art.load_artifact(tmp_path / "ok" / "model.rmf")
    assert child.configs["update"]["settings"]["gate"] == {"mode": "se_bound", "se_mult": 2.0, "forget_tol_se": 2.0,
                                                           "block_days": 0, "forget_max": 1.0, "min_blocks": 2}
    # the pre-shift regime as the old block: the child damages it -> the bound exceeds a zero tolerance -> parent kept
    bad = _update(shifted["parent"], tmp_path / "bad", shifted["store"], spans=OLD_REGIME, **kw)
    assert bad.outcome == "parent_kept" and bad.gate["decision"] == "rejected" and bad.gate["new"]["pass"]
    assert bad.gate["old"]["upper_bound"] > 0.0 and "forget_max" in bad.gate["reason"]
    assert not (tmp_path / "bad" / "model.rmf").exists()
    # more time blocks asked for than the blocks hold: inconclusive, the parent is kept, the report says why
    inc = _update(shifted["parent"], tmp_path / "inc", shifted["store"], update__forget_max=1.0,
                  update__gate_min_blocks=100000, **kw)
    assert inc.outcome == "parent_kept" and inc.gate["decision"] == "inconclusive" and inc.gate["promoted"] is False
    assert "inconclusive" in inc.gate["reason"] and not (tmp_path / "inc" / "model.rmf").exists()
    on_disk = json.loads((tmp_path / "inc" / "update.json").read_text(encoding="utf-8"))
    assert on_disk["gate"]["decision"] == "inconclusive"
    assert art.file_sha256(shifted["parent"]) == shifted["sha"]


def test_acceptance_block_is_kept_apart_from_the_epoch_selection(shifted, tmp_path):
    seen: dict = {}
    hooks = {"anchors": lambda kind, items: seen.setdefault(kind, list(items))}
    frac = 0.4
    rep = update.incremental_update(shifted["parent"], gate_cfg(update__gate="se", update__replay_fraction=0.0,
                                                                update__accept_fraction=frac),
                                    tmp_path / "acc", device="cpu", weights=WEIGHTS, store=shifted["store"], hooks=hooks,
                                    **SPANS)
    val_start, ns1 = rep.spans["validation"]
    acc_start = update.validation_start_ns(val_start, ns1, frac)
    assert rep.spans["selection"] == [val_start, acc_start] and rep.spans["acceptance"] == [acc_start, ns1]
    # the trainer's selection rows end before the acceptance block (and their labels are purged at its start)
    sel = seen["selection"]
    assert sel and max(t for _, _, t in sel) < acc_start and min(t for _, _, t in sel) >= val_start
    tj = json.loads((tmp_path / "acc" / "training.json").read_text(encoding="utf-8"))
    assert iso_to_ns(tj["config"]["split"]["validation_end"]) == acc_start
    # the gate's new side is the acceptance block, its rows are not the selection rows
    g = rep.gate
    assert g["acceptance_block"] == [acc_start, ns1] and g["selection_block"] == [val_start, acc_start]
    nb = rep.new_validation_block
    assert nb["span"] == [val_start, acc_start]
    assert g["candidate_epoch"] > 0 and g["new"]["rows"] != sum(nb["before"]["rows"].values())
    # without the key: one block selects and accepts (the update of before)
    assert "selection" not in _update(shifted["parent"], tmp_path / "plain", shifted["store"], update__gate="se",
                                      update__replay_fraction=0.0).spans


def test_fine_tune_refuses_the_update_only_gate_options(shifted, tmp_path):
    for extra in ({"update__gate": "se_bound"}, {"update__gate": "se", "update__accept_fraction": 0.3}):
        with pytest.raises(AdaptError, match="se_bound"):
            fine_tune(shifted["parent"], gate_cfg(command="adapt", **extra), tmp_path / "ft", device="cpu",
                      what_is_new="x", weights=WEIGHTS, store=shifted["store"])
