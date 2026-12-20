import pytest
from rmf import profiles as P

@pytest.mark.parametrize("variant", ["REL", "SELF"])
@pytest.mark.parametrize("seconds", [60, 300, 900, 3600, 86400])
def test_brier_change_is_scoped(variant, seconds):
    full = P.preset_overrides("full-hybrid", variant, seconds)
    v2 = P.preset_overrides("v2", variant, seconds)
    assert full["train.w_brier"] == .05
    assert v2["train.w_brier"] == .05

def test_daily_full_hybrid_hpo_keeps_old_control():
    spec = P.full_hybrid_hpo_space("REL", 86400)
    assert spec["base"]["train.w_brier"] == .05
    assert spec["space"]["train.w_brier"]["choices"][0] == .05
    assert .25 in spec["space"]["train.w_brier"]["choices"]
    assert "train.w_brier" not in P.full_hybrid_hpo_space("REL", 3600)["space"]
    assert "train.w_brier" not in P.full_hybrid_hpo_space("SELF", 86400)["space"]

def test_explicit_legacy_weight_is_preserved():
    extra = {**P.preset_overrides("full-hybrid", "REL", 86400), "train.w_brier": .25}
    cfg = P.profile_config("REL", 86400, panels=[{"name": "P", "path": "unused", "bar_seconds": 86400}],
        split={"train_start":"2015-01-01T00:00:00Z","train_end":"2015-05-01T00:00:00Z",
               "validation_start":"2015-05-01T00:00:00Z","validation_end":"2015-07-01T00:00:00Z"},
        extra=extra)
    assert cfg["train"]["w_brier"] == .25
    spec = P.full_hybrid_hpo_space("REL", 86400, config=cfg)
    assert spec["base"]["train.w_brier"] == .25
    assert spec["space"]["train.w_brier"]["choices"][0] == .25

def test_daily_nll_and_dropout_research_choices_do_not_change_defaults():
    spec = P.full_hybrid_hpo_space("REL", 86400)
    assert spec["base"]["train.w_nll"] == .5
    assert spec["space"]["train.w_nll"]["choices"] == [.5, 1.]
    assert spec["base"]["net.dropout"] == .4
    assert spec["space"]["net.dropout"]["choices"] == [.4, .2]
    for key in ("train.w_nll", "net.dropout"):
        assert key not in P.full_hybrid_hpo_space("REL", 3600)["space"]
        assert key not in P.full_hybrid_hpo_space("SELF", 86400)["space"]
