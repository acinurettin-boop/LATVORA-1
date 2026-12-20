"""``net.slot_season_init``: the L29 seasonal read-out may start at its theoretical value (models/scale_branch.py)."""
import torch

from rmf.models.net import NetConfig
from rmf.models.scale_branch import ScaleBranch


def test_the_constant_member_starts_at_the_configured_value_and_zero_is_the_old_branch():
    base = ScaleBranch(NetConfig(slot_season=True))
    assert torch.equal(base.slot_w, torch.zeros_like(base.slot_w))
    full = ScaleBranch(NetConfig(slot_season=True, slot_season_init=1.0))
    assert float(full.slot_w[0]) == 1.0 and torch.equal(full.slot_w[1:], torch.zeros_like(full.slot_w[1:]))
    assert ScaleBranch(NetConfig(slot_season=False, slot_season_init=1.0)).slot_w is None
    assert NetConfig().slot_season_init == 0.0 and NetConfig().slot_season_init_short == 0.0
    prof = ScaleBranch(NetConfig(slot_season=True, slot_season_init=0.854, slot_season_init_short=-0.754))
    assert abs(float(prof.slot_w[0]) - 0.854) < 1e-6 and abs(float(prof.slot_w[-1]) + 0.754) < 1e-6
