"""Horizon-focused Stage C: masked loss, zero leakage and default compatibility."""
import pytest
import torch

from rmf import relational as R
from rmf.config import HASH_NEUTRAL_DEFAULTS
from rmf.profiles import REL_EXPERIMENT_KEYS


def _tiny():
    n, q, k = 40, 3, 1
    x = torch.linspace(-1, 1, n).unsqueeze(1)
    y = torch.stack((torch.sin(x[:, 0]), torch.cos(x[:, 0]),
                     0.4 * x[:, 0] + 0.05), dim=1)
    logits = torch.zeros(n, q, k)
    mu = torch.zeros(n, q, k)
    sg = torch.ones(n, q, k)
    cache = dict(logits=logits, mu=mu, sigma=sg,
                 f=torch.zeros(n, q), scale=torch.ones(n, q),
                 y=y, valid=torch.ones(n, q, dtype=torch.bool),
                 pair=R.crps_pair(logits, mu, sg))
    return cache, x, torch.zeros(n, dtype=torch.long), torch.ones(q, 1)


def test_other_horizons_cannot_supply_missing_rows_or_days_for_admission():
    cache = {"valid": torch.tensor([[True, True], [False, True], [True, False]])}
    group = torch.ones(3, dtype=torch.long)
    times = torch.tensor([0, 1, 86_400_000_000_000])
    for mask, expected in [(None, (3, 2)), ([False, True], (2, 1))]:
        ok = R._fit_rows(cache, mask)
        counts = R.group_row_counts(group, ok, 2)
        days = R.group_day_counts(group, ok, times, 2)
        assert (int(counts[1]), int(days[1])) == expected
        assert bool(R.trainable_groups(counts, 3)[1]) == (mask is None)
        assert bool(R.trainable_groups(counts, 2, days, 2)[1]) == (mask is None)


def test_horizon_mask_excludes_other_targets_from_loss_and_gradient():
    cache, x, group, psi = _tiny()
    mask = torch.tensor([False, False, True])
    kw = dict(clip=1.0, w_nll=1.0, w_crps=0.3, dev=torch.device("cpu"))
    original = R.data_loss(cache, x, group, psi, torch.zeros(1, 1, 1), fit_query_mask=mask, **kw)
    changed = {**cache, "y": cache["y"].clone()}
    changed["y"][:, :2] *= 5.0
    again = R.data_loss(changed, x, group, psi, torch.zeros(1, 1, 1), fit_query_mask=mask, **kw)
    assert original == pytest.approx(again, abs=1e-13)
    no_mask = R.data_loss(changed, x, group, psi, torch.zeros(1, 1, 1), **kw)
    assert no_mask != pytest.approx(original)
    p = torch.zeros(1, 1, 1, dtype=torch.float64, requires_grad=True)
    R.data_loss(cache, x, group, psi, p, fit_query_mask=mask, backward=True, **kw)
    assert torch.isfinite(p.grad).all()


def test_masked_stage_c_fits_only_selected_query_and_records_counts():
    cache, x, group, psi = _tiny()
    mask = torch.tensor([False, False, True])
    p, info = R.fit_loadings(cache, x, group, psi, n_fit_groups=1, l2=0.03,
                             clip=1.0, w_nll=1.0, w_crps=0.3,
                             dev=torch.device("cpu"), fit_query_mask=mask,
                             lbfgs={"lr": 0.5, "max_iter": 10, "max_eval": 15,
                                    "history_size": 5, "line_search_fn": "strong_wolfe"})
    assert p.shape == (1, 1, 1)
    assert info["n_valid"] == x.shape[0]
    assert info["loss_before"] is not None and info["loss_after"] <= info["loss_before"]
    with pytest.raises(R.RelationalError, match="fit_query_mask"):
        R.data_loss(cache, x, group, psi, p, fit_query_mask=[False, False, False],
                    clip=1.0, w_nll=1.0, w_crps=0.3, dev=torch.device("cpu"))


def test_new_fit_horizon_is_hash_neutral_when_absent_and_rel_only():
    assert HASH_NEUTRAL_DEFAULTS["train.rel_fit_horizon"] == 0
    assert "train.rel_fit_horizon" in REL_EXPERIMENT_KEYS
