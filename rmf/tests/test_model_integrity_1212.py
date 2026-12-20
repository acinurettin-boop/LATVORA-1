"""Boundary cases found by checking causal and numerical invariants of the model."""
from types import SimpleNamespace
import json
import math

import numpy as np
import pytest
import torch

from rmf import hpo, trainer, bars_contract
from rmf.ids import MetaTable, CATEGORY_FIELDS
from rmf.forecast_extras import LiveServing
from rmf.models.fourier import fourier
from rmf.models.tailguard import CrashTail
from rmf.adapt_layers import LoRAHooks


@pytest.mark.parametrize("bad", [" ", "unknown", None, "  Unknown ", "UNKNOWN"])
def test_absent_categories_cannot_define_cohorts(bad):
    with pytest.raises(bars_contract.BarsRefusal):
        bars_contract.check_calendars(["a"], {"a": bad})
    row = dict(instrument_id="a", economic_id="a", asset_class=bad, calendar_id=bad, effective_from_ns=0)
    m = MetaTable.from_records([row])
    for field in ["calendar_id", "asset_class"]:
        assert m.category_codes("a", 1)[CATEGORY_FIELDS.index(field)] == 0


def test_live_feedback_cannot_travel_backwards():
    live = LiveServing([], bar_seconds=60)
    fc = dict(weights=[1.], loc=[0.], scale=[1.], asof=100)
    with pytest.raises(ValueError, match="label_available"):
        live.observe(0, 1, fc, .5, 1)
    assert not live.sidecar.queue


def test_shared_shortlist_rejects_overlapping_inner_selection():
    from test_hpo_rerank import F1, F2
    folds, windows = hpo.inner_outer_folds([F1, F2], .5)
    run = SimpleNamespace(cfg={}, panel={"bar_seconds": 86400}, folds=folds)
    with pytest.raises(hpo.HPOError, match="all folds"):
        hpo._Runner._outer_windows(run, windows)


def test_stale_outer_cache_not_a_finalist(tmp_path):
    result = dict(clean_reranked=True, finalist={"trial": 1},
                  confirmation={"windows": {"a": [1, 2], "b": [1, 2]}})
    (tmp_path/hpo.RERANK_FILE).write_text(json.dumps(result))
    with pytest.raises(hpo.FinalistRuleError):
        hpo.finalist(tmp_path)


def test_crash_drawdown_includes_first_loss_and_preserves_old_semantics_on_request():
    x = torch.zeros(2, 48)
    x[0, 0] = x[1, 1] = -6.
    mask = torch.ones_like(x, dtype=torch.bool)
    expected = torch.full((2,), -6. / math.sqrt(48.))
    torch.testing.assert_close(CrashTail.drawdown(x, mask), expected)
    assert CrashTail.drawdown(x, mask, include_origin=False)[0] == 0.


@pytest.mark.parametrize("dora", [False, True])
def test_crash_low_rank_gate_gets_gradients_and_merges(dora):
    m = CrashTail()
    with torch.no_grad():
        m.lin.weight.fill_(.015)
    hooks = LoRAHooks(m, rank=2, dora=dora)
    z = torch.zeros(2, 1, 4)
    inputs = (z, z, z+1, torch.ones(2, 6), torch.zeros(2), torch.ones(2, 1, 2))
    prob = m(*inputs)[-1]
    prob.sum().backward()
    delta = hooks.mods[0][3]
    assert delta.grad.abs().sum() > 0.
    with torch.no_grad():
        delta.add_(.01)
        updated = m(*inputs)[-1]
        assert not torch.equal(prob, updated)
        hooks.merge()
        torch.testing.assert_close(updated, m(*inputs)[-1])


def test_fourier_never_overflows_on_supported_horizons():
    assert torch.isfinite(fourier(torch.tensor([math.log(21.), 89.]), 121)).all()
    with pytest.raises(ValueError, match="fourier"):
        fourier(torch.tensor([math.log(21.)]), 127)


def test_null_preserves_maturity_and_is_not_an_anti_predictor():
    fixed = []
    valid = np.array([[True, True], [True, False], [False, False]])
    for t in range(500):
        batch = dict(target_sid=["a", "b", "c"], asof=[t]*3, tgt_cat=np.ones((3, 1)),
                     scale=np.ones((3, 2)), y_valid=valid)
        donor = trainer._null_donors(batch, 0)
        np.testing.assert_array_equal(np.take_along_axis(valid, donor, axis=0), valid)
        fixed.append(donor[0, 0] == 0)
    assert .4 < np.mean(fixed) < .6


@pytest.mark.parametrize("bad", [dict(w_mae=.1), dict(loc_readout="ridge")])
def test_null_cannot_refit_actual_direction(bad):
    with pytest.raises(trainer.TrainingError, match="null"):
        trainer._open_config({"train": dict(null_direction_flip=True, **bad)}, "cpu")


def test_brier_decomposition_with_weighted_ties():
    p = np.array([.1, .1, .4, .5, .7])
    y = np.array([1., 1., 0., 0., 1.])
    r = trainer._brier_decomposition(p, y)
    assert r["brier"] - r["mcb"] == pytest.approx(.2)
    assert r["brier"] == pytest.approx(r["mcb"] - r["dsc"] + r["unc"])


@pytest.mark.parametrize("anchored", [True, False])
def test_local_zero_density_is_continuous_at_cell_boundaries(anchored):
    from rmf.flat_return import local_map, adjusted_map
    u = np.linspace(0., 1., 41)
    base = np.tile(u, (3, 1))
    p = np.array([.5-1.e-15, .5, .5+1.e-15])
    rates = np.full(3, .1)
    directional = adjusted_map(base, rates, np.ones(3)) if anchored else None
    g = local_map(u, base, p, rates, directional=directional)
    assert np.max(np.ptp(g, axis=0)) < 1.e-12
    assert np.all(np.diff(g, axis=1) > 0.)


def test_new_crash_config_pins_window_origin_old_artifact_does_not():
    from test_size_keys import ncfg_of
    from rmf.config import config_hash
    old = ncfg_of("net.crash_tail=true", "net.crash_drawdown_origin=false")
    assert "crash_drawdown_origin" not in old.to_dict()
    assert type(old).from_dict(old.to_dict()) == old
    assert ncfg_of("net.crash_tail=true").crash_drawdown_origin
    legacy = {"crash_tail": True}
    assert config_hash({"net": legacy}) == config_hash({"net": dict(legacy, crash_drawdown_origin=False)})
    assert config_hash({"net": legacy}) != config_hash({"net": dict(legacy, crash_drawdown_origin=True)})
    assert not old.crash_drawdown_origin
    meta = SimpleNamespace(vocab={k: [] for k in CATEGORY_FIELDS})
    fresh = trainer.net_config_from(old.to_dict(), meta, old.n_features, old.n_q)
    assert fresh.to_dict()["crash_drawdown_origin"]
    assert type(old).from_dict(fresh.to_dict()) == fresh


def test_tail_regimes_are_query_local_and_two_experts_can_learn():
    from rmf.models.tailguard import LearnedTail
    with pytest.raises(ValueError, match="even"):
        LearnedTail(3, skew=True, symmetric=False)
    layer = LearnedTail(4, regimes=2, query_gate=True)
    s = torch.tensor([[[.3, .7, .3, .7], [3., 4., 3., 4.]]])
    logits, mu = s*0., s*0.
    h = torch.tensor([[1., 21.]])
    layer(logits, mu, s, h)[2].sum().backward()
    assert layer.gate.weight.grad.abs().sum() > 0.
    with torch.no_grad():
        layer.gate.weight.fill_(.25)
        layer.reg_nu.copy_(torch.tensor([.5, -.5]))
    many = layer(logits, mu, s, h)
    single = layer(logits[:, :1], mu[:, :1], s[:, :1], h[:, :1])
    for a, b in zip(many[:4], single[:4], strict=True):
        torch.testing.assert_close(a[:, :1], b)


@pytest.mark.parametrize("module", ["attention", "split"])
@pytest.mark.parametrize("dora", [False, True])
def test_sliced_and_functional_linears_use_effective_adapters(module, dora):
    from rmf.adapt_layers import _MAB
    from test_size_keys import ncfg_of, build
    torch.manual_seed(11)
    if module == "attention":
        layer = _MAB(8, 2)
        x = torch.randn(4, 3, 8)
        run = lambda: layer(x, x)
        key = "att.out_proj"
    else:
        layer = build(ncfg_of("net.scale_hidden_splits=[4]")).scale_branch
        x = torch.randn(4, 3, layer.mlp[0].in_features)
        run = lambda: layer.mlp_output(x)
        key = "out"
    hooks = LoRAHooks(layer, rank=2, dora=dora)
    delta = next(b for name, _, _, b in hooks.mods if name == key)
    run().reshape(-1)[0].backward()
    assert delta.grad is not None and delta.grad.abs().sum() > 0.
    with torch.no_grad():
        delta.normal_(std=.01)
        before = run()
        hooks.merge()
        torch.testing.assert_close(before, run(), atol=1.e-6, rtol=1.e-5)


def test_flat_transfer_keeps_tails_monotonic_and_does_not_charge_ties_twice():
    from rmf.flat_return import residual_flat_map
    u = np.linspace(0., 1., 41)
    raw = np.tile(u, (3, 1))
    raw[2] = raw[2] ** .7
    g = residual_flat_map(u, raw, np.full(3, .5), np.array([.1, 0., .1]))
    np.testing.assert_array_equal(g[1:], raw[1:])
    assert g[0, 20] == pytest.approx(.525)
    assert np.all(np.diff(g, axis=1) > 0.)
    assert np.min(np.diff(g[0])) >= .35 * .025
    np.testing.assert_allclose(g[0, (u<=.1) | (u>=.9)], u[(u<=.1) | (u>=.9)])


def test_update_cut_includes_legacy_acceptance_information():
    from rmf.artifact import information_end
    base = dict(selection_span=[1, 10], available_from=9)
    assert information_end(base) == 10
    assert information_end({**base, "available_from": 15}) == 16
    assert information_end({**base, "acceptance_span": [10, 18]}) == 18
    assert information_end({**base, "update": {"spans": {"acceptance": [10, 18]}}}) == 18


def test_only_new_daily_rel_profile_has_residual_tie_guard():
    from rmf.profiles import preset_overrides, FULL_HYBRID_PRESET
    for seconds in (60, 300, 900, 3600, 86400):
        for variant in ("SELF", "REL"):
            cfg = preset_overrides(FULL_HYBRID_PRESET, variant, seconds)
            assert bool(cfg.get("calibration.flat_residual")) == (variant == "REL" and seconds == 86400)


def test_parent_gate_version_pinned_on_continuation():
    inherited = {"crash_drawdown_origin": True, "tail_query_gate": True}
    trainer.pin_parent_semantics(inherited, {"crash_tail": True, "tail_regimes": 2})
    assert inherited == {"crash_drawdown_origin": False, "tail_query_gate": False}
    trainer.pin_parent_semantics(inherited, {"crash_tail": True, "crash_drawdown_origin": True})
    assert inherited["crash_drawdown_origin"]
