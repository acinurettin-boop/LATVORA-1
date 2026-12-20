"""The relational term of the scale branch (``rmf/models/xs.py``).

Contract under test: zero initialisation => output exactly 0; the value against an independent computation; UNKNOWN
group and ``has = False`` => exactly 0 and no gradient; gradient only to the groups present; the support rule (a frozen
group keeps its loading -- zero stays zero -- under optimiser steps); the shrinkage penalty; the state dict.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rmf.models.fourier import TERMSTRUCT_DIM, termstruct_basis
from rmf.models.xs import XsTerm, group_row_counts, trainable_groups

G, S, B, Q = 5, 4, 12, 6                    # groups (index 0 = UNKNOWN), statistics, rows, queries


def _batch(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    d = torch.randint(0, 3, (B, Q), generator=g).to(dtype)
    h = torch.randint(1, 30, (B, Q), generator=g).to(dtype)
    queries = torch.stack([d, h], dim=-1)
    xs_stat = torch.randn(B, S, generator=g, dtype=dtype)
    group = torch.tensor([1, 3, 0, 1, 3, 3, 0, 1, 1, 3, 1, 0])         # groups 2 and 4 never occur
    has = torch.tensor([True, True, True, False, True, True, False, True, False, True, True, True])
    return queries, xs_stat, group, has


def _filled(seed=1) -> XsTerm:
    term = XsTerm(G, S)
    with torch.no_grad():
        term.B.copy_(torch.randn(G, S, TERMSTRUCT_DIM, generator=torch.Generator().manual_seed(seed)))
    return term


def test_zero_init_is_exact_zero_and_state_dict_is_one_tensor():
    term = XsTerm(G, S)
    assert term.B.shape == (G, S, TERMSTRUCT_DIM) and not term.B.any()
    assert list(term.state_dict()) == ["B"]                             # the mask is not an artifact tensor
    assert sum(p.numel() for p in term.parameters()) == G * S * TERMSTRUCT_DIM
    queries, xs_stat, group, has = _batch()
    out = term(queries, xs_stat, group, has)
    assert out.shape == (B, Q) and out.dtype == torch.float32
    assert torch.equal(out, torch.zeros(B, Q))
    f_sigma = torch.randn(B, Q)
    assert torch.equal(f_sigma + out, f_sigma)                          # the network without the term, bit for bit
    assert term.trainable_groups.tolist() == [False, True, True, True, True]
    with pytest.raises(ValueError, match="basis"):
        XsTerm(G, S, basis="fourier")
    with pytest.raises(ValueError):
        XsTerm(0, S)


def test_value_equals_independent_computation():
    term = _filled()
    queries, xs_stat, group, has = _batch()
    out = term(queries, xs_stat, group, has).detach().numpy()
    psi = termstruct_basis(queries.double()).numpy()
    Bn, xn = term.B.detach().double().numpy(), xs_stat.double().numpy()
    want = np.zeros((B, Q))
    for b in range(B):
        if not bool(has[b]) or int(group[b]) == 0:
            continue
        for q in range(Q):
            for s in range(S):
                want[b, q] += xn[b, s] * float(Bn[int(group[b]), s] @ psi[b, q])
    np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-5)
    live = (has & (group != 0)).numpy()
    assert (np.abs(want[live]) > 1e-3).all()
    # the one-line einsum of the design formula, on the rows that carry the term
    ein = torch.einsum("bs,bsm,bqm->bq", xs_stat, term.B.detach()[group], termstruct_basis(queries))
    np.testing.assert_allclose(out[live], ein.numpy()[live], rtol=1e-5, atol=1e-5)
    # a basis handed in by the caller is the same value; float64 inputs give a float64 term
    assert torch.equal(term(queries, xs_stat, group, has, psi=termstruct_basis(queries)),
                       term(queries, xs_stat, group, has))
    o64 = term(queries.double(), xs_stat.double(), group, has)
    assert o64.dtype == torch.float64
    np.testing.assert_allclose(o64.detach().numpy(), want, rtol=1e-5, atol=1e-5)


def test_unknown_group_and_closed_gate_are_exact_zero_without_gradient():
    term = _filled()                                                    # row 0 of B is NOT zero here
    assert term.B[0].abs().min() > 0
    queries, xs_stat, group, has = _batch()
    xs_bad = xs_stat.clone()
    xs_bad[~has] = float("nan")                                         # whatever a closed row holds, it is not read
    xs_bad[group == 0] = float("inf")
    out = term(queries, xs_bad, group, has)
    dead = ~has | (group == 0)
    assert dead.sum() == 5 and torch.equal(out[dead], torch.zeros(int(dead.sum()), Q))
    assert torch.isfinite(out).all() and (out[~dead].abs() > 0).all()
    assert torch.equal(out, term(queries, xs_stat, group, has))
    out.square().sum().backward()
    assert torch.isfinite(term.B.grad).all()
    assert not term.B.grad[0].any()                                     # UNKNOWN: never a gradient
    # all rows UNKNOWN, gate open: zero output, zero gradient everywhere
    term.zero_grad()
    z = term(queries, xs_stat, torch.zeros(B, dtype=torch.long), torch.ones(B, dtype=torch.bool))
    assert torch.equal(z, torch.zeros(B, Q))
    (z.sum() + 0 * term.B.sum()).backward()
    assert not term.B.grad.any()
    # all gates closed
    term.zero_grad()
    z = term(queries, xs_stat, group, torch.zeros(B, dtype=torch.bool))
    assert torch.equal(z, torch.zeros(B, Q))
    z.sum().backward()
    assert not term.B.grad.any()


def test_gradient_reaches_only_the_groups_present():
    term = XsTerm(G, S)                                                 # zero init: the gradient is still non-zero
    queries, xs_stat, group, has = _batch()
    target = torch.randn(B, Q, generator=torch.Generator().manual_seed(4))
    (term(queries, xs_stat, group, has) - target).square().mean().backward()
    hit = term.B.grad.abs().sum(dim=(1, 2)) > 0
    assert hit.tolist() == [False, True, False, True, False]            # groups 1 and 3 occur with an open gate
    assert not term.B.grad[[0, 2, 4]].any()
    # the gradient equals the analytic one: d out[b, q] / d B[g, s, m] = 1[g_b = g] * has_b * xs[b, s] * psi[b, q, m]
    term2 = _filled()
    w = torch.randn(B, Q, generator=torch.Generator().manual_seed(5))
    (term2(queries, xs_stat, group, has) * w).sum().backward()
    psi = termstruct_basis(queries)
    want = torch.zeros(G, S, TERMSTRUCT_DIM)
    for b in range(B):
        if bool(has[b]) and int(group[b]) != 0:
            want[int(group[b])] += torch.einsum("s,qm,q->sm", xs_stat[b], psi[b], w[b])
    np.testing.assert_allclose(term2.B.grad.numpy(), want.numpy(), rtol=1e-4, atol=1e-5)


def test_support_rule_helpers():
    _, _, group, has = _batch()
    cnt = group_row_counts(group, has, G)
    assert cnt.tolist() == [2, 3, 0, 4, 0]                              # rows with an open gate per group
    assert group_row_counts(group.numpy(), has.numpy(), G).tolist() == cnt.tolist()
    assert trainable_groups(cnt, 4).tolist() == [False, False, False, True, False]
    assert trainable_groups(cnt, 3).tolist() == [False, True, False, True, False]
    assert trainable_groups(cnt, 1).tolist() == [False, True, False, True, False]     # group 0 never
    assert trainable_groups(cnt + cnt, 4).tolist() == [False, True, False, True, False]   # counts add over batches
    with pytest.raises(ValueError, match="group codes"):
        group_row_counts(torch.tensor([G]), torch.tensor([True]), G)
    term = XsTerm(G, S)
    term.set_trainable_groups([True, True, False, True, False])
    assert term.trainable_groups.tolist() == [False, True, False, True, False]
    with pytest.raises(ValueError, match="entries"):
        term.set_trainable_groups([True, False])


def _opt(name, params):
    if name == "sgd":
        return torch.optim.SGD(params, lr=0.05, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr=0.05)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=0.05, weight_decay=0.1)
    return torch.optim.LBFGS(params, lr=0.5, max_iter=5, history_size=5, line_search_fn="strong_wolfe")


@pytest.mark.parametrize("opt_name", ["sgd", "adam", "adamw", "lbfgs"])
def test_support_mask_keeps_untrained_groups_at_zero_under_optimiser_steps(opt_name):
    torch.manual_seed(0)
    term = XsTerm(G, S)
    queries, xs_stat, _, _ = _batch()
    group = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 2, 3])          # every group occurs
    has = torch.ones(B, dtype=torch.bool)
    target = torch.randn(B, Q, generator=torch.Generator().manual_seed(9))
    term.set_trainable_groups(trainable_groups(group_row_counts(group, has, G), 3))    # group 4 has 2 rows: frozen
    assert term.trainable_groups.tolist() == [False, True, True, True, False]
    opt = _opt(opt_name, [term.B])

    def closure():
        opt.zero_grad()
        loss = (term(queries, xs_stat, group, has) - target).square().mean() + 1e-3 * term.l2_penalty()
        loss.backward()
        return loss

    first = float(closure().detach())
    for _ in range(4):
        opt.step(closure)
    assert float(closure().detach()) < first                                     # the trainable groups did learn
    assert not term.B.grad[[0, 4]].any()
    assert not term.B[0].any() and not term.B[4].any()                  # exactly zero: UNKNOWN and the thin market
    assert all(bool(term.B[g].any()) for g in (1, 2, 3))
    out = term(queries, xs_stat, group, has)
    assert torch.equal(out[group == 4], torch.zeros(int((group == 4).sum()), Q))       # = the SELF parent there
    assert torch.equal(out[group == 0], torch.zeros(int((group == 0).sum()), Q))
    assert (out[(group != 0) & (group != 4)].abs() > 0).any()


def test_frozen_group_keeps_a_non_zero_loading_and_still_contributes():
    term = _filled()
    queries, xs_stat, group, has = _batch()
    before = term.B.detach().clone()
    full = term(queries, xs_stat, group, has).detach()
    term.set_trainable_groups([False, True, False, False, False])       # only group 1 trains; 3 keeps its loading
    assert torch.equal(term(queries, xs_stat, group, has).detach(), full)
    opt = torch.optim.Adam([term.B], lr=0.05)
    for _ in range(3):
        opt.zero_grad()
        (term(queries, xs_stat, group, has).square().mean() + 1e-2 * term.l2_penalty()).backward()
        assert not term.B.grad[[0, 2, 3, 4]].any()
        opt.step()
    assert torch.equal(term.B.detach()[[0, 2, 3, 4]], before[[0, 2, 3, 4]])
    assert not torch.equal(term.B.detach()[1], before[1])
    rows3 = (group == 3) & has
    assert torch.equal(term(queries, xs_stat, group, has).detach()[rows3], full[rows3]) and full[rows3].abs().min() > 0


def test_l2_penalty_is_shrinkage_to_zero_of_the_trainable_groups():
    assert float(XsTerm(G, S).l2_penalty().detach()) == 0.0
    term = _filled()
    np.testing.assert_allclose(float(term.l2_penalty().detach()), float(term.B.detach()[1:].square().sum()), rtol=1e-6)
    term.set_trainable_groups([False, True, False, True, False])
    np.testing.assert_allclose(float(term.l2_penalty().detach()), float(term.B.detach()[[1, 3]].square().sum()), rtol=1e-6)
    term.l2_penalty().backward()
    assert not term.B.grad[[0, 2, 4]].any()
    np.testing.assert_allclose(term.B.grad[[1, 3]].numpy(), 2 * term.B.detach()[[1, 3]].numpy(), rtol=1e-6)


def test_bad_inputs_are_refused_and_state_roundtrip():
    term = _filled()
    queries, xs_stat, group, has = _batch()
    with pytest.raises(ValueError, match="group codes"):
        term(queries, xs_stat, torch.full((B,), G), has)
    with pytest.raises(ValueError, match="xs_stat"):
        term(queries, xs_stat[:, :3], group, has)
    term.set_trainable_groups([False, True, False, False, False])
    other = XsTerm(G, S)
    other.load_state_dict(term.state_dict())                            # strict: exactly the tensor B
    assert torch.equal(other(queries, xs_stat, group, has), term(queries, xs_stat, group, has))
    assert other.trainable_groups.tolist() == [False, True, True, True, True]          # the mask is run state, not saved
    # int32 codes (the sampler's arrays) and float gates are accepted
    assert torch.equal(term(queries, xs_stat, group.to(torch.int32), has.to(torch.float32)),
                       term(queries, xs_stat, group, has))


@pytest.mark.parametrize("method", ["forward", "location"])
def test_group_range_keeps_boundaries_and_refuses_invalid_codes_without_support(method):
    term = XsTerm(G, S, loc=True)
    with torch.no_grad():
        term.B.fill_(0.01)
        term.loc_B.fill_(0.01)
    apply = getattr(term, method)
    queries, xs, group, has = _batch()
    group[0] = G - 1
    live = apply(queries, xs, group.to(torch.int32), has)
    assert live.shape == (B, Q) and live[0].abs().sum() > 0
    assert not live[(group == 0) | ~has].any()

    empty = apply(queries[:0], xs[:0], group[:0], has[:0])
    assert empty.shape == (0, Q) and empty.dtype == live.dtype

    for outside in ([-1], [G], [-1, G]):
        bad = group.clone()
        bad[:len(outside)] = torch.tensor(outside)
        with pytest.raises(ValueError, match=r"group codes must lie in \[0, %d\)" % G):
            apply(queries, xs, bad, torch.zeros_like(has))


def test_optional_signed_location_is_zero_at_start_bounded_and_masked():
    """A future REL direction path must not perturb SELF at initialisation or unsupported markets."""
    queries, xs, group, has = _batch()
    plain = XsTerm(G, S)
    assert "loc_B" not in plain.state_dict()
    with pytest.raises(ValueError, match="disabled"):
        plain.location(queries, xs, group, has)
    t = XsTerm(G, S, loc=True, loc_bound=0.25)
    assert "loc_B" in t.state_dict()
    assert t.loc_B.shape == t.B.shape
    assert t.param_count(G, S, loc=True) == 2 * t.B.numel()
    assert torch.equal(t.location(queries, xs, group, has), torch.zeros(B, Q))
    with torch.no_grad():
        t.loc_B[1, 0].fill_(1.0)
        t.loc_B[3, 0].fill_(-1.0)
        t.loc_B[0].fill_(100.0)   # UNKNOWN must remain invisible even if stored data are invalid
    out = t.location(queries, xs, group, has)
    dead = ~has | (group == 0)
    assert torch.equal(out[dead], torch.zeros(int(dead.sum()), Q))
    assert bool((out[~dead].abs() > 0).any())
    assert bool((out.abs() <= 0.25).all())
    t.set_trainable_groups([False, True, False, False, False])
    kept = out[group == 3].detach().clone()
    (t.location(queries, xs, group, has).square().sum() + 1e-3 * t.l2_penalty()).backward()
    assert not t.loc_B.grad[[0, 2, 3, 4]].any()
    assert torch.isfinite(t.loc_B.grad).all()
    assert torch.equal(t.location(queries, xs, group, has)[group == 3], kept)
    # Closed rows are never allowed to propagate non-finite masked peer features.
    damaged = xs.clone()
    damaged[dead] = float("nan")
    assert torch.equal(t.location(queries, damaged, group, has), t.location(queries, xs, group, has))
    with pytest.raises(ValueError, match="loc must be a bool"):
        XsTerm(G, S, loc=1)
    with pytest.raises(ValueError, match="loc_bound"):
        XsTerm(G, S, loc=True, loc_bound=-1.0)


def test_target_conditioned_signed_relational_location_only_activates_with_peers():
    queries, _, _, _ = _batch()
    term = XsTerm(G, S, loc=True, loc_own=True, loc_bound=0.4)
    assert set(term.state_dict()) == {"B", "loc_B", "loc_C"}
    assert XsTerm.param_count(G, S, loc=True, loc_own=True) == 3 * G * S * TERMSTRUCT_DIM
    x = torch.zeros(B, S)
    x[:, 0] = 1.0
    group = torch.ones(B, dtype=torch.long)
    group[-2:] = 0
    has = torch.ones(B, dtype=torch.bool)
    has[-3] = False
    own = torch.ones(B)
    own[1::2] = -1.0
    psi = torch.zeros(B, Q, TERMSTRUCT_DIM)
    psi[..., 0] = 1.0
    assert torch.equal(term.location(queries, x, group, has, psi, own), torch.zeros(B, Q))
    with torch.no_grad():
        term.loc_C[1, 0, 0] = 0.8
    shifted = term.location(queries, x, group, has, psi, own)
    assert (shifted[0] > 0).all() and (shifted[1] < 0).all()
    assert float(shifted.abs().max()) <= 0.4
    assert torch.equal(shifted[-3:], torch.zeros(3, Q))
    t_no_own = XsTerm(G, S, loc=True)
    assert "loc_C" not in t_no_own.state_dict()
    with pytest.raises(ValueError, match="own_ret"):
        term.location(queries, x, group, has, psi)
    with pytest.raises(ValueError, match="loc_own"):
        XsTerm(G, S, loc_own=True)
    # An unknown market must not leak stored loc_C or receive gradients even when its input is nonfinite.
    damaged_x, damaged_own = x.clone(), own.clone()
    damaged_x[~(has & (group != 0))] = float("nan")
    damaged_own[-3:] = float("nan")
    assert torch.equal(term.location(queries, damaged_x, group, has, psi, damaged_own)[-3:],
                       torch.zeros(3, Q))
    # The original forward's inputs remain untouched: avoid PyTorch's in-place version-counter fault.
    shifted.sum().backward()
    assert term.loc_C.grad[0].abs().sum() == 0.0
    assert term.loc_C.grad[1].abs().sum() > 0.0
