"""Scale encoder (``rmf/models/scale_encoder.py``; 3.19 item 2) -- standalone module tests.

What is pinned here, for every kind of the capacity ladder (summary / tcn / gru / transformer): the zero-initialised term is
exactly 0 (a model with the encoder starts bit-equal to the model without it); the term is bounded by ``out_bound``; only
observed bars of the given window are read (masked positions, bars before the window; for the TCN nothing earlier than the
receptive field); any window length works and a row without an observed bar gets exactly 0; batch rows are independent;
the closed-form parameter count equals the built module from ~1e3 to > 1e6 parameters; every parameter receives gradient;
building the module does not touch the global random stream; the regularisation hooks; and a synthetic task whose
log-scale depends on the realised variance of bars k-20 .. k-5 (invisible in the last bar): training ONLY the encoder on a
frozen constant base lowers the Gaussian NLL, which a last-bar log-linear model cannot.  CPU only.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from rmf.models.fourier import TERMSTRUCT_DIM, termstruct_basis
from rmf.models.scale_branch import last_bar_features
from rmf.models.scale_encoder import (DIR_FEAT_DIM, KINDS, SCALE_ENCODERS, ScaleEncoder, age_encoding, bounded,
                                     causal_dir_features, freeze_base, rough_bar_features)

F_, NQ = 9, 5
INF = float("inf")
# small, test-sized members of the ladder (one per kind) and a deeper one (residual branches exist => drop_path allowed)
SMALL = {"summary": dict(width=12, depth=1), "tcn": dict(width=8, depth=1, dilations=(1, 2, 4)),
         "gru": dict(width=10, depth=1), "transformer": dict(width=8, depth=1, heads=2, latents=3)}
DEEP = {"summary": dict(width=24, depth=3), "tcn": dict(width=16, depth=2, kernel=2, dilations=(1, 2)),
        "gru": dict(width=16, depth=2), "transformer": dict(width=16, depth=2, heads=4, latents=4, ff_mult=3)}
SMALL["moderntcn"], DEEP["moderntcn"] = SMALL["tcn"], DEEP["tcn"]
SIZES = [(k, s) for k in KINDS for s in ("small", "deep")]


def _enc(kind, size="small", n_q=NQ, **kw) -> ScaleEncoder:
    args = dict(SMALL[kind] if size == "small" else DEEP[kind])
    args.update(kw)
    return ScaleEncoder(F_, n_q, kind=kind, **args).eval()


def _inputs(b=6, length=24, n_queries=3, seed=0, p_obs=0.8):
    """Raw inputs: values at masked positions are NOT zeroed (the encoder must ignore them); row 0 is fully observed."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, length, F_, generator=g)
    mask = torch.rand(b, length, generator=g) < p_obs
    mask[0] = True
    q = torch.randn(b, NQ, generator=g)
    d = torch.randint(0, 3, (b, n_queries), generator=g).float()
    h = torch.randint(1, 22, (b, n_queries), generator=g).float()
    return x, mask, torch.stack([d, h], dim=-1), q


def _perturb(enc: ScaleEncoder, std=0.3, seed=1) -> ScaleEncoder:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in enc.zero_init_params():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return enc


# ------------------------------------------------------------------------------------------------------- zero start
@pytest.mark.parametrize("kind,size", SIZES)
@pytest.mark.parametrize("train", [False, True])
def test_zero_initialised_term_is_exactly_zero_and_the_base_scale_is_bit_equal(kind, size, train):
    enc = _enc(kind, size, shape_dim=12, dropout=0.2, drop_path=0.2 if size == "deep" else 0.0)
    enc.train(train)
    x, mask, queries, q = _inputs()
    with torch.no_grad():
        term, shape = enc(x, mask, queries, q)
    assert term.shape == (6, 3) and shape.shape == (6, 12)
    assert torch.equal(term, torch.zeros_like(term)) and torch.equal(shape, torch.zeros_like(shape))
    assert all(float(p.detach().abs().max()) == 0.0 for p in enc.zero_init_params())
    # what the integrator does: f_sigma + term before the clamp => the same scale multiplier, bit for bit
    f_base = torch.randn(6, 3, generator=torch.Generator().manual_seed(3))
    assert torch.equal(torch.exp(torch.clamp(f_base + term, -1.0, 1.0)), torch.exp(torch.clamp(f_base, -1.0, 1.0)))


def test_one_megaparameter_encoders_start_at_exactly_zero_too():
    x, mask, queries, q = _inputs(b=2, length=16)
    for kind, kw in BIG.items():
        enc = ScaleEncoder(F_, NQ, kind=kind, **kw).eval()
        assert enc.n_params() >= 1_000_000
        with torch.no_grad():
            term, shape = enc(x, mask, queries, q)
        assert shape is None and torch.equal(term, torch.zeros_like(term))
        with torch.no_grad():
            out = _perturb(enc)(x, mask, queries, q)[0]
        assert torch.isfinite(out).all() and float(out.abs().max()) > 0.0


# ------------------------------------------------------------------------------------------------------- boundedness
@pytest.mark.parametrize("kind", KINDS)
def test_term_is_bounded_by_out_bound_and_unbounded_with_inf(kind):
    x, mask, queries, q = _inputs(b=16)
    for bound in (0.05, 0.5):
        enc = _perturb(_enc(kind, out_bound=bound, shape_dim=6, shape_bound=0.25), std=30.0)
        with torch.no_grad():
            term, shape = enc(x, mask, queries, q)
        b32 = float(torch.tensor(bound))                                  # the bound as the float32 the term is in
        assert float(term.abs().max()) <= b32 and float(term.abs().max()) > 0.9 * bound       # saturates, never exceeds
        assert float(shape.abs().max()) <= 0.25 and float(shape.abs().max()) > 0.2
    free = _perturb(_enc(kind, out_bound=INF, shape_dim=6, shape_bound=INF), std=30.0)
    with torch.no_grad():
        term, shape = free(x, mask, queries, q)
        z = free.encode(x, mask, q)
        raw = torch.einsum("bw,wm,bqm->bq", z, free.scale_w, termstruct_basis(queries))
    assert torch.isfinite(term).all() and float(term.abs().max()) > 5.0 and float(shape.abs().max()) > 5.0
    assert torch.equal(term, raw)                                                              # inf = the raw projection
    b = torch.tensor([-3.0, 0.0, 2.0])
    assert torch.equal(bounded(b, INF), b) and float(bounded(b, 0.5).abs().max()) < 0.5 and float(bounded(b, 0.5)[1]) == 0.0
    with pytest.raises(ValueError):
        _enc(kind, out_bound=0.0)


# ------------------------------------------------------------------------------------------------------- causality
@pytest.mark.parametrize("kind,size", SIZES)
def test_masked_positions_and_bars_before_the_window_never_enter(kind, size):
    enc = _perturb(_enc(kind, size, shape_dim=4))
    g = torch.Generator().manual_seed(7)
    series = torch.randn(5, 60, F_, generator=g)                  # a longer history; the window = its last 24 bars
    smask = torch.rand(5, 60, generator=g) < 0.8
    smask[:, -1] = True
    _, _, queries, q = _inputs(b=5)
    with torch.no_grad():
        ref_t, ref_s = enc(series[:, -24:], smask[:, -24:], queries, q)
        changed = series.clone()
        changed[:, :36] = torch.randn(5, 36, F_, generator=g) * 50.0                       # bars outside the window
        changed[:, 36:][~smask[:, 36:]] = 1e6                                               # masked bars inside it
        t, s = enc(changed[:, -24:], smask[:, -24:], queries, q)
        assert torch.equal(t, ref_t) and torch.equal(s, ref_s)
        moved = series.clone()
        moved[:, -1, 0] += 1.0                                                              # an observed bar does matter
        assert not torch.equal(enc(moved[:, -24:], smask[:, -24:], queries, q)[0], ref_t)
        assert float(ref_t.abs().max()) > 0.0


def test_tcn_reads_exactly_its_receptive_field():
    enc = _perturb(ScaleEncoder(F_, 0, kind="tcn", width=8, depth=2, kernel=2, dilations=(1, 2)).eval())
    assert enc.receptive_field == 1 + 2 * (2 - 1) * (1 + 2) == 7
    assert enc.covers(7) and not enc.covers(8)
    length = 20
    x, _, queries, _ = _inputs(b=4, length=length)
    mask = torch.ones(4, length, dtype=torch.bool)
    with torch.no_grad():
        ref = enc(x, mask, queries)[0]
        early = x.clone()
        early[:, :length - 7] = torch.randn(4, length - 7, F_, generator=torch.Generator().manual_seed(2)) * 20.0
        assert torch.equal(enc(early, mask, queries)[0], ref)             # earlier than the receptive field: bit-equal
        edge = x.clone()
        edge[:, length - 7, :] += 1.0                                     # the oldest bar inside the receptive field
        assert not torch.equal(enc(edge, mask, queries)[0], ref)
    for kind in ("summary", "gru", "transformer"):
        e = _enc(kind)
        assert e.receptive_field is None and e.covers(10 ** 6)            # the whole window, whatever its length


@pytest.mark.parametrize("kind,size", SIZES)
def test_a_window_extended_to_the_left_by_unobserved_bars_gives_the_same_state(kind, size):
    """No parameter and no code path depends on the window length: padding = masked bars = nothing."""
    enc = _perturb(_enc(kind, size))
    x, mask, queries, q = _inputs(b=5, length=14)
    pad = 50
    xl = torch.cat([torch.randn(5, pad, F_, generator=torch.Generator().manual_seed(9)) * 10.0, x], dim=1)
    ml = torch.cat([torch.zeros(5, pad, dtype=torch.bool), mask], dim=1)
    with torch.no_grad():
        a, b = enc(x, mask, queries, q)[0], enc(xl, ml, queries, q)[0]
    assert float(a.abs().max()) > 1e-3
    torch.testing.assert_close(b, a, rtol=0.0, atol=2e-6)


# ------------------------------------------------------------------------------------------------------- variable L
@pytest.mark.parametrize("kind,size", SIZES)
@pytest.mark.parametrize("length", [1, 7, 64, 513])
def test_any_window_length_is_finite_and_a_row_without_observed_bars_is_exactly_zero(kind, size, length):
    enc = _perturb(_enc(kind, size, shape_dim=5, out_bound=INF, shape_bound=INF))
    x, mask, queries, q = _inputs(b=4, length=length, p_obs=0.6)
    mask[2] = False                                                       # no observed bar at all
    mask[3] = False
    mask[3, 0] = True                                                     # a single, oldest bar
    x[2] = float("nan")                                                   # whatever sits there must not be read
    with torch.no_grad():
        term, shape = enc(x, mask, queries, q)
    assert term.shape == (4, 3) and torch.isfinite(term).all() and torch.isfinite(shape).all()
    assert torch.equal(term[2], torch.zeros(3)) and torch.equal(shape[2], torch.zeros(5))
    assert float(term[0].abs().max()) > 0.0 and float(term[3].abs().max()) > 0.0
    if length <= 64:                                                      # gradients stay finite with the masked row
        enc.train()
        term, shape = enc(torch.nan_to_num(x), mask, queries, q)
        (term.sum() + shape.sum()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters())


# ------------------------------------------------------------------------------------------------------- batch rows
@pytest.mark.parametrize("kind,size", SIZES)
def test_batch_rows_are_independent_permutation_and_subset(kind, size):
    enc = _perturb(_enc(kind, size, shape_dim=3))
    x, mask, queries, q = _inputs(b=9, length=20)
    perm = torch.randperm(9, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        t, s = enc(x, mask, queries, q)
        tp, sp = enc(x[perm], mask[perm], queries[perm], q[perm])
        t1, _ = enc(x[4:5], mask[4:5], queries[4:5], q[4:5])
    torch.testing.assert_close(tp, t[perm], rtol=0.0, atol=1e-6)
    torch.testing.assert_close(sp, s[perm], rtol=0.0, atol=1e-6)
    torch.testing.assert_close(t1, t[4:5], rtol=0.0, atol=1e-6)


# ------------------------------------------------------------------------------------------------------- capacity ladder
# (arguments -> parameters), n_features = 9, n_q = 5, augment on, no shape output; each kind from ~1e3 to > 1e6
LADDER = {
    "summary": [dict(width=8, depth=1), dict(width=32, depth=1), dict(width=64, depth=2), dict(width=128, depth=4),
                dict(width=256, depth=12), dict(width=512, depth=4)],
    "tcn": [dict(width=4, depth=1, dilations=(1, 2, 4)), dict(width=16, depth=1), dict(width=32, depth=2),
            dict(width=64, depth=2), dict(width=128, depth=4), dict(width=256, depth=4)],
    "gru": [dict(width=8, depth=1), dict(width=32, depth=1), dict(width=64, depth=2), dict(width=128, depth=2),
            dict(width=256, depth=3), dict(width=512, depth=2)],
    "transformer": [dict(width=8, depth=1, heads=2, latents=4), dict(width=32, depth=1), dict(width=64, depth=2),
                    dict(width=128, depth=2, ff_mult=4), dict(width=192, depth=2, ff_mult=4, heads=8),
                    dict(width=256, depth=4, ff_mult=4, heads=8, latents=16)],
}
BIG = {"summary": dict(width=256, depth=12), "tcn": dict(width=128, depth=4), "gru": dict(width=256, depth=3),
       "transformer": dict(width=192, depth=2, ff_mult=4, heads=8)}

LADDER["moderntcn"] = LADDER["tcn"]


@pytest.mark.parametrize("kind", KINDS)
def test_parameter_count_ladder_closed_form_equals_the_built_module(kind):
    counts = []
    for kw in LADDER[kind]:
        n = ScaleEncoder.param_count(F_, NQ, kind=kind, **kw)
        enc = ScaleEncoder(F_, NQ, kind=kind, **kw)
        assert enc.n_params() == n == sum(p.numel() for p in enc.parameters()), (kind, kw)
        counts.append(n)
        del enc
    assert counts == sorted(counts) and len(set(counts)) == len(counts)
    assert counts[0] < 1_500 and counts[-1] > 1_000_000 and counts[-1] / counts[0] > 500
    # the options that add parameters are counted too; the ones that hold none are ignored
    base = dict(LADDER[kind][1])
    n0 = ScaleEncoder.param_count(F_, NQ, kind=kind, **base)
    w = base["width"]
    assert ScaleEncoder.param_count(F_, NQ, kind=kind, shape_dim=12, **base) == n0 + 12 * w
    assert ScaleEncoder(F_, NQ, kind=kind, shape_dim=12, **base).n_params() == n0 + 12 * w
    assert ScaleEncoder.param_count(F_, 0, kind=kind, **base) == n0 - NQ * w
    assert ScaleEncoder(F_, 0, kind=kind, augment=False, **base).n_params() == n0 - NQ * w - 2 * w
    assert ScaleEncoder.param_count(F_, NQ, kind=kind, out_bound=INF, dropout=0.3, seed=9, **base) == n0


def test_width_and_depth_have_no_ceiling_in_the_count():
    # nothing is built here: the closed form for sizes far beyond the tested modules (10^8 .. 10^9 parameters)
    assert ScaleEncoder.param_count(F_, NQ, kind="tcn", width=2048, depth=8) > 5 * 10 ** 8
    assert ScaleEncoder.param_count(F_, NQ, kind="transformer", width=4096, depth=12, ff_mult=4, heads=16) > 3 * 10 ** 9
    assert ScaleEncoder.param_count(F_, NQ, kind="gru", width=4096, depth=4) > 4 * 10 ** 8
    assert ScaleEncoder.param_count(F_, NQ, kind="summary", width=4096, depth=16) > 3 * 10 ** 8


# ------------------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("kind,size", SIZES)
def test_gradient_reaches_every_parameter_once_the_zero_layer_is_perturbed(kind, size):
    enc = _enc(kind, size, shape_dim=6).train()
    x, mask, queries, q = _inputs(b=8, length=20)
    term, shape = enc(x, mask, queries, q)
    (term.sum() + shape.sum()).backward()
    got = {n for n, p in enc.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0.0}
    assert got == {"scale_w", "shape_w"}                 # at the zero start only the output projections move
    enc.zero_grad()
    _perturb(enc)
    term, shape = enc(x, mask, queries, q)
    ((term ** 2).sum() + (shape ** 2).sum()).backward()
    dead = [n for n, p in enc.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead


# ------------------------------------------------------------------------------------------------------- initialisation
@pytest.mark.parametrize("kind", KINDS)
def test_building_does_not_touch_the_global_random_stream_and_depends_on_the_seed_only(kind):
    torch.manual_seed(123)
    want = torch.rand(4)
    torch.manual_seed(123)
    a = _enc(kind, "deep", seed=5)
    assert torch.equal(torch.rand(4), want)              # the next global draw is the one a network without it gets
    torch.manual_seed(999)
    torch.rand(17)
    b = _enc(kind, "deep", seed=5)
    c = _enc(kind, "deep", seed=6)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)
    assert float(a.scale_w.detach().abs().max()) == 0.0
    # another module built before / after the encoder gets the same initial values
    torch.manual_seed(7)
    lin0 = nn.Linear(5, 5)
    torch.manual_seed(7)
    _enc(kind, "deep")
    lin1 = nn.Linear(5, 5)
    assert torch.equal(lin0.weight, lin1.weight) and torch.equal(lin0.bias, lin1.bias)


# ------------------------------------------------------------------------------------------------------- regularisation
@pytest.mark.parametrize("kind", KINDS)
def test_parameter_groups_partition_the_parameters(kind):
    enc = _enc(kind, "deep", shape_dim=4)
    dec, nod = enc.decay_params(), enc.no_decay_params()
    ids = [id(p) for p in dec + nod]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in enc.parameters()}
    assert all(p.dim() >= 2 for p in dec) and any(p is enc.scale_w for p in dec) and any(p is enc.shape_w for p in dec)
    names = {id(p): n for n, p in enc.named_parameters()}
    assert all(p.dim() == 1 or names[id(p)] == "trunk.latents" for p in nod)
    groups = enc.param_groups(0.01, lr=1e-3)
    opt = torch.optim.AdamW(groups)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0] and all(g["lr"] == 1e-3 for g in opt.param_groups)


@pytest.mark.parametrize("kind", KINDS)
def test_dropout_and_stochastic_depth_act_in_training_only(kind):
    x, mask, queries, q = _inputs(b=32, length=16)
    for kw in (dict(dropout=0.5), dict(drop_path=0.5)):
        enc = _perturb(_enc(kind, "deep", **kw))
        with torch.no_grad():
            e1, e2 = enc(x, mask, queries, q)[0], enc(x, mask, queries, q)[0]
            assert torch.equal(e1, e2)                                    # eval: deterministic, no draw
            enc.train()
            torch.manual_seed(1)
            t1 = enc(x, mask, queries, q)[0]
            torch.manual_seed(2)
            t2 = enc(x, mask, queries, q)[0]
            assert not torch.equal(t1, t2) and torch.isfinite(t1).all()
            torch.manual_seed(1)
            assert torch.equal(enc(x, mask, queries, q)[0], t1)           # reproducible from the global seed
    off = _perturb(_enc(kind, "deep")).train()                            # hooks at 0: training == eval
    with torch.no_grad():
        a = off(x, mask, queries, q)[0]
        assert torch.equal(off.eval()(x, mask, queries, q)[0], a)


def test_arguments_that_would_be_dropped_silently_are_refused():
    for kind in ("summary", "gru"):                       # depth 1: no residual branch for stochastic depth
        with pytest.raises(ValueError, match="drop_path"):
            ScaleEncoder(F_, 0, kind=kind, depth=1, drop_path=0.1)
        ScaleEncoder(F_, 0, kind=kind, width=8, depth=2, drop_path=0.1)
    for bad in (dict(kind="lstm"), dict(kind="transformer", width=10, heads=4), dict(width=1), dict(depth=0),
                dict(dropout=1.0), dict(kind="tcn", dilations=()), dict(kind="tcn", kernel=1), dict(pool_scales=(4, 4)),
                dict(shape_dim=-1), dict(shape_bound=0.0)):
        with pytest.raises(ValueError):
            ScaleEncoder(F_, 0, **bad)
    assert SCALE_ENCODERS == ("none",) + KINDS
    enc = _enc("summary")
    x, mask, queries, q = _inputs()
    with pytest.raises(ValueError, match="tgt_q"):
        enc(x, mask, queries)                             # built with n_q > 0
    with pytest.raises(ValueError, match="tgt_x"):
        enc(x[..., :5], mask, queries, q)


# ------------------------------------------------------------------------------------------------------- interface
@pytest.mark.parametrize("kind", KINDS)
def test_interface_batch_call_query_scalars_basis_and_separate_shape_output(kind):
    x, mask, queries, q = _inputs()
    enc = _perturb(_enc(kind, shape_dim=6))
    batch = {"tgt_x": x, "tgt_mask": mask, "queries": queries, "tgt_q": q}
    assert enc.batch_keys == ("tgt_x", "tgt_mask", "queries", "tgt_q")
    with torch.no_grad():
        t, s = enc(x, mask, queries, q)
        tb, sb = enc.forward_batch(batch)
        tp, _ = enc(x, mask, queries, q, psi=termstruct_basis(queries))
        assert torch.equal(t, tb) and torch.equal(s, sb) and torch.equal(t, tp)
        assert not t.requires_grad
        # horizon-smooth: the term is the state's projection on the 5 term-structure members
        z = enc.encode(x, mask, q)
        assert z.shape == (6, enc.width) and enc.scale_w.shape == (enc.width, TERMSTRUCT_DIM)
        want = bounded(torch.einsum("bm,bqm->bq", z @ enc.scale_w, termstruct_basis(queries)), enc.out_bound)
        torch.testing.assert_close(t, want, rtol=0.0, atol=1e-6)
        # the query scalars are an input ...
        assert not torch.equal(enc(x, mask, queries, q + 1.0)[0], t)
        # ... and the two outputs are separate projections of the state
        keep = enc.shape_w.clone()
        enc.shape_w.zero_()
        t0, s0 = enc(x, mask, queries, q)
        assert torch.equal(t0, t) and torch.equal(s0, torch.zeros_like(s0))
        enc.shape_w.copy_(keep)
        enc.scale_w.zero_()
        t1, s1 = enc(x, mask, queries, q)
        assert torch.equal(s1, s) and torch.equal(t1, torch.zeros_like(t1))
    # without the query scalars (n_q = 0) tgt_q is not read; the shape output is off by default
    plain = _perturb(_enc(kind, n_q=0))
    assert plain.batch_keys == ("tgt_x", "tgt_mask", "queries") and plain.shape_w is None
    with torch.no_grad():
        a, sh = plain(x, mask, queries)
        b, _ = plain(x, mask, queries, q * 100.0)
        c, _ = plain.forward_batch({"tgt_x": x, "tgt_mask": mask, "queries": queries})
    assert sh is None and torch.equal(a, b) and torch.equal(a, c)
    assert "scale_w" in dict(plain.named_parameters()) and "shape_w" not in dict(plain.named_parameters())
    # float inputs of another precision / an integer mask are accepted
    with torch.no_grad():
        d, _ = plain(x.double(), mask.to(torch.uint8), queries.double())
    assert d.dtype == torch.float32
    torch.testing.assert_close(d, a, rtol=0.0, atol=1e-6)


def test_age_encoding_does_not_depend_on_the_window_length():
    a, b = age_encoding(5, 8, "cpu", torch.float32), age_encoding(40, 8, "cpu", torch.float32)
    assert a.shape == (5, 8) and torch.equal(a, b[-5:])
    assert age_encoding(3, 7, "cpu", torch.float32).shape == (3, 7)


# ------------------------------------------------------------------------------------------------------- learning
# Synthetic rows: 32 bars x 9 features, all N(0, 1), except that the return column f0 of bars k-20 .. k-5 is multiplied by
# a per-row volatility exp(v), v ~ N(0, 0.7^2); bars k-4 .. k (the last bar included) carry no trace of it.  The label is
# y ~ N(0, exp(2 v)): its log-scale is the realised volatility of that hidden stretch of the window.
L_SYN, HIDDEN = 32, slice(32 - 21, 32 - 5)
STEPS, BATCH = 100, 256


def _vol_rows(n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    v = 0.7 * torch.randn(n, generator=g)
    x = torch.randn(n, L_SYN, F_, generator=g)
    x[:, HIDDEN, 0] *= torch.exp(v).unsqueeze(-1)
    y = torch.exp(v) * torch.randn(n, generator=g)
    queries = torch.tensor([[0.0, 1.0], [1.0, 5.0]]).expand(n, 2, 2).contiguous()
    return x, torch.ones(n, L_SYN, dtype=torch.bool), queries, y, v


def _nll(f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood (up to a constant) of ``y ~ N(0, exp(2 f))``; ``f [B,Q]`` or ``[B]``."""
    y = y.unsqueeze(-1) if f.dim() == 2 else y
    return (0.5 * y ** 2 * torch.exp(-2.0 * f) + f).mean()


class _Base(nn.Module):
    """The trivial base: one constant log-scale (the best constant of a calibration sample), clamp as in the model."""

    def __init__(self, c: float):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(float(c)))

    def forward(self, term=None):
        f = self.c if term is None else self.c + term
        return torch.clamp(f, -3.0, 3.0)


@pytest.fixture(scope="module")
def syn():
    xc, _, _, yc, _ = _vol_rows(4096, seed=100)
    c = 0.5 * math.log(float((yc ** 2).mean()))
    val = _vol_rows(4096, seed=200)
    with torch.no_grad():
        base = float(_nll(torch.full((4096, 2), c), val[3]))
        oracle = float(_nll(val[4].unsqueeze(-1).expand(-1, 2), val[3]))
    assert base - oracle > 0.35                          # there is something to learn (measured: 0.54)
    return {"c": c, "val": val, "base": base, "oracle": oracle}


LEARN = {"summary": dict(width=16, depth=2), "tcn": dict(width=16, depth=1, dilations=(1, 2, 4, 8)),
         "gru": dict(width=16, depth=1), "transformer": dict(width=16, depth=1, heads=2, latents=4)}
LEARN["moderntcn"] = dict(width=16, depth=2, dilations=(1, 2, 4, 8))


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_alone_on_a_frozen_base_learns_what_the_window_history_holds(kind, syn):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = nn.Module()
    model.base = _Base(syn["c"])
    model.enc = ScaleEncoder(F_, 0, kind=kind, out_bound=2.0, **LEARN[kind])
    assert model.enc.receptive_field is None or model.enc.receptive_field >= 21     # reaches bar k-20
    trainable = freeze_base(model, model.enc)
    assert not model.base.c.requires_grad and all(p.requires_grad for p in model.enc.parameters())
    assert {id(p) for p in trainable} == {id(p) for p in model.enc.parameters()}
    xv, mv, qv, yv, _ = syn["val"]
    with torch.no_grad():                                 # the start IS the base
        start = float(_nll(model.base(model.enc.eval()(xv, mv, qv)[0]), yv))
    assert start == syn["base"]
    c0 = float(model.base.c.detach())
    opt = torch.optim.AdamW(model.enc.param_groups(1e-4, lr=1e-2))
    model.enc.train()
    for step in range(STEPS):                             # fresh rows every step (no row is seen twice)
        x, m, qr, y, _ = _vol_rows(BATCH, seed=1000 + step)
        loss = _nll(model.base(model.enc(x, m, qr)[0]), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(model.base.c.detach()) == c0 and model.base.c.grad is None       # the base did not move
    model.enc.eval()
    with torch.no_grad():
        term = model.enc(xv, mv, qv)[0]
        after = float(_nll(model.base(term), yv))
    gain = syn["base"] - after
    assert float(term.abs().max()) <= 2.0
    # measured gains 0.46 .. 0.47 of the attainable 0.54 nats (oracle); the bar is far above what the last bar can give
    assert gain > 0.25, (kind, gain, syn["base"], syn["oracle"])
    assert after > syn["oracle"]
    # the learned term follows the hidden volatility
    v = syn["val"][4]
    corr = float(torch.corrcoef(torch.stack([term[:, 0], v]))[0, 1])
    assert corr > 0.8, (kind, corr)


def test_last_bar_log_linear_model_cannot_learn_the_same_target(syn):
    """The reference the encoder is compared with: the explicit skip's inputs (``last_bar_features``) with the same
    optimiser, steps and rows -- the last bar holds nothing about the hidden stretch, so the gain is ~0."""
    w = torch.zeros(F_ + 3, requires_grad=True)
    opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0.0)
    for step in range(STEPS):
        x, m, _, y, _ = _vol_rows(BATCH, seed=1000 + step)
        loss = _nll(torch.clamp(syn["c"] + last_bar_features(x, m) @ w, -3.0, 3.0), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    xv, mv, _, yv, _ = syn["val"]
    with torch.no_grad():
        after = float(_nll(torch.clamp(syn["c"] + last_bar_features(xv, mv) @ w, -3.0, 3.0), yv))
    assert abs(syn["base"] - after) < 0.02, (syn["base"], after)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rough_vol", [False, True])
def test_masked_nonfinite_bars_do_not_enter_scale_or_direction(kind, rough_vol):
    x, mask, queries, q = _inputs(b=3, length=16, n_queries=4, seed=37)
    mask[0, 2:5] = False
    mask[1] = False
    clean = torch.where(mask.unsqueeze(-1), x, 0.0).requires_grad_()
    dirty = clean.detach().clone()
    dirty[0, 2], dirty[0, 3], dirty[0, 4] = float("nan"), float("inf"), float("-inf")
    dirty[1] = float("nan")
    dirty.requires_grad_()
    enc = ScaleEncoder(F_, NQ, **SMALL[kind], kind=kind, shape_dim=12,
                       loc=True, dir_feats=True, rough_vol=rough_vol, seed=73).eval()
    _perturb(enc, std=0.2, seed=9)

    def outputs(a):
        return (*enc.forward_all(a, mask, queries, q), causal_dir_features(a, mask),
                rough_bar_features(a, mask))

    expected, actual = outputs(clean), outputs(dirty)
    for result, ref in zip(actual, expected):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, ref, rtol=0.0, atol=0.0)
    args = tuple(enc.parameters())
    reference = torch.autograd.grad(sum(t.square().mean() for t in expected), (clean, *args))
    gradients = torch.autograd.grad(sum(t.square().mean() for t in actual), (dirty, *args))
    for result, ref in zip(gradients, reference):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, ref, rtol=0.0, atol=0.0)
    assert not gradients[0][~mask].any()


@pytest.mark.parametrize("dir_feats", [False, True])
def test_directional_loc_term_zero_init_bounds_left_padding_and_param_count(dir_feats):
    x, mask, queries, q = _inputs(b=5, length=32, n_queries=4, seed=7)
    for nf in (5, 9, 12):
        xn = x[..., :min(nf, F_)] if nf <= F_ else torch.cat([x, torch.randn(5, 32, nf - F_)], dim=-1)
        df = causal_dir_features(xn, mask)
        assert df.shape == (5, DIR_FEAT_DIM)
        assert torch.equal(causal_dir_features(torch.zeros_like(xn), mask), torch.zeros(5, DIR_FEAT_DIM))
        mask0 = mask.clone()
        mask0[1] = False
        assert torch.equal(causal_dir_features(xn, mask0)[1], torch.zeros(DIR_FEAT_DIM))
    # left padding with unobserved garbage bars must leave causal_dir_features and loc_term unchanged
    pad_x = torch.cat([torch.randn(5, 16, F_) * 5.0, x], dim=1)
    pad_m = torch.cat([torch.zeros(5, 16, dtype=torch.bool), mask], dim=1)
    torch.testing.assert_close(causal_dir_features(pad_x, pad_m), causal_dir_features(x, mask), rtol=0.0, atol=1e-5)

    kw = dict(kind="summary", width=16, depth=2, shape_dim=12, loc=True, loc_bound=0.4, dir_feats=dir_feats, seed=13)
    enc = ScaleEncoder(F_, NQ, **kw).eval()
    assert enc.n_params() == ScaleEncoder.param_count(F_, NQ, **kw)
    with torch.no_grad():
        s0, sh0, l0 = enc.forward_all(x, mask, queries, q)
        assert l0 is not None and l0.shape == (5, 4) and torch.equal(l0, torch.zeros_like(l0))
        assert torch.equal(s0, torch.zeros_like(s0)) and torch.equal(sh0, torch.zeros_like(sh0))

    _perturb(enc, std=0.4, seed=9)
    mask_empty = mask.clone()
    mask_empty[2] = False
    x_junk = x.clone()
    x_junk[~mask] = 99.0
    with torch.no_grad():
        _, _, l_base = enc.forward_all(x, mask, queries, q)
        _, _, l_junk = enc.forward_all(x_junk, mask, queries, q)
        _, _, l_pad = enc.forward_all(pad_x, pad_m, queries, q)
        _, _, l_emp = enc.forward_all(x, mask_empty, queries, q)
        torch.testing.assert_close(l_base, l_junk, rtol=0.0, atol=1e-5)
        torch.testing.assert_close(l_base, l_pad, rtol=0.0, atol=1e-5)
        assert float(l_base.abs().max()) <= 0.4 + 1e-6 and float(l_base.abs().max()) > 0.01
        assert torch.equal(l_emp[2], torch.zeros_like(l_emp[2]))

    enc.train()
    _, _, l_tr = enc.forward_all(x, mask, queries, q)
    l_tr.pow(2).mean().backward()
    assert enc.loc_w.grad is not None and enc.loc_fc1.weight.grad is not None
    if dir_feats:
        assert enc.loc_dir_w.grad is not None


def test_directional_loc_learns_symmetric_upside_and_downside_trends():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    g = torch.Generator().manual_seed(42)

    def make_batch(n: int, seed_step: int):
        gg = torch.Generator().manual_seed(seed_step)
        xb = 0.5 * torch.randn(n, 32, F_, generator=gg)
        sig = 0.6 * torch.randn(n, generator=gg)
        xb[:, 10:26, 0] += sig.unsqueeze(-1)
        xb[:, 10:26, 2] += 0.8 * sig.unsqueeze(-1)
        xb[:, -1, 0] = 0.2 * torch.randn(n, generator=gg)  # last bar alone is uninformative
        yb = 1.2 * sig + 0.3 * torch.randn(n, generator=gg)
        qb = torch.tensor([[0.0, 1.0], [1.0, 5.0]]).expand(n, 2, 2).contiguous()
        return xb, torch.ones(n, 32, dtype=torch.bool), qb, yb, sig

    enc = ScaleEncoder(F_, 0, kind="summary", width=16, depth=2, loc=True, loc_bound=1.5, dir_feats=True, seed=5)
    opt = torch.optim.AdamW(enc.param_groups(1e-4, lr=1e-2))
    enc.train()
    for step in range(80):
        xb, mb, qb, yb, _ = make_batch(128, 2000 + step)
        _, _, loc = enc.forward_all(xb, mb, qb)
        loss = (loc[:, 0] - yb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    xv, mv, qv, yv, sig = make_batch(512, 9999)
    enc.eval()
    with torch.no_grad():
        _, _, pred = enc.forward_all(xv, mv, qv)
    p0 = pred[:, 0]
    corr = float(torch.corrcoef(torch.stack([p0, yv]))[0, 1])
    assert corr > 0.75, corr
    assert float(p0[sig > 0.5].mean()) > 0.4
    assert float(p0[sig < -0.5].mean()) < -0.4


def test_directional_loc_is_zero_on_zero_returns_and_preserves_multiscale_state():
    """With dir_feats=True, zero signed returns give exact zero location regardless of volatility level tgt_q,
    while non-zero returns at opposite short/long horizons still activate the full state representation."""
    x, mask, queries, q = _inputs(b=8, length=32, n_queries=4, seed=21)
    enc = _perturb(ScaleEncoder(F_, NQ, kind="summary", width=16, depth=2, loc=True, loc_bound=0.25,
                                dir_feats=True, seed=19).eval(), std=0.5, seed=31)
    x_zero_ret = x.clone()
    x_zero_ret[..., 0] = 0.0
    x_zero_ret[..., 2] = 0.0
    x_zero_ret[..., 3] = 0.0
    with torch.no_grad():
        _, _, loc_zero = enc.forward_all(x_zero_ret, mask, queries, q * 5.0)
        _, _, loc_active = enc.forward_all(x, mask, queries, q * 5.0)
    assert torch.equal(loc_zero, torch.zeros_like(loc_zero))
    assert float(loc_active.abs().max()) > 0.01
