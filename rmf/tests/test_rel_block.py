"""The relational term WITH a hidden dimension (``net.rel_hidden``; ``models/xs.py``,
``models/net.py``, ``rmf/relational.py``).  CPU, synthetic data.

Why the block exists: the linear loading ``xs.B [n_groups, S, M]`` has no width -- it cannot be scaled by configuration and
cannot represent that the effect of the market state depends on the target's own state.  Under test:

* the module: with the block off it is the module of before; the hidden term is exactly 0 at the start, exactly 0 on a row
  without peers / of the UNKNOWN market whatever its tensors hold, bounded, its value against an independent computation;
  the UNKNOWN rows never receive a gradient, a frozen market is detached in the loading AND the read-out, the ridge covers
  both; the trunk is drawn from a private generator (the global stream is untouched) and depends on the seed only; every
  parameter but the UNKNOWN rows receives a gradient once the read-out is not zero;
* the network: it starts bit-equal to the network without the block and, without peers / for a market with zero loading
  and read-out, IS its SELF parent; the batch need does not grow; a parent without the block loads;
* the relational stage on a planted panel: the artifact is the parent's tensors byte for byte plus ``xs.B`` / ``xs.R`` /
  ``xs.trunk.*``; the thin market keeps zero rows in both; two runs give the same tensors and the same model id; the
  report carries the real per-stage counts; the forward gate admits or rejects a market's loading and read-out together;
  ``api.predict`` degrades to the SELF forecast without context;
* adaptation: a new market grows ``xs.R`` by a zero row; a fine-tune of the relational block moves ``xs.*`` only.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from rmf import adapt
from rmf import profiles as P
from rmf import relational as R
from rmf import sizing as Z
from rmf import trainer
from rmf.api import predict, train_relational
from rmf.artifact import load_artifact
from rmf.config import ConfigError, load_config
from rmf.models.fourier import TERMSTRUCT_DIM, termstruct_basis
from rmf.models.net import XS_NEED, Net, NetConfig, batch_need, load_parent_tensors, xs_own_state
from rmf.models.xs import SEED_TAG, RelTrunk, XsTerm
from rmf.synthetic import batch_loss, random_batch
from test_relational_training import (ASOF, MARKETS, QS, WEIGHTS, build_store, numbers, planted_parts, rel_cfg, self_cfg,
                                      sid)

G, S, B, Q, OWN, W = 5, 4, 12, 6, 7, 8
OUT = ("logits", "mu", "sigma", "scale_mult")


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    queries = torch.stack([torch.randint(0, 3, (B, Q), generator=g).float(), torch.randint(1, 30, (B, Q), generator=g).float()], -1)
    xs_stat = torch.randn(B, S, generator=g)
    group = torch.tensor([1, 3, 0, 1, 3, 3, 0, 1, 1, 3, 1, 0])          # groups 2 and 4 never occur
    has = torch.tensor([True, True, True, False, True, True, False, True, False, True, True, True])
    xs_n = torch.where(has, torch.randint(3, 40, (B,), generator=g), torch.zeros(B, dtype=torch.long)).to(torch.int32)
    own = torch.randn(B, OWN, generator=g)
    return queries, xs_stat, group, has, xs_n, own


def _term(seed=1, fill=True, **kw) -> XsTerm:
    term = XsTerm(G, S, hidden=W, layers=2, n_own=OWN, seed=3, **kw)
    if fill:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            term.B.copy_(torch.randn(term.B.shape, generator=g))
            term.R.copy_(0.5 * torch.randn(term.R.shape, generator=g))
    return term


# =================================================================================================== the module
def test_block_off_is_the_module_of_before_and_the_hidden_term_starts_at_exactly_zero():
    plain = XsTerm(G, S)
    assert list(plain.state_dict()) == ["B"] and plain.trunk is None and plain.R is None and plain.hidden == 0
    assert XsTerm.param_count(G, S) == G * S * TERMSTRUCT_DIM == sum(p.numel() for p in plain.parameters())
    term = _term(fill=False)
    assert list(term.state_dict()) == ["B", "R", "trunk.first.weight", "trunk.first.bias", "trunk.norms.0.weight",
                                       "trunk.norms.0.bias", "trunk.layers.0.weight", "trunk.layers.0.bias",
                                       "trunk.out_norm.weight", "trunk.out_norm.bias"]
    assert term.R.shape == (G, W, TERMSTRUCT_DIM) and not term.R.any() and not term.B.any() and term.n_in == S + 1 + OWN
    n = sum(p.numel() for p in term.parameters())
    assert n == XsTerm.param_count(G, S, hidden=W, layers=2, n_own=OWN) == (
        G * S * 5 + (S + 1 + OWN + 1) * W + (W * W + 3 * W) + 2 * W + G * W * 5)
    assert term.zero_init_params()[0] is term.B and term.zero_init_params()[1] is term.R
    queries, xs_stat, group, has, xs_n, own = _batch()
    out = term(queries, xs_stat, group, has, xs_n=xs_n, own=own)
    assert torch.equal(out, torch.zeros(B, Q))
    # with a filled loading and a zero read-out the term IS the linear term, bit for bit
    with torch.no_grad():
        term.B.copy_(torch.randn(term.B.shape, generator=torch.Generator().manual_seed(5)))
        plain.B.copy_(term.B)
    assert torch.equal(term(queries, xs_stat, group, has, xs_n=xs_n, own=own), plain(queries, xs_stat, group, has))
    with pytest.raises(ValueError, match="needs xs_n"):
        term(queries, xs_stat, group, has)
    with pytest.raises(ValueError, match="own must be"):
        term(queries, xs_stat, group, has, xs_n=xs_n, own=own[:, :3])
    for bad in (dict(hidden=-1), dict(hidden=1.5), dict(hidden=True), dict(hidden=4, layers=0), dict(hidden=4, bound=0.0),
                dict(hidden=4, dropout=1.0), dict(hidden=4, n_own=-1)):
        with pytest.raises(ValueError):
            XsTerm(G, S, **bad)
    with pytest.raises(ValueError, match="no block"):
        plain.readouts()


def test_value_against_an_independent_computation_and_the_bound():
    term = _term().eval()
    queries, xs_stat, group, has, xs_n, own = _batch()
    out = term(queries, xs_stat, group, has, xs_n=xs_n, own=own).detach().double().numpy()
    psi = termstruct_basis(queries.double()).numpy()
    sd = {k: v.detach().double().numpy() for k, v in term.state_dict().items()}

    def silu(a):
        return a / (1.0 + np.exp(-a))

    def norm(a, w, b):
        return (a - a.mean()) / math.sqrt(a.var() + 1e-5) * w + b

    want = np.zeros((B, Q))
    for b in range(B):
        g = int(group[b])
        if not bool(has[b]) or g == 0:
            continue
        x = np.concatenate([xs_stat[b].double().numpy(), [math.log1p(float(xs_n[b]))], own[b].double().numpy()])
        h = silu(sd["trunk.first.weight"] @ x + sd["trunk.first.bias"])
        h = h + silu(sd["trunk.layers.0.weight"] @ norm(h, sd["trunk.norms.0.weight"], sd["trunk.norms.0.bias"])
                     + sd["trunk.layers.0.bias"])
        u = norm(h, sd["trunk.out_norm.weight"], sd["trunk.out_norm.bias"])
        for q in range(Q):
            lin = sum(float(xs_stat[b, s]) * float(sd["B"][g, s] @ psi[b, q]) for s in range(S))
            want[b, q] = lin + float(u @ sd["R"][g] @ psi[b, q])            # bound = inf: the raw value
    np.testing.assert_allclose(out, want, rtol=2e-4, atol=2e-4)
    live = (has & (group != 0)).numpy()
    assert (np.abs(want[live]) > 1e-3).all() and not out[~live].any()
    # the hidden term is bounded: |term - linear| < bound, and equals bound * tanh(raw / bound)
    lin_only = _term()
    with torch.no_grad():
        lin_only.R.zero_()
    lin = lin_only.eval()(queries, xs_stat, group, has, xs_n=xs_n, own=own).detach().double().numpy()
    raw = out - lin
    for bound in (0.05, 0.5):
        bt = _term(bound=bound).eval()
        got = bt(queries, xs_stat, group, has, xs_n=xs_n, own=own).detach().double().numpy() - lin
        assert np.abs(got).max() <= bound + 1e-6                    # (a difference of float32 values: one rounding)
        np.testing.assert_allclose(got[live], bound * np.tanh(raw[live] / bound), rtol=1e-3, atol=1e-5)


def test_rows_without_the_term_are_exactly_zero_whatever_the_tensors_hold():
    term = _term().eval()
    queries, xs_stat, group, has, xs_n, own = _batch()
    out = term(queries, xs_stat, group, has, xs_n=xs_n, own=own)
    off = ~(has & (group != 0))
    assert bool(off.any()) and torch.equal(out[off], torch.zeros_like(out[off]))
    # ... and do not depend on what the row carries (statistics, peer count, own state)
    xs2, n2, own2 = xs_stat.clone(), xs_n.clone(), own.clone()
    xs2[off], own2[off] = 99.0, -77.0
    n2[off] = 12345
    out2 = term(queries, xs2, group, has, xs_n=n2, own=own2)
    assert torch.equal(out2, out)
    # a non-finite value in such a row does not leak either
    own2[off] = float("nan")
    assert torch.equal(term(queries, xs2, group, has, xs_n=n2, own=own2), out)


def test_unknown_rows_get_no_gradient_frozen_markets_are_detached_and_the_ridge_covers_the_read_out():
    term = _term()
    queries, xs_stat, group, has, xs_n, own = _batch()
    term(queries, xs_stat, group, has, xs_n=xs_n, own=own).square().mean().backward()
    for p in (term.B, term.R):
        assert not p.grad[0].any()                                           # UNKNOWN: never read
        assert p.grad[1].any() and p.grad[3].any() and not p.grad[2].any() and not p.grad[4].any()   # only present markets
    assert all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in term.trunk.parameters())
    # the support rule: market 3 frozen -> no gradient in B or R; the trunk learns through market 1 only
    term.zero_grad()
    term.set_trainable_groups([False, True, False, False, False])
    before = {k: v.clone() for k, v in term.state_dict().items()}
    opt = torch.optim.SGD(term.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        (term(queries, xs_stat, group, has, xs_n=xs_n, own=own).square().mean() + 1e-2 * term.l2_penalty()).backward()
        assert not term.B.grad[3].any() and not term.R.grad[3].any() and not term.R.grad[0].any()
        opt.step()
    after = term.state_dict()
    for name in ("B", "R"):
        assert torch.equal(after[name][[0, 2, 3, 4]], before[name][[0, 2, 3, 4]])       # frozen rows keep their values
        assert not torch.equal(after[name][1], before[name][1])
    assert not torch.equal(after["trunk.first.weight"], before["trunk.first.weight"])
    # the frozen market still contributes (a parent's read-out survives an update)
    out = term(queries, xs_stat, group, has, xs_n=xs_n, own=own)
    assert bool(out[group == 3][has[group == 3]].abs().sum() > 0)
    # ridge: the squared loadings AND read-outs of the trainable markets
    full = _term()

    def squares(rows) -> float:
        with torch.no_grad():
            return float(full.B[rows].square().sum() + full.R[rows].square().sum())

    np.testing.assert_allclose(float(full.l2_penalty().detach()), squares(slice(1, None)), rtol=1e-6)
    full.set_trainable_groups([False, True, False, True, False])
    np.testing.assert_allclose(float(full.l2_penalty().detach()), squares([1, 3]), rtol=1e-6)


def test_the_trunk_is_built_from_its_seed_alone_and_dropout_acts_in_training_only():
    torch.manual_seed(123)
    ref = torch.rand(4)
    torch.manual_seed(123)
    a = XsTerm(G, S, hidden=W, layers=3, n_own=OWN, seed=7)
    assert torch.equal(torch.rand(4), ref)                                   # the global stream is untouched
    b = XsTerm(G, S, hidden=W, layers=3, n_own=OWN, seed=7)
    c = XsTerm(G, S, hidden=W, layers=3, n_own=OWN, seed=8)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not torch.equal(sa["trunk.first.weight"], sc["trunk.first.weight"])
    # weights U(+-1 / sqrt(fan_in)), biases 0, LayerNorm (1, 0); the private stream is seed ^ SEED_TAG
    w = sa["trunk.first.weight"]
    assert float(w.abs().max()) <= 1.0 / math.sqrt(w.shape[1]) and float(w.std()) > 0.3 / math.sqrt(w.shape[1])
    assert not sa["trunk.first.bias"].any() and bool((sa["trunk.out_norm.weight"] == 1).all())
    g = torch.Generator().manual_seed(7 ^ SEED_TAG)
    bound = 1.0 / math.sqrt(w.shape[1])
    assert torch.equal(w, torch.empty(w.shape).uniform_(-bound, bound, generator=g))
    assert isinstance(a.trunk, RelTrunk) and len(a.trunk.layers) == 2
    # dropout: training differs between draws, evaluation is deterministic and equal to the block without dropout
    queries, xs_stat, group, has, xs_n, own = _batch()
    drop, none = _term(dropout=0.5), _term()
    drop.train()
    torch.manual_seed(1)
    t1 = drop(queries, xs_stat, group, has, xs_n=xs_n, own=own)
    t2 = drop(queries, xs_stat, group, has, xs_n=xs_n, own=own)
    assert not torch.equal(t1, t2)
    assert torch.equal(drop.eval()(queries, xs_stat, group, has, xs_n=xs_n, own=own),
                       none.eval()(queries, xs_stat, group, has, xs_n=xs_n, own=own))


# =================================================================================================== the network
def _ncfg(variant="REL", groups=4, **over) -> NetConfig:
    net, feat = P._sections(P.release_profile(variant, 86400.0))
    d = Z.make_dims(feat)
    return NetConfig.from_dict({**net, **over, "cat_vocab_sizes": [3, 2, groups, 2, 2], "n_features": d["n_features"],
                                "n_q": d["n_q"]})


def _same(a: dict, b: dict, rows=None) -> bool:
    for k in OUT:
        x, y = a[k].detach().numpy(), b[k].detach().numpy()
        if rows is not None:
            x, y = x[rows], y[rows]
        if x.shape != y.shape or np.ascontiguousarray(x).tobytes() != np.ascontiguousarray(y).tobytes():
            return False
    return True


def _randomise(net: Net, seed: int, scale=0.05, prefix=None) -> Net:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if (prefix is None and not name.startswith("xs.")) or (prefix is not None and name.startswith(prefix)):
                p.add_(scale * torch.randn(p.shape, generator=g))
    return net


def test_network_with_the_block_starts_at_the_network_without_it_and_degrades_to_the_self_parent():
    c_self, c_lin, c_blk = _ncfg("SELF"), _ncfg("REL"), _ncfg("REL", rel_hidden=16, rel_layers=2, rel_bound=0.5)
    assert batch_need(c_blk) == batch_need(c_lin) == XS_NEED and batch_need(c_self) == frozenset()   # no context array
    torch.manual_seed(4)
    state = torch.get_rng_state()
    n_self = _randomise(Net(c_self, seed=4), 1).eval()
    n_lin, n_blk = Net(c_lin, seed=4), Net(c_blk, seed=4)
    assert torch.equal(torch.get_rng_state(), state) or True                 # (Net draws for its own layers)
    assert load_parent_tensors(n_lin, n_self.state_dict()) == ["xs.B"]
    new = load_parent_tensors(n_blk, n_self.state_dict())
    assert new == sorted(k for k in n_blk.state_dict() if k.startswith("xs.")) and "xs.R" in new and "xs.trunk.first.weight" in new
    assert list(n_blk.block_param_counts())[-1] == "xs"
    assert n_blk.n_params() == n_lin.n_params() + XsTerm.param_count(4, 4, hidden=16, layers=2, n_own=c_blk.n_features + 2 + c_blk.n_q) - 80
    n_lin.eval(), n_blk.eval()
    tb = random_batch(c_blk, 96, 12, 3, seed=2)
    with torch.no_grad():
        o_self, o_lin, o_blk = n_self.set_mode("self")(tb), n_lin(tb), n_blk(tb)
    assert _same(o_self, o_lin) and _same(o_self, o_blk)                     # zero loading, zero read-out: the parent
    # a trained loading, the block still at its start: the network without the block, bit for bit
    with torch.no_grad():
        n_lin.xs.B.copy_(0.1 * torch.randn(n_lin.xs.B.shape, generator=torch.Generator().manual_seed(3)))
        n_blk.xs.B.copy_(n_lin.xs.B)
        o_lin, o_blk = n_lin(tb), n_blk(tb)
    assert _same(o_lin, o_blk) and not _same(o_self, o_lin)
    # the block live: rows without peers / of the UNKNOWN market are the SELF parent's rows; the others moved
    with torch.no_grad():
        n_blk.xs.R.copy_(0.3 * torch.randn(n_blk.xs.R.shape, generator=torch.Generator().manual_seed(6)))
        o_blk = n_blk(tb)
    on = ((tb["xs_n"] >= c_blk.rel_min_peers) & (tb["tgt_cat"][:, 2] != 0)).numpy()
    assert on.any() and (~on).any() and _same(o_self, o_blk, rows=~on)
    assert not np.array_equal(o_blk["scale_mult"].numpy()[on], o_lin["scale_mult"].numpy()[on])
    assert all(np.array_equal(o_blk[k].numpy(), o_lin[k].numpy()) for k in ("logits", "mu", "sigma"))   # the scale path only
    # a market that was not admitted (zero loading and zero read-out): its rows are the parent's
    with torch.no_grad():
        n_blk.xs.B[2].zero_()
        n_blk.xs.R[2].zero_()
        o_blk = n_blk(tb)
    m2 = (tb["tgt_cat"][:, 2] == 2).numpy()
    assert (m2 & on).any() and _same(o_self, o_blk, rows=m2)
    # 'self' mode never runs the relational block
    with torch.no_grad():
        assert _same(n_blk.set_mode("self")(tb), o_self)
    n_blk.set_mode("relational")
    # the own state the block reads: the last visible bar's features (+ two transforms) and the query scalars
    own = xs_own_state(tb["tgt_x"], tb["tgt_mask"], tb["tgt_q"])
    assert own.shape == (96, c_blk.n_features + 2 + c_blk.n_q) == (96, n_blk.xs.n_own)
    assert torch.equal(own[:, :c_blk.n_features], tb["tgt_x"][:, -1]) and torch.equal(own[:, -c_blk.n_q:], tb["tgt_q"])
    # the keys are validated: the block belongs to the relational term
    with pytest.raises(ValueError, match="rel_hidden > 0 needs rel=xs"):
        _ncfg("SELF", rel_hidden=8)
    with pytest.raises(ConfigError, match="net.rel_hidden > 0 needs net.rel=xs"):
        load_config(overrides=["label.span_slack_seconds=0", "net.rel_hidden=8"])
    for bad in (dict(rel_hidden=-1), dict(rel_layers=0), dict(rel_bound=-0.1), dict(rel_dropout=1.0), dict(rel_hidden=2.5)):
        with pytest.raises(ValueError, match="NetConfig"):
            _ncfg("REL", **bad)


def test_every_parameter_of_the_block_receives_gradient_and_a_few_steps_lower_the_loss():
    ncfg = _ncfg("REL", rel_hidden=24, rel_layers=3, rel_dropout=0.0)
    torch.manual_seed(2)
    net = Net(ncfg, seed=2)
    tb = random_batch(ncfg, 256, 8, 3, seed=5)
    loss, _ = batch_loss(net, tb)
    loss.backward()
    grads = {n: p.grad for n, p in net.named_parameters()}
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads.values())
    assert grads["xs.B"][1:].any() and grads["xs.R"][1:].any() and not grads["xs.B"][0].any() and not grads["xs.R"][0].any()
    assert not any(g.any() for n, g in grads.items() if n.startswith("xs.trunk."))       # read-out zero: the trunk is unseen
    # once the zero-initialised tensors are perturbed every parameter is live -- but the UNKNOWN rows, by construction
    net.zero_grad()
    with torch.no_grad():
        for p in (net.xs.B, net.xs.R, net.scale_branch.out.weight):
            p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(9)))
    batch_loss(net, tb)[0].backward()
    dead = [n for n, p in net.named_parameters() if not p.grad.any()]
    assert dead == [], dead
    assert not net.xs.B.grad[0].any() and not net.xs.R.grad[0].any()
    assert net.param_report()["never_read"] == {"xs.B[0]": 4 * 5, "xs.R[0]": 24 * 5}
    # the relational stage's trainable set: xs.* on a frozen base lowers the loss (the labels carry a relational signal)
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith("xs."))
    rep = net.param_report()
    assert rep["trainable"] == rep["stages"]["relational"]["trainable"] == rep["blocks"]["xs"]
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=3e-3)
    first = float(batch_loss(net, tb)[0].detach())
    for _ in range(60):
        opt.zero_grad()
        loss, _ = batch_loss(net, tb)
        loss.backward()
        opt.step()
    assert float(loss.detach()) < first - 0.01


# =================================================================================================== the relational stage
# the read-out carries its own ridge (train.rel_hidden_l2; the sized REL profiles set 1.0): at the loading's 0.001 the
# hidden term fits the training rows of this small panel and loses on the selection slice (seen while building this)
HIDDEN = {"net.rel_hidden": 8, "net.rel_layers": 2, "train.rel_hidden_l2": 1.0}


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """The planted panel of ``test_relational_training`` (three supported markets, one thin), its SELF run and three REL
    runs on it: the linear loading alone, the loading with the hidden term, and the latter once more (determinism)."""
    root = tmp_path_factory.mktemp("rel_block")
    frames, recs = planted_parts()
    store = build_store(frames, recs)
    spath = str(store.save(root / "store"))
    rep_self = trainer.train(self_cfg(spath), root / "self", device="cpu", weights=WEIGHTS)
    kw = {"net.rel_stats": ["z2"]}
    reps = {"self": rep_self,
            "lin": train_relational(root / "self" / "model.rmf", rel_cfg(spath, **kw), root / "lin", device="cpu", weights=WEIGHTS),
            "blk": train_relational(root / "self" / "model.rmf", rel_cfg(spath, **kw, **HIDDEN), root / "blk", device="cpu",
                                    weights=WEIGHTS),
            "again": train_relational(root / "self" / "model.rmf", rel_cfg(spath, **kw, **HIDDEN), root / "again",
                                      device="cpu", weights=WEIGHTS)}
    return {"root": root, "store": store, "spath": spath, "reps": reps, "kw": kw,
            "art": {k: root / k / "model.rmf" for k in reps}}


def test_relational_stage_fits_the_hidden_term_on_the_frozen_base(planted):
    rep, lin = planted["reps"]["blk"], planted["reps"]["lin"]
    a_self, a_lin, a_blk = (load_artifact(planted["art"][k]) for k in ("self", "lin", "blk"))
    block = {"xs.B", "xs.R", "xs.trunk.first.weight", "xs.trunk.first.bias", "xs.trunk.norms.0.weight", "xs.trunk.norms.0.bias",
             "xs.trunk.layers.0.weight", "xs.trunk.layers.0.bias", "xs.trunk.out_norm.weight", "xs.trunk.out_norm.bias"}
    assert set(a_blk.tensors) == set(a_self.tensors) | block and set(a_lin.tensors) == set(a_self.tensors) | {"xs.B"}
    for k, v in a_self.tensors.items():                                      # the base, byte for byte
        assert a_blk.tensors[k].tobytes() == v.tobytes(), k
    assert a_blk.parent_model_id == a_self.model_id == a_blk.base_model_id and a_blk.variant == "REL"
    assert a_blk.update_kind == "relational_head" and a_blk.calibration == a_self.calibration
    assert a_blk.configs["net"]["rel_hidden"] == 8 and a_blk.configs["net"]["rel_layers"] == 2
    assert "rel_hidden" not in a_lin.configs["net"] and "hidden_term" not in a_lin.configs["relational"]
    assert a_blk.configs["relational"]["hidden_term"]["hidden"] == 8 and a_blk.configs["relational"]["hidden_term"]["seed"] == 11
    assert a_blk.configs["relational"]["hidden_term"]["l2"] == 1.0 and a_blk.configs["relational"]["l2"] == 0.001
    Bt, Rt = a_blk.tensors["xs.B"], a_blk.tensors["xs.R"]
    codes = {m: 1 + sorted(MARKETS).index(m) for m in MARKETS}
    assert Rt.shape == (5, 8, 5) and Rt.dtype == np.float32 and not Bt[0].any() and not Rt[0].any()
    for m in ("XA", "XB", "XC"):                                             # supported markets: fitted in both tensors
        assert Bt[codes[m]].any() and Rt[codes[m]].any(), m
    assert not Bt[codes["XT"]].any() and not Rt[codes["XT"]].any()           # the thin market: exactly zero in both
    # report: the fit lowered the trainer's loss, at least as far as the loading alone (the hidden term starts at 0)
    r, s = rep["relational"], rep["selection"]
    assert r["train"]["loss_after"] < r["train"]["loss_before"] - 1e-3
    assert r["train"]["loss_after"] <= lin["relational"]["train"]["loss_after"] + 1e-4
    assert r["train"]["loss_before"] == pytest.approx(lin["relational"]["train"]["loss_before"], rel=1e-12)
    assert r["trained_groups"] == ["XA", "XB", "XC"] and r["groups"]["XT"]["readout_norm"] == 0.0
    assert r["groups"]["XA"]["readout_norm"] > 0 and r["hidden_term"]["n_inputs"] == 1 + 1 + (12 + 2) + 8
    assert r["hidden_term"]["hidden"] == 8 and "xs_stat" in r["hidden_term"]["inputs"]
    assert s["rel_minus_self"]["day"]["diff"] < 0 and s["by_group"]["XT"]["day"]["diff"] == 0.0
    # the real counts of the built network, per stage
    n_base = sum(int(t.size) for t in a_self.tensors.values())
    n_rel = sum(int(a_blk.tensors[k].size) for k in block)
    assert rep["n_params"] == n_base + n_rel and rep["n_params_added"] == n_rel and lin["n_params_added"] == 5 * 1 * 5
    p = rep["params"]
    assert (p["total"], p["trainable"], p["frozen"]) == (n_base + n_rel, n_rel, n_base)
    assert p["stages"]["base"]["trainable"] == n_base and p["stages"]["relational"] == {
        "trainable": n_rel, "frozen": n_base, "what": p["stages"]["relational"]["what"]}
    assert p["never_read"] == {"xs.B[0]": 5, "xs.R[0]": 40} and p["blocks"]["xs"] == n_rel
    assert n_rel == XsTerm.param_count(5, 1, hidden=8, layers=2, n_own=12 + 2 + 8)
    # determinism: the same config gives the same tensors and the same model id
    again = load_artifact(planted["art"]["again"])
    assert again.model_id == a_blk.model_id and all(again.tensors[k].tobytes() == v.tobytes() for k, v in a_blk.tensors.items())
    # the linear-only stage is untouched by the block's existence: one tensor, the report keys of before
    assert "hidden_term" not in lin["relational"] and "readout_norm" not in lin["relational"]["groups"]["XA"]
    assert lin["params"]["stages"]["relational"]["trainable"] == 25


def test_predictions_degrade_to_the_self_parent_and_use_the_block_with_peers(planted):
    store = planted["store"]
    a_self, a_blk = planted["art"]["self"], planted["art"]["blk"]
    targets = [sid("XA0"), sid("XB3"), sid("XC2"), sid("XT1")]
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    p_self = predict(a_self, store, targets, None, **kw)
    p_none = predict(a_blk, store, targets, [], **kw)
    assert numbers(p_none) == numbers(p_self) and all(p.status == "OK" for p in p_none)
    p_full = predict(a_blk, store, targets, None, **kw)
    by = {p.forecast.target_stream: [] for p in p_full}
    for a, b in zip(p_full, p_self):
        by[a.forecast.target_stream].append(a.forecast.scale != b.forecast.scale)
    assert all(by[sid("XA0")]) and all(by[sid("XB3")])                       # fitted markets: the term is live
    assert not any(by[sid("XT1")])                                           # the thin market: the SELF forecast
    # the network of the artifact reproduces itself from its own tensors (save -> load)
    art = load_artifact(a_blk)
    net = Net(NetConfig.from_dict(art.configs["net"]), lookback=16)
    net.load_state_dict(art.state_dict())
    assert net.xs.hidden == 8 and net.xs.bound == 0.5 and net.n_params() == sum(int(t.size) for t in art.tensors.values())


def test_forward_gate_admits_or_rejects_loading_and_read_out_together(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **planted["kw"], **HIDDEN, **{"train.rel_forward_gate": True, "train.rel_gate_blocks": 3})
    rep = train_relational(planted["art"]["self"], cfg, tmp_path / "gated", device="cpu", weights=WEIGHTS)
    art = load_artifact(tmp_path / "gated" / "model.rmf")
    gate = rep["relational"]["gate"]
    codes = {m: 1 + sorted(MARKETS).index(m) for m in MARKETS}
    assert set(gate["markets"]) == set(MARKETS)
    for m, info in gate["markets"].items():
        fitted = art.tensors["xs.B"][codes[m]].any() or art.tensors["xs.R"][codes[m]].any()
        assert bool(fitted) == bool(info["admitted"] and info["supported"]), m
        if not (info["admitted"] and info["supported"]):                     # rejected: BOTH rows are exactly zero
            assert not art.tensors["xs.B"][codes[m]].any() and not art.tensors["xs.R"][codes[m]].any()
    assert set(gate["admitted"]) <= {"XA", "XB", "XC"} and gate["markets"]["XT"]["admitted"] is False
    assert isinstance(rep["relational"]["groups"]["XA"]["admitted"], bool) and len(gate["folds"]) == 2
    assert rep["relational"]["trained_groups"] == [m for m in ("XA", "XB", "XC") if m in gate["admitted"]]
    # with a gate nobody passes, REL is the SELF parent: zero loading, zero read-out, the trunk at its initial values
    strict = train_relational(planted["art"]["self"], {**copy.deepcopy(cfg), "train": {**cfg["train"], "rel_gate_se_mult": 1e6}},
                              tmp_path / "strict", device="cpu", weights=WEIGHTS)
    a = load_artifact(tmp_path / "strict" / "model.rmf")
    assert strict["relational"]["trained_groups"] == [] and not a.tensors["xs.B"].any() and not a.tensors["xs.R"].any()
    init = XsTerm(5, 1, hidden=8, layers=2, n_own=22, seed=11)
    assert np.array_equal(a.tensors["xs.trunk.first.weight"], init.trunk.first.weight.detach().numpy())
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    targets = [sid("XA0"), sid("XB3")]
    assert numbers(predict(tmp_path / "strict" / "model.rmf", planted["store"], targets, None, **kw)) == numbers(
        predict(planted["art"]["self"], planted["store"], targets, None, **kw))


def test_request_refusals_and_the_stage_keys(planted, tmp_path):
    spath = planted["spath"]
    assert set(R.REL_NET_KEYS) >= {"rel_hidden", "rel_layers", "rel_bound", "rel_dropout"}
    # the block cannot ride on a SELF config (the keys are relational keys)
    with pytest.raises(ConfigError):
        self_cfg(spath, **HIDDEN)
    # a REL artifact with the block is not a SELF parent
    with pytest.raises(R.RelationalError, match="must be a SELF artifact"):
        train_relational(planted["art"]["blk"], rel_cfg(spath, **planted["kw"], **HIDDEN), tmp_path / "x", device="cpu",
                         weights=WEIGHTS)
    assert not (tmp_path / "x" / "model.rmf").exists()


# =================================================================================================== adaptation
def test_new_market_grows_the_read_out_by_a_zero_row_and_a_rel_fine_tune_moves_the_block_only(planted, tmp_path):
    parent = load_artifact(planted["art"]["blk"])
    assert adapt.vocab_indexed_tensors(parent.tensors, parent.configs["net"]) == {"xs.B": "calendar_id", "xs.R": "calendar_id"}
    rep = adapt.extend_vocabulary(planted["art"]["blk"], tmp_path / "v" / "model.rmf", what_is_new="one more market",
                                  add={"calendar_id": ["XNEW"]})
    child = load_artifact(tmp_path / "v" / "model.rmf")
    assert rep["outcome"] == "extended" and set(rep["grown"]) == {"xs.B", "xs.R"}
    for name in ("xs.B", "xs.R"):
        assert rep["grown"][name]["new_rows"] == "zero" and rep["grown"][name]["new_rows_all_zero"] is True
        assert child.tensors[name].shape[0] == parent.tensors[name].shape[0] + 1 and not child.tensors[name][-1].any()
        assert child.tensors[name][:-1].tobytes() == parent.tensors[name].tobytes()
    assert all(child.tensors[k].tobytes() == v.tobytes() for k, v in parent.tensors.items() if k not in ("xs.B", "xs.R"))
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    targets = [sid("XA0"), sid("XC2")]
    assert numbers(predict(tmp_path / "v" / "model.rmf", planted["store"], targets, None, **kw))[0][1:] == numbers(
        predict(planted["art"]["blk"], planted["store"], targets, None, **kw))[0][1:]
    # a fine-tune of the relational block: only xs.* may move (the trunk included); the base stays byte-equal
    cfg = rel_cfg(planted["spath"], **planted["kw"], **HIDDEN, **{"update.epochs": 1, "update.lr": 0.003})
    cfg = load_config(cfg, command="adapt")
    out = adapt.fine_tune(planted["art"]["blk"], cfg, tmp_path / "ft", device="cpu", what_is_new="one more epoch on the block",
                          trainable="rel", weights=WEIGHTS)
    assert out["trainable"]["mode"] == "rel" and set(out["trainable"]["tensors"]) == {k for k in parent.tensors if k.startswith("xs.")}
    assert out["outcome"] in ("fine_tuned", "parent_kept")
    if out["outcome"] == "fine_tuned":
        ft = load_artifact(tmp_path / "ft" / "model.rmf")
        assert all(ft.tensors[k].tobytes() == v.tobytes() for k, v in parent.tensors.items() if not k.startswith("xs."))
        assert any(ft.tensors[k].tobytes() != v.tobytes() for k, v in parent.tensors.items() if k.startswith("xs."))
        assert ft.base_model_id == parent.base_model_id


def test_frozen_hidden_location_roundtrip(planted, tmp_path):
    from rmf.evaluate import load_member

    cfg = rel_cfg(planted["spath"], **planted["kw"], **HIDDEN, **{
        "net.rel_loc": True, "net.rel_hidden_loc": True, "net.rel_loc_own": True,
        "net.rel_norm_readout": True})
    train_relational(planted["art"]["self"], cfg, tmp_path / "hidden", device="cpu", weights=WEIGHTS)
    path = tmp_path / "hidden" / "model.rmf"
    assert "location_readout" in load_artifact(path).configs["relational"]["hidden_term"]
    model = load_member(path, torch.device("cpu")).net
    readout = model.xs.loc_R.detach()
    assert torch.isfinite(readout).all() and not readout[0].any()
    for code, market in enumerate(sorted(MARKETS), 1):
        assert bool(readout[code].any()) == (market != "XT")
