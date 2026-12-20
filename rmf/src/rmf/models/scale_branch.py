"""Family D scale branch: a small MLP that corrects the sqrt(h) volatility scale.

    scale_D = scale * scale_mult,   scale_mult = exp(clip(f_sigma, -net.sigma_term_clip, +net.sigma_term_clip))

``scale = vol_k * sqrt(h)`` (the batch's ``scale``; ``vol_k`` is the configured volatility estimator).  Inputs per (sample,
query):

* the target's multi-scale log-variance ratios: ``tgt_x[:, -1, 9:12]`` (f9..f11 of the target's last bar) when the feature
  matrices carry the extra scale features (``net.n_features == 12``), else the single ``tgt_scale_state`` (the latest 5/20
  log-variance ratio);
* the target's query scalars ``tgt_q``;
* Fourier features of ``log h`` and ``log(1 + d)`` (the head's helper, ``models/fourier.py``; L18 below replaces them);
* relational / placebo / pooled modes: the pooled context scale state ``m_sigma`` = mean over the valid contexts of
  ``ctx_scale_state`` (their latest 5/20 log-variance ratio) and the target-minus-context difference
  ``tgt_scale_state - m_sigma`` (0 when no context is valid); ``self`` mode: both are exactly 0 and no context tensor is read.

MLP ``net.scale_layers`` x ``net.scale_hidden`` SiLU (defaults 2 x 32), last layer zero-initialised, so ``f_sigma == 0`` and
``scale_mult == 1`` exactly at initialisation (the sqrt(h) law).

Optional inputs / paths (each off by default and then absent; so the default branch is the pilot's):
* L2  ``net.scale_har_skip``: ``f_sigma += w^T ratios`` (linear skip on the log-variance ratios, ``w`` zero-initialised);
* L3b ``net.scale_pool_stats``: masked order statistics (median / p90 / max) of the valid contexts' scale state, appended
  after ``diff``; exactly 0 in ``self`` mode and for rows without a valid context;
* L11 ``net.cross_channel``: the cross channel's shock summaries (``cross_channel.N_SCALE_FEATS`` columns, appended last);
  exactly 0 in ``self`` mode.
* L17 ``net.scale_skip="termstruct"``: an explicit, horizon-aware log-linear skip added to ``f_sigma`` before the clamp,

      f_sigma[b, q] += sum_j sum_m x[b, j] * W[j, m] * psi_m(d_q, h_q)        (einsum "bj,jm,bqm->bq")

  ``x [B, J]`` = :func:`last_bar_features` (an intercept and the features of the target's LAST visible bar; nothing else is
  read, so the path is the same in every mode), ``psi [B, Q, M]`` = ``fourier.termstruct_basis`` (smooth in ``(d, h)``),
  ``W [J, M]`` (``skip_w``) the only new parameters, zero-initialised.  Unlike L2 (one value for every query) the
  coefficient of each feature is a smooth function of the delay and the horizon.
* L28 ``net.scale_skip="termstruct_q"`` (a linear log-variance (HAR-type) baseline beat the
  network): the same skip, whose ``x`` is ``last_bar_features`` followed by the target's query scalars ``tgt_q`` (base 5,
  seasonality, L24 calendar HAR, L26 RV columns when configured) -- an explicit horizon-smooth log-linear scale model over
  everything the MLP reads about the target, with the MLP as the residual.  ``W`` zero-initialised.
* L30 ``net.scale_class=true`` (the daily model's loss is concentrated in the minority
  class (crypto), and nothing in the scale path saw the asset class): ``f_sigma[b, q] += psi(d_q, h_q) . class_w[c_b]``
  with ``c_b`` = the target's asset-class code (``tgt_cat[:, 0]``) and ``class_w [V_class, M]`` zero-initialised -- one
  horizon-smooth log-scale offset per class, before the clamp, in every mode (target only).
* L18 ``net.query_basis="termstruct"``: the MLP reads ``fourier.termstruct_basis`` (5 columns) instead of the 18 Fourier
  columns.
* L20 ``net.scale_mlp=false`` (needs L17): the branch has NO MLP (no ``mlp.*`` / ``out.*`` tensors); ``f_sigma`` is the L17
  skip term alone (plus the L2 skip if that is on), then the same clamp.  ``skip_w`` is zero-initialised, so
  ``scale_mult == 1`` exactly at the start.  Nothing reads the MLP-only inputs then (``tgt_q``, ``m_sigma`` / ``diff``, the
  query-basis columns; ``ratios`` only through L2); the optional MLP inputs L3b / L11 are refused with it by
  ``NetConfig.validate`` rather than dropped.
* L29 ``feature.slot_season`` (``NetConfig.slot_season``, set from the prepared data;, review 3 M2:
  Andersen-Bollerslev intraday periodicity): the batch key ``tgt_slot_g [B, Q]`` = ``log G(k; d, h)`` (the seasonal factor
  of the label window from the target's slot state at its last bar, ``features.slot_season_log_g``) enters as

      f_sigma[b, q] += sum_m slot_w[m] * psi_m(d_q, h_q) * tgt_slot_g[b, q]        (psi = fourier.termstruct_basis)

  before the clamp, with or without the MLP, in every mode (target only).  ``slot_w [M]`` is zero-initialised (no random
  draw), so the branch starts exactly at the branch without the element.
* Terms computed OUTSIDE the branch and handed to :meth:`ScaleBranch.forward` (LATVORA-1; L33 / L34), added last
  and before the clamp at both clamp sites (:func:`add_external_terms`):
  ``enc_term [B,Q]`` -- the scale encoder's bounded term (``models/scale_encoder.py``, ``net.scale_encoder``), added as it is;
  ``xs_term [B,Q]`` with ``xs_on [B]`` -- the relational term (``models/xs.py``, ``net.rel="xs"``), added ONLY on the rows
  with ``xs_on``: a row without the term (fewer than ``net.rel_min_peers`` peers, UNKNOWN market) is not touched by an
  addition at all, so its ``f_sigma`` keeps the bits of the network without the block (also a ``-0.0``).
* L37 (both off by default, and then the MLP is the one expression of before):
  ``net.scale_dropout`` -- dropout of the MLP's hidden activations (after every SiLU; training only; no module is added, so
  the tensor names do not depend on it).  ``net.scale_hidden_splits = [w1 < w2 < ...]`` -- the hidden units are evaluated in
  the blocks ``[0, w1), [w1, w2), ..., [w_last, hidden)``: the first layer gives every block its own product, a later layer
  gives block ``i`` the sum, in block order, of one product per input block (the bias in the first), and the output layer
  adds one product per block in block order (:meth:`ScaleBranch.mlp_output`).  The function is the MLP's; what the key
  fixes is the ORDER of the floating-point sums, so that the units below a split are computed by exactly the operations
  of the narrower network they came from.  That is what makes a widened MLP start bit-equal to its parent
  (``rmf.update``: ``update.grow`` with ``net.scale_hidden`` raised and the parent's width listed here; the new units'
  outgoing weights start at zero): a single product over the wider layer sums the same numbers in an order that depends
  on the layer's size, and differs from the parent in the last bit for some batch shapes (measured).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .path_signatures import LOGSIG_WIDTH
from ..features import F_ALL, F_EXTRA, FEATURE_NAMES_ALL
from .fourier import (TERMSTRUCT_DIM, basis_settings, query_basis, query_basis_dim, termstruct_basis,  # noqa: F401
                      termstruct_dim)

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

SCALE_HIDDEN = 32            # defaults of net.scale_hidden / net.scale_layers
SCALE_LAYERS = 2
POOL_STATS = ("mean", "median", "p90", "max")
_ORDER_STATS = frozenset(("median", "p90", "max"))
_TAIL_DENOMINATOR = {"median": 2, "p90": 10}
SCALE_SKIPS = ("none", "termstruct", "termstruct_q")   # L28 "termstruct_q": + the target query scalars
RET_COL = 0                  # f0 ``ret``: the standardised close-to-close return (features.FEATURE_NAMES)
SKIP_TRANSFORMS = ("abs_ret", "neg_ret")     # |f0| (magnitude) and max(-f0, 0) (asymmetry: the size of a down move)


def skip_feature_names(n_features: int) -> tuple[str, ...]:
    """Names of the columns of :func:`last_bar_features` for feature matrices of width ``n_features``:
    ``("one", f0 .. f{F-1} by name, "abs_ret", "neg_ret")`` -- J = F + 3 (12 for F = 9, 15 for F = 12)."""
    n = int(n_features)
    if n < 1 or n > len(FEATURE_NAMES_ALL):
        raise ValueError(f"n_features must be in [1, {len(FEATURE_NAMES_ALL)}], got {n}")
    return ("one",) + tuple(FEATURE_NAMES_ALL[:n]) + SKIP_TRANSFORMS


def last_bar_features(tgt_x: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
    """L17 input ``x [B, J]`` from ``tgt_x [B,L,F]`` / ``tgt_mask [B,L]``; reads ONLY ``tgt_x[:, -1]`` and ``tgt_mask[:, -1]``.

    Columns (``skip_feature_names``): the intercept 1; the per-bar features of the target's last visible bar as they are
    (f0 ret, f1 range, f2 body, f3 gap, f4 relvol, f5 vol_present, f6 ohlc_present, f7 gap_obs, f8 vol_ratio and, with
    ``feature.extra_scale_features``, f9 vr_fast_mid, f10 vr_mid_slow, f11 gk_ratio); ``abs_ret = |f0|``;
    ``neg_ret = max(-f0, 0)``.  f1 ``range = log(H/L) / vol`` is >= 0 by construction (``bars.validate_bars`` enforces
    H >= max(O, C) >= min(O, C) >= L), so it already is the range magnitude and no absolute value of it is added (it
    would duplicate the column).  A row whose last bar is not observed gets 0 in every column but the intercept."""
    obs_last = tgt_mask[:, -1].bool().unsqueeze(-1)
    zero = tgt_x.new_zeros(())
    last = torch.where(obs_last, tgt_x[:, -1, :], zero)
    ret = last[:, RET_COL]
    abs_ret = ret.abs().unsqueeze(-1)
    neg_ret = torch.where(obs_last, torch.relu(-ret).unsqueeze(-1), zero)
    ones = tgt_x.new_ones((tgt_x.shape[0], 1))
    return torch.cat([ones, last, abs_ret, neg_ret], dim=-1)


def add_external_terms(f: torch.Tensor, enc_term: torch.Tensor | None = None, xs_term: torch.Tensor | None = None,
                       xs_on: torch.Tensor | None = None) -> torch.Tensor:
    """``f_sigma [B,Q]`` plus the externally computed terms, before the clamp (module docstring, last item).  ``enc_term``
    is added on every row; ``xs_term`` only where ``xs_on [B]`` is True -- the other rows are selected, not added to, so
    they are bit-identical to ``f`` whatever ``xs_term`` holds there.  With both ``None`` the result IS ``f``."""
    if enc_term is not None:
        f = f + enc_term.to(f.dtype)
    if xs_term is not None:
        if xs_on is None:
            raise ValueError("the relational term needs its row mask xs_on")
        f = torch.where(xs_on.bool().unsqueeze(-1), f + xs_term.to(f.dtype), f)
    return f


def masked_order_stat(x: torch.Tensor, valid: torch.Tensor, stat: str) -> torch.Tensor:
    """``median`` / ``p90`` / ``max`` of ``x [B,Nc]`` over the valid slots (0 for rows without any); order statistic =
    the ``ceil(q n)``-th smallest valid value (no interpolation, so it is exactly permutation invariant)."""
    return _masked_order_stats(x, valid, (stat,))[0]


def _masked_order_stats(x: torch.Tensor, valid: torch.Tensor, stats: Sequence[str]) -> list[torch.Tensor]:
    for stat in stats:
        if stat not in _ORDER_STATS:
            raise ValueError(f"unsupported masked order stat {stat!r}; expected one of {sorted(_ORDER_STATS)}")
    if x.shape[1] == 0:
        return [x.new_zeros(x.shape[0]) for _ in stats]
    valid_b = valid.bool()
    n = valid_b.sum(1)
    has_any = n > 0
    zero = x.new_zeros(())
    ordered: torch.Tensor | None = None
    values: list[torch.Tensor] = []
    for stat in stats:
        if stat == "max":
            # amax shares the gradient between tied maxima.
            out = x.masked_fill(~valid_b, -torch.inf).amax(dim=1)
        else:
            if ordered is None:
                ordered = x.masked_fill(~valid_b, torch.inf).sort(dim=1).values
            # ceil(n * (1 - 1/k)) = n - floor(n/k). A half-precision
            # probability times the count can round to the preceding rank.
            idx = (n - n // _TAIL_DENOMINATOR[stat] - 1).clamp_min(0)
            out = ordered.gather(1, idx.unsqueeze(1)).squeeze(1)
        values.append(torch.where(has_any, out, zero))
    return values


def _termstruct_bilinear(feat: torch.Tensor, weight: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """``einsum("bj,jm,bqm->bq", feat, weight, psi)`` via GEMM + BMM (avoids einsum dispatch overhead)."""
    coeff = feat.to(weight.dtype) @ weight
    return torch.bmm(psi.to(coeff.dtype), coeff.unsqueeze(-1)).squeeze(-1)


class ScaleBranch(nn.Module):
    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        self.n_ratio = F_EXTRA if cfg.n_features >= F_ALL else 1
        self.clip = float(cfg.sigma_term_clip)
        if self.clip < 0.0:
            raise ValueError(f"sigma_term_clip must be >= 0, got {self.clip}")
        self.path_signature_weight = (
            nn.Parameter(torch.zeros(4 + LOGSIG_WIDTH[getattr(cfg, "path_signature_kind", "")], 2))
            if getattr(cfg, "path_signature_scale", False) else None
        )
        raw_stats = tuple(cfg.scale_pool_stats)
        bad_stats = [s for s in raw_stats if s not in POOL_STATS]
        if bad_stats:
            raise ValueError(f"unsupported scale_pool_stats {bad_stats!r}; expected subset of {POOL_STATS}")
        self.extra_stats = tuple(s for s in raw_stats if s != "mean")                      # L3b: appended after `diff`
        self.n_cross = int(cfg.n_cross_scale)                                               # L11 shock summaries
        if self.n_cross < 0:
            raise ValueError(f"n_cross_scale must be >= 0, got {self.n_cross}")
        hidden, layers = int(cfg.scale_hidden), int(cfg.scale_layers)
        self.query_basis = cfg.query_basis                                                  # L18
        # the configured horizon basis (net.termstruct_halflives / net.query_fourier): M = the width of every explicit term
        self.halflives, self.n_fourier = basis_settings(cfg)
        m_ts = termstruct_dim(self.halflives)
        self.has_mlp = bool(cfg.scale_mlp)                                                  # L20: False = explicit skip only
        # L37: dropout of the hidden activations and the block-wise evaluation of a widened MLP (both off by default)
        self.drop_p = float(getattr(cfg, "scale_dropout", 0.0))
        if not (0.0 <= self.drop_p < 1.0):
            raise ValueError(f"scale_dropout must be in [0, 1), got {self.drop_p}")
        self.splits = tuple(int(s) for s in getattr(cfg, "scale_hidden_splits", ()))
        self._split_spans: tuple[tuple[int, int], ...] = ()
        if cfg.scale_skip not in SCALE_SKIPS:
            raise ValueError(f"scale_skip must be one of {SCALE_SKIPS}, got {cfg.scale_skip!r}")
        self.scale_skip = cfg.scale_skip
        if self.has_mlp:
            if hidden < 1 or layers < 1:
                raise ValueError(f"scale_hidden ({hidden}) and scale_layers ({layers}) must be >= 1")
            if self.splits:
                if any(s <= 0 or s >= hidden for s in self.splits) or any(
                    a >= b for a, b in zip(self.splits, self.splits[1:])
                ):
                    raise ValueError(
                        f"scale_hidden_splits must be strictly increasing in (0, {hidden}), got {self.splits}"
                    )
                edges = (0, *self.splits, hidden)
                self._split_spans = tuple(zip(edges[:-1], edges[1:]))
            in_dim = (self.n_ratio + cfg.n_q + query_basis_dim(self.query_basis, self.halflives, self.n_fourier) + 2
                      + len(self.extra_stats) + self.n_cross)
            dims = [in_dim] + [hidden] * layers
            mods: list[nn.Module] = []
            for a, b in zip(dims[:-1], dims[1:]):
                mods += [nn.Linear(a, b), nn.SiLU()]
            self.mlp = nn.Sequential(*mods)
            self.out = nn.Linear(hidden, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        else:
            if cfg.scale_skip == "none":
                raise ValueError("net.scale_mlp=false needs net.scale_skip='termstruct' (else the branch has no path)")
            if self.extra_stats or self.n_cross:
                raise ValueError("net.scale_mlp=false: the pool statistics / cross shock summaries are MLP inputs")
            self.mlp = None
            self.out = None
        self.har = None
        if cfg.scale_har_skip:                                                              # L2: linear skip on the log-ratios
            self.har = nn.Linear(self.n_ratio, 1, bias=False)
            nn.init.zeros_(self.har.weight)
        self.skip_names: tuple[str, ...] = ()
        self.skip_q = cfg.scale_skip == "termstruct_q"                                      # L28: + query scalars
        self.skip_w: nn.Parameter | None = None
        if cfg.scale_skip in ("termstruct", "termstruct_q"):                                # L17: W [J, M], zero => no effect
            self.skip_names = skip_feature_names(cfg.n_features) + (
                tuple(f"q{i}" for i in range(int(cfg.n_q))) if self.skip_q else ())
            self.skip_w = nn.Parameter(torch.zeros(len(self.skip_names), m_ts))
        self.class_w: nn.Parameter | None = None
        if getattr(cfg, "scale_class", False):                                              # L30: zero => no effect
            # one horizon-smooth log-scale offset per asset-class code (index 0 = UNKNOWN keeps its own row)
            self.class_w = nn.Parameter(torch.zeros(int(cfg.cat_vocab_sizes[0]), m_ts))
        self.slot_w: nn.Parameter | None = None
        if getattr(cfg, "slot_season", False):                                              # L29: zero => no effect
            # net.slot_season_init: the constant member ("one", every horizon) starts there instead of 0. log G is the sd
            # factor of the label window's slots, so 1 applies the Andersen-Bollerslev periodicity in full; a zero read-out
            # trained at the explicit-block rate stays near 0 (about 0.04 measured on 1h/15m/5m crypto).
            w0 = torch.zeros(m_ts)
            w0[0] = float(getattr(cfg, "slot_season_init", 0.0))
            if m_ts > 1:
                w0[-1] = float(getattr(cfg, "slot_season_init_short", 0.0))   # "inv_sqrt_h": c(h) = one + this / sqrt(h)
            self.slot_w = nn.Parameter(w0)

    def psi(self, queries: torch.Tensor) -> torch.Tensor:
        """``termstruct_basis(queries)`` under the configured half-lives: the horizon profile ``[B,Q,M]`` of every explicit
        term of the branch (the external terms L33 / L34 are built with the same half-lives)."""
        return termstruct_basis(queries, self.halflives)

    def _resolve_psi(self, queries: torch.Tensor, ts_psi: torch.Tensor | None,
                     qf: torch.Tensor | None = None) -> torch.Tensor:
        if ts_psi is not None:
            return ts_psi
        if qf is not None and self.query_basis == "termstruct":
            return qf
        return self.psi(queries)

    def slot_term(self, queries: torch.Tensor, slot_g: torch.Tensor, psi: torch.Tensor | None = None) -> torch.Tensor:
        """L29 contribution ``[B,Q]`` = ``(termstruct_basis(queries) @ slot_w) * slot_g``."""
        psi = self.psi(queries) if psi is None else psi
        w = self.slot_w
        return torch.matmul(psi.to(w.dtype), w) * slot_g.to(w.dtype)

    def class_term(self, queries: torch.Tensor, cls: torch.Tensor, psi: torch.Tensor | None = None) -> torch.Tensor:
        """L30 contribution ``[B,Q]`` = ``termstruct_basis(queries) . class_w[cls]`` (``cls [B]`` asset-class codes)."""
        psi = self.psi(queries) if psi is None else psi
        coeff = self.class_w[cls.long()]
        return torch.bmm(psi.to(coeff.dtype), coeff.unsqueeze(-1)).squeeze(-1)

    def zero_init_layers(self) -> list[nn.Module]:
        """The zero-initialised layer (tests perturb it to make the branch observable); none without the MLP (L20)."""
        return [self.out] if self.has_mlp else []

    def mlp_output(self, x: torch.Tensor) -> torch.Tensor:
        """``out(mlp(x))`` ``[..., in_dim] -> [...]``.  At the defaults the one expression of before, bit for bit.  With
        ``net.scale_dropout``: dropout after every SiLU (training only).  With ``net.scale_hidden_splits``: the block-wise
        evaluation of the module docstring (L37) -- the same function, a fixed order of the sums."""
        if not self.splits and self.drop_p == 0.0:
            return self.out(self.mlp(x)).squeeze(-1)
        lins = [m for m in self.mlp if isinstance(m, nn.Linear)]
        if not self.splits:
            for lin in lins:
                x = F.dropout(F.silu(lin(x)), self.drop_p, self.training)
            return self.out(x).squeeze(-1)
        spans = self._split_spans
        first_end = spans[0][1]

        def act(pre: torch.Tensor) -> torch.Tensor:
            h = F.silu(pre)
            return F.dropout(h, self.drop_p, self.training) if self.drop_p > 0.0 else h

        from ..adapt_layers import projected_weight
        weight = projected_weight(lins[0])
        blocks = [act(F.linear(x, weight[a:b], lins[0].bias[a:b])) for a, b in spans]
        for lin in lins[1:]:
            weight = projected_weight(lin)
            nxt = []
            for a, b in spans:                                    # block i = the sum, in block order, over the input blocks
                acc = F.linear(blocks[0], weight[a:b, :first_end].contiguous(), lin.bias[a:b])
                for j in range(1, len(spans)):
                    c, d = spans[j]
                    acc = acc + F.linear(blocks[j], weight[a:b, c:d].contiguous())
                nxt.append(act(acc))
            blocks = nxt
        weight = projected_weight(self.out)
        f = F.linear(blocks[0], weight[:, :first_end].contiguous(), self.out.bias)
        for j in range(1, len(spans)):
            c, d = spans[j]
            f = f + F.linear(blocks[j], weight[:, c:d].contiguous())
        return f.squeeze(-1)

    @staticmethod
    def context_terms(ctx_scale_state: torch.Tensor, valid: torch.Tensor,
                      tgt_scale_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(m_sigma [B], diff [B])`` from ``ctx_scale_state [B,Nc]``, ``valid [B,Nc] bool``, ``tgt_scale_state [B]``."""
        valid_b = valid.bool()
        zero = ctx_scale_state.new_zeros(())
        n = valid_b.to(ctx_scale_state.dtype).sum(1)
        m = torch.where(valid_b, ctx_scale_state, zero).sum(1) / n.clamp_min(1.0)
        diff = torch.where(n > 0, tgt_scale_state.to(m.dtype) - m, zero)
        return m, diff

    def pool_stats(self, ctx_scale_state: torch.Tensor, valid: torch.Tensor) -> torch.Tensor | None:
        """L3b: ``[B, len(extra_stats)]`` masked order statistics of the context scale state (None when not configured)."""
        if not self.extra_stats:
            return None
        return torch.stack(_masked_order_stats(ctx_scale_state, valid, self.extra_stats), dim=-1)

    def skip_term(self, queries: torch.Tensor, last_x: torch.Tensor, psi: torch.Tensor | None = None) -> torch.Tensor:
        """L17 contribution ``[B,Q]`` = ``einsum("bj,jm,bqm->bq", last_x, skip_w, termstruct_basis(queries))``."""
        if last_x.shape[-1] != len(self.skip_names):
            raise ValueError(
                f"last_x width mismatch for scale_skip={self.scale_skip!r}: "
                f"expected {len(self.skip_names)}, got {last_x.shape[-1]}"
            )
        psi = self.psi(queries) if psi is None else psi
        return _termstruct_bilinear(last_x, self.skip_w, psi)

    def forward(self, queries: torch.Tensor, ratios: torch.Tensor, tgt_q: torch.Tensor | None, m_sigma: torch.Tensor | None,
                diff: torch.Tensor | None, extra: torch.Tensor | None = None, last_x: torch.Tensor | None = None,
                slot_g: torch.Tensor | None = None, cls: torch.Tensor | None = None,
                enc_term: torch.Tensor | None = None, xs_term: torch.Tensor | None = None,
                xs_on: torch.Tensor | None = None, *, q_psi: torch.Tensor | None = None,
                ts_psi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """queries [B,Q,2], ratios [B,n_ratio], tgt_q [B,S], m_sigma [B], diff [B], extra [B, n_stats + n_cross] | None,
        last_x [B,J] (:func:`last_bar_features`; required with ``net.scale_skip="termstruct"``, else unused),
        slot_g [B,Q] (``tgt_slot_g``; required with L29, else unused), enc_term [B,Q] / xs_term [B,Q] with xs_on [B]
        (:func:`add_external_terms`; ``None`` = absent, the earlier computation exactly)
        -> (f_sigma [B,Q], scale_mult [B,Q]).  Without the MLP (``net.scale_mlp=false``, L20) ``tgt_q``, ``m_sigma``,
        ``diff`` and ``extra`` are not read (they may be ``None``) and ``f_sigma`` is the skip term (+ the L2 skip)."""
        if self.slot_w is not None and slot_g is None:
            raise ValueError("feature.slot_season: the scale branch needs the batch key tgt_slot_g")
        if self.class_w is not None and cls is None:
            raise ValueError("net.scale_class: the scale branch needs the target's asset-class codes")
        if self.skip_w is not None and last_x is None:
            raise ValueError(
                f"net.scale_skip={self.scale_skip!r}: the scale branch needs last_x (last_bar_features)"
            )
        if not self.has_mlp:
            psi = self._resolve_psi(queries, ts_psi)
            f = self.skip_term(queries, last_x, psi)
            if self.har is not None:
                f = f + self.har(ratios.to(self.har.weight.dtype)).to(f.dtype)
            if self.slot_w is not None:
                f = f + self.slot_term(queries, slot_g, psi).to(f.dtype)
            if self.class_w is not None:
                f = f + self.class_term(queries, cls, psi).to(f.dtype)
            f = add_external_terms(f, enc_term, xs_term, xs_on)
            return f, torch.exp(torch.clamp(f, -self.clip, self.clip))

        if tgt_q is None or m_sigma is None or diff is None:
            raise ValueError("ScaleBranch with MLP requires tgt_q, m_sigma and diff")
        b, q, _ = queries.shape
        parts = [ratios, tgt_q, m_sigma.unsqueeze(-1), diff.unsqueeze(-1)]
        if extra is not None:
            parts.append(extra)
        base = torch.cat(parts, dim=-1)
        qf = query_basis(queries, self.query_basis, self.halflives, self.n_fourier) if q_psi is None else q_psi
        x = torch.cat([base.unsqueeze(1).expand(b, q, base.shape[-1]), qf], dim=-1)
        f = self.mlp_output(x)
        if self.har is not None:
            f = f + self.har(ratios.to(self.har.weight.dtype)).to(f.dtype)
        if self.skip_w is not None or self.slot_w is not None or self.class_w is not None:
            psi_ex = self._resolve_psi(queries, ts_psi, qf)
            if self.skip_w is not None:
                f = f + self.skip_term(queries, last_x, psi_ex).to(f.dtype)
            if self.slot_w is not None:
                f = f + self.slot_term(queries, slot_g, psi_ex).to(f.dtype)
            if self.class_w is not None:
                f = f + self.class_term(queries, cls, psi_ex).to(f.dtype)
        f = add_external_terms(f, enc_term, xs_term, xs_on)
        mult = torch.exp(torch.clamp(f, -self.clip, self.clip))
        return f, mult