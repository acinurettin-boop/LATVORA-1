"""Sizing of the LATVORA-1 networks.

Three things, none of which imports torch or numpy (the standard library only):

* closed-form parameter counts of every block of a release network -- :func:`net_parts` (a pooled-head family-D network:
  the head, the scale branch, the scale encoder of any kind, the relational block), from the ``net`` section of a merged
  config and the data-derived dimensions (:func:`feature_dims`, the vocabulary sizes).  Equality with the built ``Net``
  is tested part by part for every encoder kind and several sizes (``tests/test_sizing.py``);
* :func:`count_report` -- the counts of REAL tensors (name -> shape): total, trainable / frozen, per block, per part and,
  for a relational network, per training stage.  ``Net.param_report()`` and the artifact inspection call it on the
  tensors that exist, so a reported count never comes from a plan;
* the planner :func:`plan` -- a size -> explicit ``net.*`` config keys.  A size is a width of the scale MLP (``"w1024"``:
  1024 neurons) or a target parameter count (an integer or text: ``"1m"``, ``"2.5m"``, ``"10m"``,
  ``"750k"``); any target at or above the count of the unsized core is admitted, there is no upper bound, the result
  is a pure function of its arguments (deterministic) and names only config keys: an artifact and a config hash depend
  on the resolved keys, never on the target number.

Sizing is OPT-IN: the release default is the measured core (``size="core"``: the 2x32 scale MLP, no encoder, no relational
hidden term; ``rmf.profiles``) and nothing here changes it.  A size is asked for explicitly.

Two allocation policies (:data:`POLICIES`; named rules with a written reason each, every one overridable by the caller):

``"width"`` (the policy of a size request that names none)
    The capacity is the width of the scale MLP: ``net.scale_hidden`` is solved for the target at the profile's
    ``net.scale_layers`` (two layers: about 1e6 parameters at about 1 000 units, about 1e7 at about 3 150).  No encoder.
    Good for: the simplest network that reaches a given count; it reads the target's last bar and state scalars only
    (no window is encoded, so the artifact stays history-free and the forward cost does not depend on the window); it is
    the one sized setting with a real-data measurement (the hourly run of 2x1024 against the 2x32 core,
    not resolved from the core, and it memorises -- the selection score worsens after the first or second
    epoch while the training loss keeps falling; which is why it is not the default).
``"balanced"`` (selectable: ``policy="balanced"``)
    The capacity is a sequence encoder over the target's own window (``net.scale_encoder``; a latent-query transformer by
    default) with its second output into the mixture shape; the scale MLP keeps the core's size.  Good for: when the
    history of the window is to be read beyond what the last bar and the state scalars carry; it is the policy whose
    sizes are configurable (hidden dimension, FFN size, heads, depth); every such network is a
    growth of the core by a zero-output block.  Costs a window read per row.  Not measured on real data.

Neither policy is measured to give a gain: the only measurements of capacity so far say that a larger network memorises
the small pilot panel (see the documentation; the sweep and the 2x1024 run), which is why every plan
also carries regularisation keys (:func:`regularisation_keys` and the ``net.*`` regularisers among the plan's keys).

The relational hidden term (``net.rel_hidden``, L36) has its own dial in both policies (``rel_size``), off
unless asked for: a width (``"w64"``), a parameter count, or ``"default"`` (the policy's modest block); ``None`` /
``"none"`` = no hidden term (the linear loading alone, the measured REL).  ``size`` always sizes the SHARED core
(the SELF network); a REL network is that core plus its relational block, so REL = SELF + the relational keys at every
size and a SELF artifact of a size is the base of the REL model of that size.

Sizes as text: :func:`parse_size` and :func:`size_tag` (the short form used in file names;
``parse_size(size_tag(s)) == parse_size(s)``).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

CORE = "core"                            # the size name of the unsized, measured core (2x32 scale MLP, no encoder)
NONE = "none"                            # ``rel_size="none"``: no relational hidden term
REL_DEFAULT = "default"                  # ``rel_size="default"``: the policy's modest block (rel_hidden_default)
WIDTH_PREFIX = "w"                       # ``"w1024"``: a size given as a hidden width instead of a parameter count
ALLOCATIONS = ("width", "balanced")
ENCODER_KINDS = ("summary", "tcn", "gru", "transformer")          # kinds the planner allocates
COUNTED_KINDS = ENCODER_KINDS + ("moderntcn",)                    # kinds with a closed-form count (encoder_parts)
N_AUGMENT = 2                            # the encoder's per-bar inputs: F + |f0| + max(-f0, 0) (models.scale_encoder.N_AUGMENT)
N_DIR_BAR_AUGMENT = 5                  # signed per-bar transforms added with scale_encoder_dir_feats (scale_encoder.N_DIR_BAR_AUGMENT)
DIR_FEAT_DIM = 35                        # causal_dir_features width with scale_encoder_dir_feats (scale_encoder.DIR_FEAT_DIM)
N_ROUGH_BAR_AUGMENT = 4                  # rough volatility per-bar transforms added with scale_encoder_rough_vol
ROUGH_FEAT_DIM = 16                      # causal_rough_vol_features width with scale_encoder_rough_vol
N_SKIP_EXTRA = 3                         # last-bar skip columns beside the F features: one, |f0|, max(-f0, 0) (scale_branch)
N_XS_COUNT = 1                           # the relational block reads the peer count as one column (models.xs.N_COUNT_INPUTS)
N_OWN_WINDOWS = 4                        # L25: return windows of the own-return location shift (loc_signals.REL_WINDOWS)
F_BASE, F_EXTRA = 9, 3                   # per-bar feature columns: base, + extra scale features (rmf.features.F / F_EXTRA)
S_QUERY, S_SEASON, S_FUND = 5, 4, 4      # query scalars: base, + seasonality, + funding (rmf.features)
# the data-derived dimensions a plan made WITHOUT data assumes: 3 markets + UNKNOWN (the measured daily wide universe:
# ``xs.B`` = 4 * 4 * 5 = 80 parameters) and 2 asset classes + UNKNOWN.  A caller that knows its store passes the real sizes.
NOMINAL_DIMS = {"n_groups": 4, "n_classes": 3}
DEFAULT_TOLERANCE = 0.02                 # |achieved - target| / target a count plan promises


class SizingError(ValueError):
    """A sizing request that cannot be served (a target below the core, an unknown policy entry, a network whose blocks
    have no closed form here)."""


# =====================================================================================================================
# sizes as text
# =====================================================================================================================
_SUFFIX = {"k": 10 ** 3, "m": 10 ** 6, "b": 10 ** 9}


def parse_size(size) -> Any:
    """A size in its normal form: ``"core"``, a width ``"w<N>"`` (N >= 1 hidden units) or a positive integer parameter
    count.

    Accepted: ``"core"``; ``"w1024"`` / ``"W 3200"``; an ``int``; an integral ``float``; a string holding a number with an
    optional suffix ``k`` / ``m`` / ``b`` (thousand / million / billion; case-insensitive; ``_``, ``,`` and spaces are
    ignored), e.g. ``"1m"``, ``"2.5M"``, ``"750k"``, ``"10m"``, ``"1e7"``, ``"1_000_000"``.  No list of admitted sizes
    exists and there is no upper bound."""
    if isinstance(size, bool) or size is None:
        raise SizingError(f"size must be 'core', a width such as 'w1024' or a positive parameter count, got {size!r}")
    if isinstance(size, int):
        n = size
    elif isinstance(size, float):
        if not math.isfinite(size) or size != int(size):
            raise SizingError(f"size must be a whole number of parameters, got {size!r}")
        n = int(size)
    elif isinstance(size, str):
        text = size.strip().lower().replace("_", "").replace(",", "").replace(" ", "")
        if text == CORE:
            return CORE
        if text.startswith(WIDTH_PREFIX):
            digits = text[len(WIDTH_PREFIX):]
            if not digits.isdigit() or int(digits) < 1:
                raise SizingError(f"a width size looks like 'w1024' (hidden units >= 1), got {size!r}")
            return f"{WIDTH_PREFIX}{int(digits)}"
        mult = 1
        if text and text[-1] in _SUFFIX:
            mult, text = _SUFFIX[text[-1]], text[:-1]
        try:
            x = float(text)
        except ValueError:
            raise SizingError(f"size must be 'core', a width such as 'w1024' or a parameter count such as 1000000, '1m', "
                              f"'2.5m', '750k'; got {size!r}") from None
        if not math.isfinite(x):
            raise SizingError(f"size must be finite, got {size!r}")
        if mult == 1 and x != int(x):                    # a bare number is a count: whole ("2.5m" rounds, "2.5" is refused)
            raise SizingError(f"size must be a whole number of parameters, got {size!r}")
        n = int(round(x * mult))
    else:
        raise SizingError(f"size must be 'core', a width such as 'w1024' or a positive parameter count, got {size!r}")
    if n < 1:
        raise SizingError(f"size must be a positive parameter count, got {size!r}")
    return n


def size_width(size) -> int | None:
    """The hidden width of a width size (``"w1024"`` -> 1024); ``None`` for ``"core"`` and for a parameter count."""
    s = parse_size(size)
    return int(s[len(WIDTH_PREFIX):]) if isinstance(s, str) and s != CORE else None


def size_tag(size) -> str:
    """The short text of a size (file names, profile names): ``"core"``, ``"w1024"``, ``"1m"``, ``"2.5m"``, ``"750k"``,
    else the digits.  ``parse_size(size_tag(s)) == parse_size(s)`` for every size."""
    n = parse_size(size)
    if isinstance(n, str):
        return n
    for suffix in ("b", "m", "k"):
        mult = _SUFFIX[suffix]
        if n >= mult and (n * 1000) % mult == 0:                 # at most three decimals: exact
            return f"{n / mult:.3f}".rstrip("0").rstrip(".") + suffix
    return str(n)


# =====================================================================================================================
# dimensions that come from the data binding
# =====================================================================================================================
def feature_dims(feature: Mapping) -> dict:
    """``{"n_features", "n_q", "slot_season"}`` of a merged config's ``feature`` section: the widths of the per-bar feature
    matrix and of the query scalars (the rule of ``features.FeatureConfig.n_features`` / ``n_q``, re-stated without
    numpy; the equality is tested) and whether the scale branch carries the slot factor (L29)."""
    n_q = S_QUERY
    if feature.get("seasonality"):
        n_q += S_SEASON
    if feature.get("calendar_har"):
        n_q += len(feature.get("har_halflife_days", (1.0, 7.0, 30.0)))
    if feature.get("rough_vol_features"):
        n_q += 5
    if feature.get("rv_store"):
        n_q += len(feature.get("rv_halflife_bars", (1.0, 5.0, 22.0))) + 1
    if feature.get("ladder"):
        n_q += len(feature.get("ladder_halflife_seconds", ())) + 1
    if feature.get("funding_table"):
        n_q += S_FUND
    return {"n_features": F_BASE + (F_EXTRA if feature.get("extra_scale_features") else 0), "n_q": int(n_q),
            "slot_season": bool(feature.get("slot_season", False))}


def make_dims(feature: Mapping | None = None, **over) -> dict:
    """The dimensions of a plan / a closed-form count: :func:`feature_dims` of ``feature`` (when given), the nominal
    vocabulary sizes :data:`NOMINAL_DIMS`, then ``over`` (e.g. ``n_groups=12`` from a store's vocabulary)."""
    d = {**NOMINAL_DIMS, **(feature_dims(feature) if feature is not None else {})}
    unknown = sorted(set(over) - {"n_features", "n_q", "slot_season", "n_groups", "n_classes"})
    if unknown:
        raise SizingError(f"unknown dimensions {unknown} (n_features, n_q, slot_season, n_groups, n_classes)")
    d.update({k: v for k, v in over.items() if v is not None})
    for k in ("n_features", "n_q", "n_groups", "n_classes"):
        if k not in d or isinstance(d[k], bool) or int(d[k]) != d[k] or int(d[k]) < (0 if k == "n_q" else 1):
            raise SizingError(f"dimension {k} is missing or not a positive integer ({d.get(k)!r})")
        d[k] = int(d[k])
    d["slot_season"] = bool(d.get("slot_season", False))
    return d


# =====================================================================================================================
# closed forms
# =====================================================================================================================
def _query_dim(net: Mapping) -> int:
    m = 2 + len(net["termstruct_halflives"])
    return 2 * (1 + 2 * int(net["query_fourier"])) if net["query_basis"] == "fourier" else m


def encoder_ff_dim(net: Mapping) -> int:
    """The feed-forward hidden size the transformer encoder builds: ``net.scale_encoder_ff_dim``, or ``ff_mult * width``."""
    return int(net.get("scale_encoder_ff_dim", 0)) or int(net.get("scale_encoder_ff_mult", 2)) * int(net["scale_encoder_width"])


def encoder_parts(net: Mapping, dims: Mapping) -> dict:
    """Parameter counts of the scale encoder's parts (``{}`` for ``net.scale_encoder="none"``): ``trunk`` (per-bar
    embedding + the kind's layers), ``state_lin`` / ``state_norm`` (the read-out), ``scale_w`` and ``shape_w`` (the two
    zero-initialised outputs).  The formulas of ``ScaleEncoder.param_count`` (``W`` width, ``D`` depth, ``Fi = F + 2``):

    * embedding ``(Fi + 1) W``; read-out ``(W + n_q + 1) W`` + ``2 W``; outputs ``W M`` and ``W * 3K`` (shape output on);
    * summary ``(S W + 1) W + (D - 1)(W^2 + 3 W)``; tcn ``D * n_dilations * (kernel W^2 + 3 W)``; gru ``D (6 W^2 + 6 W)``;
      moderntcn ``D (n_dilations (kernel W + W) + 4 W^2 + 5 W)``; transformer ``2 W + latents W + D (8 W^2 + 13 W +
      (2 W + 1) Ff)``."""
    kind = net.get("scale_encoder", "none")
    if kind == "none":
        return {}
    if kind not in COUNTED_KINDS:
        raise SizingError(f"scale encoder kind must be one of {COUNTED_KINDS}, got {kind!r}")
    w, d = int(net["scale_encoder_width"]), int(net["scale_encoder_depth"])
    dir_feats = bool(net.get("scale_encoder_dir_feats"))
    rough_vol = bool(net.get("scale_encoder_rough_vol"))
    fi = (int(dims["n_features"]) + N_AUGMENT + (N_DIR_BAR_AUGMENT if dir_feats else 0)
          + (N_ROUGH_BAR_AUGMENT if rough_vol else 0))
    nq = int(dims["n_q"])
    m = 2 + len(net["termstruct_halflives"])
    trunk = (fi + 1) * w
    if kind == "summary":
        trunk += (len(net.get("scale_encoder_pool_scales", (1, 4, 16, 64, 256))) * w + 1) * w + (d - 1) * (w * w + 3 * w)
    elif kind == "tcn":
        trunk += d * len(net["tcn_dilations"]) * (int(net.get("scale_encoder_kernel", 3)) * w * w + 3 * w)
    elif kind == "moderntcn":                  # depthwise convs (kernel W + W each), LayerNorm, ConvFFN W -> 2W -> W
        trunk += d * (len(net["tcn_dilations"]) * (int(net.get("scale_encoder_kernel", 3)) * w + w) + 4 * w * w + 5 * w)
    elif kind == "gru":
        trunk += d * (6 * w * w + 6 * w)
    else:
        trunk += 2 * w + int(net.get("scale_encoder_latents", 8)) * w + d * (8 * w * w + 13 * w + (2 * w + 1) * encoder_ff_dim(net))
        if net.get("scale_encoder_alibi"):
            trunk += d * int(net.get("scale_encoder_heads", 4))
    parts = {"scale_encoder.trunk": trunk, "scale_encoder.state_lin": (w + nq + 1) * w, "scale_encoder.state_norm": 2 * w,
             "scale_encoder.scale_w": w * m}
    if rough_vol:
        parts["scale_encoder.scale_rough_w"] = ROUGH_FEAT_DIM * m
    if net.get("scale_encoder_shape"):
        parts["scale_encoder.shape_w"] = w * 3 * int(net["mixture_k"])
    if net.get("scale_encoder_loc"):
        d_dir = DIR_FEAT_DIM if dir_feats else 0
        parts["scale_encoder.loc_fc1"] = (w + d_dir) * w
        if d_dir > 0:
            parts["scale_encoder.loc_dir_w"] = d_dir * m
        parts["scale_encoder.loc_w"] = w * m
    return parts


def xs_own_dim(dims: Mapping) -> int:
    """Columns of the target's own state the relational hidden term reads (``models.net.xs_own_state``): the features of
    the last visible bar with ``|f0|`` and ``max(-f0, 0)``, and the query scalars."""
    return int(dims["n_features"]) + N_AUGMENT + int(dims["n_q"])


def xs_parts(net: Mapping, dims: Mapping) -> dict:
    """Parameter counts of the relational block (``{}`` for ``net.rel="none"``): the loading ``xs.B`` (``G S M``) and, with
    ``net.rel_hidden = W > 0``, the trunk ``(n_in + 1) W + (L - 1)(W^2 + 3 W) + 2 W`` and the read-out ``xs.R`` (``G W M``);
    ``n_in = S + 1 + (F + 2 + n_q)``."""
    if net.get("rel", "none") != "xs":
        return {}
    g, s = int(dims["n_groups"]), len(net["rel_stats"])
    m = 2 + len(net["termstruct_halflives"])
    parts = {"xs.B": g * s * m}
    if net.get("rel_loc", False):
        parts["xs.loc_B"] = g * s * m  # independent signed-location term; off in measured/default profiles
    if net.get("rel_loc_own", False):
        parts["xs.loc_C"] = g * s * m  # target-return x peer-state interaction, not pair-ID embeddings
    w = int(net.get("rel_hidden", 0))
    if w > 0:
        n_in, n_l = s + N_XS_COUNT + xs_own_dim(dims), int(net.get("rel_layers", 1))
        parts["xs.trunk"] = (n_in + 1) * w + (n_l - 1) * (w * w + 3 * w) + 2 * w
        parts["xs.R"] = g * w * m
        if net.get("rel_hidden_loc", False):
            parts["xs.loc_R"] = g * w * m      # the block's hidden state in the signed location (zero start)
    return parts


def net_parts(net: Mapping, dims: Mapping) -> dict:
    """``{part: parameters}`` of the network ``Net`` builds from the ``net`` section of a merged config and ``dims``
    (:func:`make_dims`), in the part names of :func:`count_report` (the first two components of a tensor name).

    Covered: the release architecture -- family D with the pooled head (``net.head_shape="pooled"``) -- and every option of
    it that has parameters (state-dependent shape, drift, the scale MLP of any size, the HAR / term-structure skips, the
    class and slot terms, the own-return location shift L25, the scale encoder of every kind, the relational block).  A
    network with a block that has no closed form here (the conditional head with its window encoder and fusion, the cross
    channel, the relative / funding location signals)
    is refused with :class:`SizingError`: count the built network instead (``Net.param_report()``)."""
    if net.get("family") != "D" or net.get("head_shape") != "pooled":
        raise SizingError("the closed form covers the release architecture (net.family='D', net.head_shape='pooled'); "
                          "count the built network instead (Net.param_report)")
    for key, off in (("cross_channel", False), ("loc_signals", "none"), ("loc_funding", False)):
        if net.get(key, off) != off:
            raise SizingError(f"net.{key}={net[key]!r} adds a block without a closed form here; count the built network")
    # opt-in heads without a closed form here (refused, never silently miscounted)
    for key in ("regime_head", "cohort_fusion", "sqf_knots", "external_families", "conditional_skew",
                "crash_tail", "path_signature_scale", "variance_persistence"):
        if net.get(key):
            raise SizingError(f"net.{key}={net[key]!r} adds a block without a closed form here; count the built network")
    if net.get("tailguard") and str(net.get("tailguard_mode", "")).startswith("learned"):
        raise SizingError(f"net.tailguard_mode={net['tailguard_mode']!r} adds a block without a closed form here; "
                          "count the built network")
    f, nq = int(dims["n_features"]), int(dims["n_q"])
    k3 = 3 * int(net["mixture_k"])
    m = 2 + len(net["termstruct_halflives"])
    qdim = _query_dim(net)
    parts = {"head.shape_lin": (qdim + 1) * k3}
    if net.get("shape_state"):
        parts["head.shape_state_w"], parts["head.shape_state_b"] = nq * k3, k3
    if net.get("loc_mode") == "structured" and net.get("drift_mode", "free") == "free":
        parts["head.drift"] = 1
    n_ratio = F_EXTRA if f >= F_BASE + F_EXTRA else 1
    if net.get("scale_mlp", True):
        n_extra = len([s for s in net.get("scale_pool_stats", ("mean",)) if s != "mean"])
        in_dim = n_ratio + nq + qdim + 2 + n_extra
        h, n_l = int(net["scale_hidden"]), int(net["scale_layers"])
        parts["scale_branch.mlp"] = (in_dim + 1) * h + (n_l - 1) * (h * h + h)
        parts["scale_branch.out"] = h + 1
    if net.get("scale_har_skip"):
        parts["scale_branch.har"] = n_ratio
    if net.get("scale_skip", "none") != "none":
        parts["scale_branch.skip_w"] = (f + N_SKIP_EXTRA + (nq if net["scale_skip"] == "termstruct_q" else 0)) * m
    if net.get("scale_class"):
        parts["scale_branch.class_w"] = int(dims["n_classes"]) * m
    if dims.get("slot_season"):
        parts["scale_branch.slot_w"] = m
    if net.get("loc_own"):                               # L25: own_weight [windows, query basis (+ a constant for Fourier)]
        parts["loc_own.own_weight"] = N_OWN_WINDOWS * (qdim + (1 if net["query_basis"] == "fourier" else 0))
        if net.get("loc_own_obs"):                       # G13: miss_weight, the same shape
            parts["loc_own.miss_weight"] = parts["loc_own.own_weight"]
    parts.update(encoder_parts(net, dims))
    parts.update(xs_parts(net, dims))
    return parts


def net_count(net: Mapping, dims: Mapping) -> int:
    """Total parameter count of the network of :func:`net_parts`."""
    return int(sum(net_parts(net, dims).values()))


def blocks_of(parts: Mapping) -> dict:
    """``{block: parameters}`` from ``{part: parameters}`` (the block = the first component of the part name)."""
    out: dict = {}
    for name, n in parts.items():
        b = name.split(".", 1)[0]
        out[b] = out.get(b, 0) + int(n)
    return out


# =====================================================================================================================
# counts of real tensors
# =====================================================================================================================
REL_ROOT = "xs"                          # every ``xs.*`` tensor is the relational block (trainer.EXPLICIT_ROOTS)
CODE_INDEXED_REL = ("xs.B", "xs.R", "xs.loc_B", "xs.loc_C", "xs.loc_R")      # row 0 = the UNKNOWN market: never read, never trained (models/xs.py)


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return int(n)


def count_report(shapes: Mapping[str, Sequence[int]], trainable: Mapping[str, bool] | None = None) -> dict:
    """Counts of REAL tensors: ``shapes`` = tensor name -> shape (a network's parameters, or an artifact's tensors);
    ``trainable`` = name -> ``requires_grad`` (``None`` = every tensor counts as trainable).

    Returns ``total``; ``trainable`` / ``frozen``; ``blocks`` (first name component: ``head``, ``scale_branch``,
    ``scale_encoder``, ``xs``, ...); ``parts`` (first two components: ``scale_encoder.trunk``, ``scale_branch.mlp``,
    ``xs.R``, ...); ``n_tensors``; ``never_read`` (parameters that exist by the indexing convention and are never read
    or trained: row 0 = UNKNOWN of ``xs.B`` / ``xs.R``); and -- when the relational block exists -- ``stages``: what a
    training stage moves (``base``: the base model's own training, every tensor but the relational block's;
    ``relational``: the stage on the frozen base, ``train.rel_stage="frozen_base"``; ``joint``: every tensor)."""
    blocks: dict = {}
    parts: dict = {}
    total = n_train = 0
    for name, shape in shapes.items():
        n = _numel(shape)
        comps = str(name).split(".")
        blocks[comps[0]] = blocks.get(comps[0], 0) + n
        part = ".".join(comps[:2])
        parts[part] = parts.get(part, 0) + n
        total += n
        if trainable is None or trainable.get(name, True):
            n_train += n
    never = {f"{name}[0]": _numel(tuple(shapes[name])[1:]) for name in CODE_INDEXED_REL if name in shapes}
    out = {"total": int(total), "trainable": int(n_train), "frozen": int(total - n_train), "n_tensors": len(shapes),
           "blocks": blocks, "parts": parts, "never_read": never}
    rel = blocks.get(REL_ROOT)
    if rel is not None:
        base = total - rel
        out["stages"] = {
            "base": {"trainable": int(base), "frozen": 0, "what": "the base model's own training (every tensor but xs.*)"},
            "relational": {"trainable": int(rel), "frozen": int(base),
                           "what": "the relational stage on the frozen base (train.rel_stage=frozen_base): xs.* only"},
            "joint": {"trainable": int(total), "frozen": 0, "what": "a joint training (train.rel_stage=joint): every tensor"}}
    return out


# =====================================================================================================================
# the allocation policies: explicit data, every entry with its reason, every entry overridable
# =====================================================================================================================
NOT_MEASURED = "not measured in this repository"
# ---- entries of both policies: the relational hidden term (its own dial) and the promise of a count plan
_COMMON: dict[str, dict] = {
    "rel_hidden_default": {
        "value": 64, "measured": False,
        "why": "net.rel_hidden of rel_size='default' (the hidden term is off unless asked for): a modest block.  It reads "
               "four market "
               "statistics, the peer count and about thirty scalars of the target's own state; 64 hidden units over two "
               "layers can hold the products of a market statistic with the target's state that the linear loading "
               "cannot, a relational gain is not shown (README 14.5), and the stage that fits it is a full-batch fit "
               "whose cost is linear in the block's size.  Anything larger is the caller's dial (rel_size); "
               + NOT_MEASURED},
    "rel_layers_default": {"value": 2, "measured": False,
                           "why": "net.rel_layers with the default width or a width size: one input layer and one "
                                  "residual layer; " + NOT_MEASURED},
    "rel_depth_ref": {"value": 100_000, "measured": False,
                      "why": "a rel_size given as a parameter count: the block budget at which its depth is rel_depth_base"},
    "rel_depth_base": {"value": 2, "measured": False,
                       "why": "trunk layers at rel_depth_ref: one input layer and one residual layer, as rel_layers_default"},
    "rel_depth_per_doubling": {
        "value": 0.5, "measured": False,
        "why": "rel_layers = max(1, round(rel_depth_base + rel_depth_per_doubling * log2(block budget / rel_depth_ref))): "
               "the input is about forty scalars, so a growing budget goes to width first; " + NOT_MEASURED},
    "rel_bound": {"value": 0.5, "measured": False, "why": "net.rel_bound: the relational hidden term stays within +-0.5 "
                                                          "of log scale (as the encoder's term)"},
    "rel_hidden_l2": {
        "value": 1.0, "measured": False,
        "why": "train.rel_hidden_l2: the ridge of the hidden term's read-out xs.R in the relational stage (train.rel_l2 "
               "stays the loading's).  The read-out multiplies a layer-normalised state of `hidden` units, so the same "
               "effect needs smaller coefficients than a loading, and the stage fits to convergence without a validation "
               "stop: on the planted synthetic panel the loading's ridge (0.001) let the hidden term fit the training rows "
               "and lose on the selection slice, a ridge of 1 did not.  Synthetic evidence only; " + NOT_MEASURED},
    "rel_dropout": {"value": 0.1, "measured": False,
                    "why": "net.rel_dropout: active in a joint training only (the frozen-base stage is a deterministic "
                           "full-batch fit and runs the trunk without dropout); " + NOT_MEASURED},
    "tolerance": {"value": DEFAULT_TOLERANCE, "measured": True,
                  "why": "|achieved - target| / target of a plan made for a parameter count (closed form at the plan's "
                         "dimensions; the reached values are asserted in tests/test_sizing.py)"},
}
WIDTH: dict[str, dict] = {
    "allocation": {
        "value": "width", "measured": False,
        "why": "the capacity is the width of the scale MLP.  "
               "Good for: the simplest network of a given count; no window is encoded (history-free artifact, forward "
               "cost independent of the window).  One real-data measurement exists (hourly member, 2x1024 against the "
               "2x32 core): not resolved from the core, and the network memorises after the first or second "
               "epoch -- no gain is claimed, and the release default stays the core"},
    "mlp_layers": {
        "value": 0, "measured": False,
        "why": "0 = the profile's net.scale_layers (two).  A count target is met by the width alone; more layers are the "
               "caller's choice (a deeper MLP cannot be grown from a shallower one without changing its function)"},
    "scale_dropout": {
        "value": 0.2, "measured": False,
        "why": "net.scale_dropout: dropout of the wide hidden layers.  The 2x1024 run reached its best selection score "
               "after one or two epochs while the training loss kept falling (memorisation of the pilot panel); 0.2 lies "
               "between the 0.1 common in current wide networks and the 0.5 of the original dropout work on fully "
               "connected layers.  The measured run had NO dropout in the MLP; " + NOT_MEASURED},
    "param_groups": {
        "value": "structured", "measured": False,
        "why": "train.param_groups: the weight decay acts on the weight matrices of the MLP (99.9 % of the parameters, "
               "the part that memorises); the explicit core -- a few hundred coefficients fitted on every row -- and the "
               "biases are not decayed.  The measured runs used one group; " + NOT_MEASURED},
    "weight_decay": {
        "value": 0.05, "measured": False,
        "why": "train.weight_decay under structured groups: 0.05 is a usual AdamW value for over-parameterised networks "
               "(the core's 0.01 was set for 3 000 parameters and applied to all of them); the zero-initialised output "
               "layer is among the decayed matrices, so the decay pulls the MLP's correction towards the explicit core; "
               + NOT_MEASURED},
    "patience": {
        "value": 3, "measured": False,
        "why": "train.patience: three epochs without a better dense selection score end the fit (the core: five).  The "
               "kept epoch is the best one either way (strict improvement, dense selection); in the 2x1024 run the best "
               "epoch was 1, 2 and 1 for the three seeds and the score worsened afterwards"},
    "lr_width_ref": {
        "value": 1024, "measured": False,
        "why": "train.lr = the member's learning rate * min(1, lr_width_ref / net.scale_hidden): unchanged up to the "
               "width that was run (1024), lower in proportion beyond it.  With Adam every weight moves by about the "
               "learning rate per step, so the change of the MLP's output per step grows with the number of hidden "
               "units; the 1 / width rule is the standard correction (maximal-update parameterisation).  0 switches the "
               "rule off; " + NOT_MEASURED},
}
BALANCED: dict[str, dict] = {
    "allocation": {
        "value": "balanced", "measured": False,
        "why": "the capacity is a sequence encoder over the target's own window plus its output into the mixture shape; "
               "the scale MLP keeps the core's size.  Good for: reading the window's history; configurable sizes"
               " (hidden dimension, FFN size, heads, depth); growth of a trained core by a zero-output "
               "block.  " + NOT_MEASURED.capitalize() + "; no gain is claimed"},
    # ---- which blocks receive the budget ----------------------------------------------------------------------------
    "encoder_kind": {
        "value": "transformer", "measured": False,
        "why": "the latent-query transformer is configurable by size (hidden dimension, "
               "FFN size, heads), its attention memory is linear in the window length (B * heads * latents * L), it reads "
               "the whole window (a TCN must cover it with its receptive field) and it has no step-by-step recurrence over "
               "the window (the GRU has).  A design choice: no comparison of the kinds was run; every kind stays sizable "
               "(policy={'allocation': 'balanced', 'encoder_kind': 'tcn' | 'gru' | 'summary'})"},
    "mlp_share": {
        "value": 0.0, "measured": True,
        "why": "share of the budget given to the scale MLP: 0 = it keeps the core's size.  Its width 8 / 16 / 64 / 128 / "
               "1024 gave no resolvable change on the hourly pilot fold (sweep and run), and leaving its "
               "tensors unchanged makes the sized model a growth of the core by an added block.  A share > 0 widens it "
               "(net.scale_hidden)"},
    "shape_path": {
        "value": True, "measured": False,
        "why": "net.scale_encoder_shape=true: the encoder's state also moves the mixture shape through its second, "
               "bounded, zero-initialised output (W * 3K parameters, following the trunk width), so the added capacity "
               "serves both outputs of the model (scale and shape) instead of the scale alone.  A high-capacity path into "
               "the shape is what memorised in the pilot: it is bounded, anchored and admitted only through "
               "the staged fit's selection; " + NOT_MEASURED},
    # ---- the shape of the encoder trunk -----------------------------------------------------------------------------
    "depth_ref": {"value": 1_000_000, "measured": False,
                  "why": "the encoder budget at which the depth is depth_base (the reference point of the depth rule)"},
    "depth_base": {
        "value": {"transformer": 3, "tcn": 1, "gru": 2, "summary": 2}, "measured": False,
        "why": "blocks at depth_ref.  Transformer: three latent blocks (each = cross-attention to the bars + self-attention "
               "+ FFN) at 1e6, which with depth_per_doubling passes close to published shapes -- about 6 blocks x 320 at "
               "1e7 (Chronos-mini / Moirai-small scale: 4-6 layers x 384) and about 10 x 790 at 1e8 (BERT-base: 12 x 768).  "
               "TCN: one block is already six dilated convolutions.  Published shapes are quoted from memory; "
               + NOT_MEASURED},
    "depth_per_doubling": {
        "value": 1.0, "measured": False,
        "why": "depth = max(1, round(depth_base + depth_per_doubling * log2(encoder budget / depth_ref))): one more block "
               "per doubling of the budget, so width (~ sqrt(budget / depth)) and depth grow together, as the published "
               "small-to-large transformer families do (BERT miniatures L2-L12 x H128-H768, ViT-Ti/S/B); " + NOT_MEASURED},
    "head_dim": {
        "value": 32, "measured": False,
        "why": "target width per attention head; heads = the power of two nearest to width / head_dim (at least "
               "heads_min), width = a multiple of heads.  Transformer families keep the head width roughly constant as "
               "they grow (64 in BERT / ViT; 16-32 in small models); the pilot default is 8 (4 heads at width 32); "
               + NOT_MEASURED},
    "heads_min": {"value": 2, "measured": False, "why": "fewer than two heads is single-head attention; the smallest "
                                                        "sized encoder still has two"},
    "ff_ratio": {
        "value": 4.0, "measured": False,
        "why": "FFN hidden size ~ ff_ratio * width (the transformer standard of Vaswani et al. 2017, kept by BERT / ViT): "
               "the two attention layers of a latent block (8 W^2) and its FFN (2 * ff_ratio * W^2) then hold equal "
               "shares.  The planner sets net.scale_encoder_ff_dim to the integer nearest that ratio that meets the "
               "target (the FFN size is the fine dial of the count); " + NOT_MEASURED},
    "latents_per_width": {
        "value": 1.0 / 16.0, "measured": False,
        "why": "latent queries = the power of two nearest to width * latents_per_width, between latents_min and "
               "latents_max.  Latents cost compute linearly and almost no parameters (latents * width), so the budget "
               "does not determine them; published latent-query modules use about one latent per 16-24 units of width "
               "(Flamingo's resampler 64 at 1024, BLIP-2's Q-Former 32 at 768; from memory); " + NOT_MEASURED},
    "latents_min": {"value": 8, "measured": False, "why": "the pilot default of the encoder (8 latents)"},
    "latents_max": {"value": 64, "measured": False,
                    "why": "the default window is 64 bars (data.lookback): more latents than bars is not a summary"},
    # ---- regularisation that travels with size (regularisation_keys / the plan's net keys) ------------------------
    "encoder_dropout": {"value": 0.1, "measured": False,
                        "why": "net.scale_encoder_dropout: dropout inside the trunk and on the state (0.1 is the common "
                               "transformer value); the pilot sweep shows a sized encoder memorising within a few "
                               "epochs; " + NOT_MEASURED},
    "drop_path": {"value": 0.1, "measured": False,
                  "why": "net.scale_encoder_drop_path (stochastic depth, rising linearly over the blocks) from depth 2 "
                         "on -- with one block there is nothing but the encoder to drop; 0.1 is the DeiT / Swin value "
                         "for small models; " + NOT_MEASURED},
    "encoder_bound": {"value": 0.5, "measured": False,
                      "why": "net.scale_encoder_bound: the encoder's log-scale term stays within +-0.5 (the default of the "
                             "key), i.e. it can change the scale by at most a factor e^0.5 before the clamp"},
    "shape_bound": {"value": 1.0, "measured": False,
                    "why": "net.scale_encoder_shape_bound: the encoder's shape term stays within +-1 on the shape "
                           "pre-activations (the default of the key)"},
    "param_groups": {"value": "structured", "measured": False,
                     "why": "train.param_groups: weight decay on the weight matrices of the encoder / MLP only; the "
                            "explicit core (shape per query, skips, loadings, the zero-initialised read-outs) is not "
                            "decayed but anchored (anchor_l2)"},
    "weight_decay": {"value": 0.05, "measured": False,
                     "why": "train.weight_decay under structured groups (the AdamW value of ViT / DeiT / Swin trainings; "
                            "the core's 0.01 applied to every tensor of a 3k-parameter model); " + NOT_MEASURED},
    "stage_a_epochs": {"value": 2, "measured": False,
                       "why": "train.stage_a_epochs: the explicit core is fitted first, alone; its solution is the epoch-0 "
                              "candidate of the full fit, so the sized network is kept only if it beats the explicit core "
                              "on the selection slice (the residual can never make the selected model worse there); "
                              + NOT_MEASURED},
    "anchor_l2": {"value": 0.001, "measured": False,
                  "why": "train.anchor_l2: the explicit blocks are anchored to the stage-A solution; for the encoder's "
                         "zero-initialised read-outs the anchor is 0, i.e. shrinkage towards the base model (the same "
                         "strength as train.rel_l2); " + NOT_MEASURED},
    "lr_max": {"value": 0.001, "measured": False,
               "why": "train.lr = min(the member's learning rate, lr_max); stage A keeps the member's rate "
                      "(train.stage_a_lr).  0.003 was measured for the 3k-parameter intraday core; AdamW trainings of "
                      "transformers of 1e6-1e7 parameters use 1e-4 ... 1e-3; " + NOT_MEASURED},
    "patience": {"value": 3, "measured": False,
                 "why": "train.patience: three epochs without a better selection score end a stage (the core: five); the "
                        "kept epoch is the best one either way.  In the pilot sweep the selection score of a sized "
                        "encoder worsened after its first epoch"},
}
POLICIES: dict[str, dict] = {"width": {**WIDTH, **_COMMON}, "balanced": {**BALANCED, **_COMMON}}
DEFAULT_POLICY = "width"
GOOD_FOR = {name: POLICIES[name]["allocation"]["why"] for name in ALLOCATIONS}


def policy_name(policy=None) -> str:
    """The allocation a ``policy`` argument names: ``None`` -> the default (``"width"``); a name; or a mapping of
    overrides whose ``"allocation"`` entry names it (default ``"width"``)."""
    if policy is None:
        name = DEFAULT_POLICY
    elif isinstance(policy, str):
        name = policy
    elif isinstance(policy, Mapping):
        name = policy.get("allocation", DEFAULT_POLICY)
    else:
        name = None
    if not isinstance(name, str) or name.strip().lower() not in ALLOCATIONS:
        raise SizingError(f"policy must be one of {ALLOCATIONS} (or a mapping of overrides with 'allocation'), got {policy!r}")
    return name.strip().lower()


def policy_values(policy=None) -> dict:
    """``{name: value}`` of the policy ``policy`` names (:func:`policy_name`) with its overrides applied.  An entry the
    policy does not have is refused; a mapping-valued entry (``depth_base``) is merged key by key."""
    name = policy_name(policy)
    table = POLICIES[name]
    out = {k: (dict(v["value"]) if isinstance(v["value"], dict) else v["value"]) for k, v in table.items()}
    for k, v in ({} if policy is None or isinstance(policy, str) else dict(policy)).items():
        if k == "allocation":
            continue
        if k not in out:
            raise SizingError(f"unknown entry {k!r} of policy {name!r} (known: {sorted(out)})")
        if isinstance(out[k], dict):
            if not isinstance(v, Mapping) or set(v) - set(out[k]):
                raise SizingError(f"policy entry {k!r} must be a mapping over {sorted(out[k])}")
            out[k].update(v)
        else:
            out[k] = v

    def number(key, lo, *, integer=False, lo_open=False):
        x = out[key]
        ok = not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) \
            and (float(x) > lo if lo_open else float(x) >= lo) and (not integer or int(x) == x)
        if not ok:
            raise SizingError(f"policy {key} must be {'an integer' if integer else 'a number'} "
                              f"{'>' if lo_open else '>='} {lo}, got {x!r}")

    for key in ("rel_hidden_default", "rel_layers_default", "patience"):
        number(key, 1, integer=True)
    for key in ("rel_depth_ref", "rel_bound", "tolerance"):
        number(key, 0.0, lo_open=True)
    number("rel_hidden_l2", 0.0)
    number("weight_decay", 0.0)
    number("rel_dropout", 0.0)
    if name == "width":
        number("mlp_layers", 0, integer=True)
        number("scale_dropout", 0.0)
        number("lr_width_ref", 0, integer=True)
        if not float(out["scale_dropout"]) < 1.0:
            raise SizingError("policy scale_dropout must be < 1")
    else:
        if out["encoder_kind"] not in ENCODER_KINDS:
            raise SizingError(f"policy encoder_kind must be one of {ENCODER_KINDS}, got {out['encoder_kind']!r}")
        number("mlp_share", 0.0)
        if not float(out["mlp_share"]) < 1.0:
            raise SizingError("policy mlp_share must be < 1")
        for key in ("depth_ref", "head_dim", "ff_ratio", "latents_per_width", "lr_max"):
            number(key, 0.0, lo_open=True)
        for key in ("heads_min", "latents_min", "latents_max"):
            number(key, 1, integer=True)
        number("stage_a_epochs", 0, integer=True)
        if int(out["latents_min"]) > int(out["latents_max"]):
            raise SizingError("policy latents_min must be <= latents_max")
    return out


def describe_policy(policy=None) -> dict:
    """A policy as data (JSON-able): ``{"allocation", "good_for", "entries": [{"name", "value", "default", "overridden",
    "measured", "why"}]}``."""
    name = policy_name(policy)
    vals = policy_values(policy)
    table = POLICIES[name]
    return {"allocation": name, "good_for": GOOD_FOR[name],
            "entries": [{"name": k, "value": vals[k], "default": table[k]["value"],
                         "overridden": vals[k] != table[k]["value"], "measured": bool(table[k]["measured"]),
                         "why": table[k]["why"]} for k in table]}


# =====================================================================================================================
# the planner
# =====================================================================================================================
def _round(x: float) -> int:
    """Round half up (deterministic, not banker's rounding)."""
    return int(math.floor(x + 0.5))


def _pow2_nearest(x: float) -> int:
    """The power of two nearest to ``x`` on the log scale (``x <= 1`` -> 1)."""
    return 1 if x <= 1.0 else 2 ** _round(math.log2(x))


def _depth(budget: float, base: float, per_doubling: float, ref: float) -> int:
    return max(1, _round(float(base) + float(per_doubling) * math.log2(max(float(budget), 1.0) / float(ref))))


def _enc_net(net: Mapping, **keys) -> dict:
    """``net`` with encoder keys set (their names without the ``scale_encoder_`` prefix)."""
    out = dict(net)
    for k, v in keys.items():
        out["scale_encoder" if k == "kind" else ("scale_encoder_" + k)] = v
    return out


def _enc_count(net: Mapping, dims: Mapping) -> int:
    return int(sum(encoder_parts(net, dims).values()))


def _widest_within(count_of, budget: int, lo: int, step: int = 1) -> int:
    """The largest ``w = lo + i * step`` with ``count_of(w) <= budget`` (``lo`` itself when even that is above it)."""
    if count_of(lo) > budget:
        return lo
    k_hi = 1
    while count_of(lo + step * k_hi) <= budget:                               # doubling search: no upper bound exists
        k_hi *= 2
    k_lo = k_hi // 2                                                          # count(k_lo) <= budget < count(k_hi)
    while k_hi - k_lo > 1:                                                    # bisection on the grid
        mid = (k_lo + k_hi) // 2
        if count_of(lo + step * mid) <= budget:
            k_lo = mid
        else:
            k_hi = mid
    return lo + step * k_lo


def _nearest_width(count_of, budget: int, lo: int, step: int = 1) -> int:
    """The width on the grid ``lo + i * step`` whose count is nearest ``budget`` (a tie goes to the smaller)."""
    w = _widest_within(count_of, budget, lo, step)
    return w if abs(count_of(w) - budget) <= abs(count_of(w + step) - budget) else w + step


def plan_encoder(budget: int, net: Mapping, dims: Mapping, pol: Mapping, *, lookback: int = 64) -> dict | None:
    """Encoder keys (names without the ``net.scale_encoder_`` prefix; ``kind`` = ``net.scale_encoder``) whose closed-form
    count is nearest ``budget``, under the BALANCED policy values ``pol``; ``None`` when no encoder at all is nearer to
    the budget than the smallest one.

    Transformer: depth from the depth rule; the width ``W*`` at which an encoder with ``Ff = ff_ratio W`` meets the
    budget; heads = the power of two nearest ``W* / head_dim``; width = a multiple of heads next to ``W*`` (of the three
    nearest, the one whose solved FFN ratio is closest to ``ff_ratio``); latents from the width; ``ff_dim`` = the integer
    that brings the count nearest the budget.  Other kinds: depth from the rule (a TCN at least as deep as its window
    needs), then the integer width nearest the budget."""
    kind = pol["encoder_kind"]
    shape = bool(pol["shape_path"])
    depth = _depth(budget, pol["depth_base"][kind], pol["depth_per_doubling"], pol["depth_ref"])
    base = {"kind": kind, "shape": shape}
    if kind == "transformer":
        ratio = float(pol["ff_ratio"])

        def latents_of(w: int) -> int:
            return int(min(max(_pow2_nearest(w * float(pol["latents_per_width"])), int(pol["latents_min"])),
                           int(pol["latents_max"])))

        def ideal(w: int) -> int:                        # the count with the FFN at its target ratio
            return _enc_count(_enc_net(net, **base, width=w, depth=depth, ff_dim=max(1, _round(ratio * w)),
                                       latents=latents_of(w)), dims)

        w_star = _nearest_width(ideal, budget, 2)
        heads = max(int(pol["heads_min"]), _pow2_nearest(w_star / float(pol["head_dim"])))
        best = None
        for mult in sorted({max(1, _round(w_star / heads) + i) for i in (-1, 0, 1)}):
            w = heads * mult
            fixed = _enc_net(net, **base, width=w, depth=depth, ff_dim=1, latents=latents_of(w))
            c1 = _enc_count(fixed, dims)                 # the count at ff_dim = 1; every further unit adds depth * (2 W + 1)
            unit = depth * (2 * w + 1)
            ff = max(1, 1 + _round((budget - c1) / unit))
            cand = {**base, "width": w, "depth": depth, "heads": heads, "ff_mult": max(1, _round(ratio)), "ff_dim": ff,
                    "latents": latents_of(w)}
            count = c1 + (ff - 1) * unit
            key = (abs(math.log(ff / (ratio * w))), w)
            if best is None or key < best[0]:
                best = (key, cand, count)
        keys, count = best[1], best[2]
    else:
        if kind == "tcn":                                # the receptive field must cover the window (Net refuses otherwise)
            field = (int(net.get("scale_encoder_kernel", 3)) - 1) * sum(int(x) for x in net["tcn_dilations"])
            depth = max(depth, int(math.ceil(max(int(lookback) - 1, 0) / max(field, 1))))

        def count_of(w: int) -> int:
            return _enc_count(_enc_net(net, **base, width=w, depth=depth), dims)

        w = _nearest_width(count_of, budget, 2)
        keys, count = {**base, "width": w, "depth": depth}, count_of(w)
    if abs(count - budget) >= abs(budget):               # nothing is at least as near as the smallest encoder
        return None
    n_res = depth if kind in ("tcn", "transformer") else depth - 1
    keys["drop_path"] = float(pol["drop_path"]) if depth >= 2 and n_res >= 1 else 0.0
    keys["dropout"] = float(pol["encoder_dropout"])
    keys["bound"] = float(pol["encoder_bound"])
    keys["shape_bound"] = float(pol["shape_bound"])
    return {"keys": keys, "count": int(count)}


def _rel_count(net: Mapping, dims: Mapping, hidden: int, layers: int) -> int:
    parts = xs_parts({**net, "rel": "xs", "rel_hidden": int(hidden), "rel_layers": int(layers)}, dims)
    return int(parts["xs.trunk"] + parts["xs.R"])


def plan_rel(rel_size, net: Mapping, dims: Mapping, pol: Mapping) -> dict | None:
    """Keys of the relational hidden term (``rel_hidden``, ``rel_layers``, ``rel_bound``, ``rel_dropout``) and its
    closed-form count (trunk + read-out); ``None`` = no hidden term (the default: the term is opt-in).

    ``rel_size``: ``None`` / ``"none"`` / 0 -> no hidden term; ``"default"`` -> the policy's modest block
    (``rel_hidden_default`` x ``rel_layers_default``); a width ``"w<N>"`` -> ``rel_hidden = N`` at
    ``rel_layers_default``; a parameter count -> the depth rule, then the width whose count is nearest it."""
    if rel_size is None or (isinstance(rel_size, str) and rel_size.strip().lower() == NONE):
        return None
    if isinstance(rel_size, str) and rel_size.strip().lower() == REL_DEFAULT:
        hidden, layers = int(pol["rel_hidden_default"]), int(pol["rel_layers_default"])
    elif isinstance(rel_size, (int, float)) and not isinstance(rel_size, bool) and rel_size == 0:
        return None
    else:
        size = parse_size(rel_size)
        if size == CORE:
            raise SizingError("rel_size must be 'none', a width such as 'w64' or a parameter count")
        if isinstance(size, str):
            hidden, layers = size_width(size), int(pol["rel_layers_default"])
        else:
            layers = _depth(size, pol["rel_depth_base"], pol["rel_depth_per_doubling"], pol["rel_depth_ref"])
            hidden = _nearest_width(lambda w: _rel_count(net, dims, w, layers), int(size), 1)
            if abs(_rel_count(net, dims, hidden, layers) - size) >= size:
                return None
    return {"keys": {"rel_hidden": int(hidden), "rel_layers": int(layers), "rel_bound": float(pol["rel_bound"]),
                     "rel_dropout": float(pol["rel_dropout"])}, "count": _rel_count(net, dims, hidden, layers)}


def _mlp_count(net: Mapping, dims: Mapping, hidden: int, layers: int) -> int:
    p = net_parts({**net, "scale_hidden": int(hidden), "scale_layers": int(layers), "scale_encoder": "none",
                   "rel": "none"}, dims)
    return int(p["scale_branch.mlp"] + p["scale_branch.out"])


def plan(variant: str, size, *, net: Mapping, dims: Mapping, policy=None, rel_size=None, lookback: int = 64) -> dict:
    """A size -> explicit ``net.*`` keys.

    ``variant``: ``"SELF"`` or ``"REL"``.  ``size`` (not ``"core"``): a width ``"w<N>"`` (``net.scale_hidden = N``; the
    width policy only) or a target parameter count of the SHARED core, i.e. of the SELF network (:func:`parse_size`).
    ``net``: the ``net`` section of the merged config of the UNSIZED profile (the core: no encoder, no relational hidden
    term; for REL with ``net.rel="xs"``).  ``dims``: :func:`make_dims`.  ``policy``: ``None`` / ``"width"`` /
    ``"balanced"`` / a mapping of overrides (:func:`policy_values`).  ``rel_size`` (REL only): the relational hidden
    term's own dial (:func:`plan_rel`).

    Width policy: ``net.scale_hidden`` is the width, or the integer whose network count is nearest the target at the
    policy's / profile's ``net.scale_layers``; ``net.scale_dropout`` travels with it.  Balanced policy: the core keeps its
    scale MLP (unless ``mlp_share > 0``) and the rest of the target goes to the scale encoder (:func:`plan_encoder`).
    A REL plan is the SELF plan of the same size plus the relational keys.

    Returns ``{"variant", "size", "allocation", "target" (the count target of the shared core, ``None`` for a width
    size), "base_params" (the closed-form count of the shared core), "deviation" / "within_tolerance" (``None`` for a
    width size), "rel_params" (the hidden term), "loading_params" (``xs.B``), "achieved" (the variant's whole network),
    "keys" (dotted ``net.*`` keys -> values), "core_params", "min_target", "parts", "blocks", "dims", "policy",
    "lookback"}``.  Every count is the closed form at ``dims``; the count of a built network is reported from the
    network.  :class:`SizingError`: a target below the unsized core, a width size under the balanced policy."""
    v = str(variant).strip().upper()
    if v not in ("SELF", "REL"):
        raise SizingError(f"variant must be SELF or REL, got {variant!r}")
    n = parse_size(size)
    if n == CORE:
        raise SizingError("plan() sizes a network; 'core' is the unsized profile itself")
    pol = policy_values(policy)
    alloc = pol["allocation"]
    dims = make_dims(None, **dims)
    core = {**net, "scale_encoder": "none", "scale_encoder_shape": False,
            "scale_encoder_loc": False, "scale_encoder_dir_feats": False, "rel_hidden": 0}
    if v == "REL" and core.get("rel") != "xs":
        raise SizingError("a REL plan needs the REL core (net.rel='xs')")
    if v == "SELF" and core.get("rel", "none") != "none":
        raise SizingError("a SELF plan needs the SELF core (net.rel='none')")
    self_core = {**core, "rel": "none"}
    c_self = net_count(self_core, dims)                               # the unsized shared core
    keys: dict = {}
    target = None
    if isinstance(n, str):                                            # a width size
        if alloc != "width":
            raise SizingError(f"the width size {n!r} belongs to the width policy (policy='balanced' takes a parameter "
                              "count)")
        layers = int(pol["mlp_layers"]) or int(net["scale_layers"])
        keys["scale_hidden"] = size_width(n)
    else:
        target = int(n)
        if target < c_self:
            raise SizingError(f"target {target} is below the unsized core of this member ({c_self} parameters): the "
                              "smallest network is size='core'")
        if alloc == "width":
            layers = int(pol["mlp_layers"]) or int(net["scale_layers"])
            fixed = c_self - _mlp_count(self_core, dims, int(net["scale_hidden"]), int(net["scale_layers"]))
            keys["scale_hidden"] = _nearest_width(lambda h: fixed + _mlp_count(self_core, dims, h, layers), target, 1)
        else:
            layers = int(net["scale_layers"])
            sized = dict(self_core)
            budget = target - c_self
            if float(pol["mlp_share"]) > 0.0 and budget > 0:
                want = _mlp_count(self_core, dims, int(net["scale_hidden"]), layers) + _round(float(pol["mlp_share"]) * budget)
                keys["scale_hidden"] = _nearest_width(lambda h: _mlp_count(self_core, dims, h, layers), want,
                                                      max(1, int(net["scale_hidden"])))
                sized["scale_hidden"] = keys["scale_hidden"]
                budget = target - net_count(sized, dims)
            ep = plan_encoder(int(budget), sized, dims, pol, lookback=lookback) if budget > 0 else None
            if ep is not None:
                keys.update({("scale_encoder" if k == "kind" else "scale_encoder_" + k): val for k, val in ep["keys"].items()})
    if alloc == "width":
        if layers != int(net["scale_layers"]):
            keys["scale_layers"] = layers
        keys["scale_dropout"] = float(pol["scale_dropout"])
    base_params = net_count({**self_core, **keys}, dims)
    rel_params = 0
    if v == "REL":
        rp = plan_rel(rel_size, core, dims, pol)
        if rp is not None:
            keys.update(rp["keys"])
            rel_params = int(rp["count"])
    elif plan_rel(rel_size, core, dims, pol) is not None:
        raise SizingError("rel_size belongs to variant REL")
    parts = net_parts({**core, **keys}, dims)
    achieved = int(sum(parts.values()))
    dev = None if target is None else (base_params - target) / target
    return {"variant": v, "size": size_tag(n), "allocation": alloc, "target": target, "base_params": int(base_params),
            "deviation": dev, "within_tolerance": None if dev is None else bool(abs(dev) <= float(pol["tolerance"])),
            "rel_params": int(rel_params), "loading_params": int(parts.get("xs.B", 0)), "achieved": achieved,
            "keys": {f"net.{k}": val for k, val in sorted(keys.items())}, "core_params": int(c_self),
            "min_target": int(c_self), "parts": parts, "blocks": blocks_of(parts), "dims": dims, "policy": pol,
            "lookback": int(lookback)}


def rel_train_keys(policy=None, *, keys: Mapping | None = None) -> dict:
    """The ``train.*`` key that travels with the relational hidden term: ``train.rel_hidden_l2`` (the read-out's ridge in
    the relational stage) when the plan's keys hold a hidden term, else nothing."""
    if int((keys or {}).get("net.rel_hidden", 0)) <= 0:
        return {}
    return {"train.rel_hidden_l2": float(policy_values(policy)["rel_hidden_l2"])}


def regularisation_keys(policy=None, *, lr: float, keys: Mapping | None = None) -> dict:
    """The ``train.*`` keys that travel with a sized network (the ``net.*`` regularisers -- the MLP's dropout, encoder
    dropout, stochastic depth, the bounds -- are among the plan's keys).  ``lr``: the member's learning rate; ``keys``:
    the plan's keys (the width policy's learning-rate rule reads ``net.scale_hidden``).

    Width policy: structured parameter groups with their weight decay, the patience, and the learning-rate rule
    ``lr * min(1, lr_width_ref / net.scale_hidden)``.  Balanced policy: structured groups and weight decay, the staged
    fit with the anchor on the explicit blocks (the member's rate stays the stage-A rate), ``min(lr, lr_max)`` and the
    patience."""
    pol = policy_values(policy)
    out = {"train.param_groups": str(pol["param_groups"]), "train.weight_decay": float(pol["weight_decay"]),
           "train.patience": int(pol["patience"])}
    if pol["allocation"] == "width":
        hidden = int((keys or {}).get("net.scale_hidden", 0))
        ref = int(pol["lr_width_ref"])
        out["train.lr"] = float(lr) * (min(1.0, ref / hidden) if ref > 0 and hidden > 0 else 1.0)
        return out
    staged = int(pol["stage_a_epochs"]) > 0
    out.update({"train.stage_a_epochs": int(pol["stage_a_epochs"]), "train.lr": min(float(lr), float(pol["lr_max"])),
                "train.stage_a_lr": float(lr) if staged else 0.0,
                "train.anchor_l2": float(pol["anchor_l2"]) if staged else 0.0})   # no stage A: nothing to anchor to
    return out
