"""Release identity of the two LATVORA-1 models (```` section 5; phase 0: the guard).

The repository is being reduced to LATVORA-1-SELF and LATVORA-1-REL.  This file pins what "the two models did not change"
means, so that every later phase can show it:

A. THE NETWORKS (no data, no training).  Both variants x the bar sizes 60 / 300 / 900 / 3600 / 86400 s (300 s: a bar size
   without a versioned profile file) x three sizes -- the measured core, one width size (``w1024``) and one encoder
   allocation (``balanced``, a latent-query transformer); for REL the two sized networks also carry the relational hidden
   term (L36).  At 3600 s four more: the core with a finer store bound by path (L26) and by role (L35,
   ``external=True``), the ``summary`` encoder (the second encoder kind that is kept) and the core REL with the hidden
   term.  Per network, built the way a training builds it (``profiles.profile_config`` -> ``trainer.net_config_from`` ->
   ``torch.manual_seed(train.seed)`` -> ``trainer.build_net``):

   * the parameter names and shapes in CONSTRUCTION order (``load_state_dict(strict=True)`` and the optimiser's
     parameter order follow it), the number of tensors and of parameters;
   * a digest of the seeded initial tensors;
   * a digest of the forward outputs (``logits``, ``mu``, ``sigma``, ``scale_mult``, ``n_pooled``, the selection method)
     on a fixed batch AFTER every parameter was filled from a generator seeded with the parameter's own name -- the
     zero-initialised blocks (the scale MLP's read-out, the encoder's outputs, the loadings, the location weight) would
     otherwise hide: a 2 x 32 and a 2 x 1024 network give the same outputs at initialisation.  Once in inference mode and
     once in training mode (dropout and stochastic depth drawn from a fixed seed).

B. TRAININGS (CPU, ``train.deterministic``, fixed synthetic stores held in memory, through the facade ``rmf.latvora``):
   the hourly SELF member; the daily SELF member with event-time anchors on a multi-market panel; the relational stage
   on both (daily: one market admitted by the forward gate, one rejected, one unsupported; hourly: nothing admitted, so
   the REL tensors are the SELF tensors plus zeros); one incremental update; one staged fit (the encoder allocation);
   the hourly member with a finer store bound by path (L26) and by role (L35; ``external=True``: artifact schema v2,
   range scope).  Per run: the store's data version, the number of parameters, digests of the artifact's tensors, of the
   last checkpoint's raw and averaged weights, per-epoch losses and selection scores, and a fixed set of forecasts.
   Configuration and support remain exact. Compare learned quantities to the historical arrays in their native units.

The parameter and forward digests in A remain pinned. The historical B digests authenticate the synthetic reference
captured from 9c5f211, before the stable likelihood and score arithmetic in 95fa32b. Replay uses the legacy SELF
checkpoint layout, which preserves the shared query and peer-augmentation generator. Fresh fits exercise the current
admission contracts. The loaded artifact and the report must agree on the exact ID.

The golden values are the arithmetic of the repository's measurement machine (CPU; torch of ``the repository root.venv``), like the
model id golden of ``test_records.py``.  They were taken with this file itself: ``python rmf/tests/test_release_identity.py``
prints the tables (nothing is written into the repository).  Measured when they were taken: two processes
print the same tables; the 34 network entries are the same with 16 threads and without the deterministic switches as
with one thread; changing any single parameter tensor of any of the 34 filled networks changes its inference digest (no
tensor is hidden from it); between 67 % and 100 % of the (row, query) cells of an entry are off the clamp of the scale
term.  Digests are the first 16 hex digits of a SHA-256.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import zlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

if __name__ == "__main__":                      # run as a script (taking the golden values): the package as pytest finds it
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf import features as FEAT
from rmf import latvora as L
from rmf import profiles as P
from rmf import trainer
from rmf.artifact import load_artifact
from rmf.bars import validate_bars
from rmf.config import iso_to_ns
from rmf.features import FeatureConfig
from rmf.ids import CATEGORY_FIELDS, MetaTable
from rmf.sampler import DataConfig
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

HOUR, DAY = 3600.0, 86400.0
DAY_NS, HOUR_NS = 86_400 * 10 ** 9, 3_600 * 10 ** 9
T0 = iso_to_ns("2015-01-01T00:00:00+00:00")
OUT = ("logits", "mu", "sigma", "scale_mult")
REFERENCE = Path(__file__).with_name("fixtures") / "release_identity_9c5f211.npz"
LIFECYCLE_REFERENCE = REFERENCE.with_name("lifecycle_reference_9c5f211.npz")
ARRAY_KEYS = {"last", "ema", "tensors"}
NUMERIC_KEYS = ARRAY_KEYS | {"report", "trace", "rows", "blocks", "model_id", "direction_brier"}


def sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def tensor_digest(tensors, order=None) -> str:
    """Digest of named tensors (numpy arrays or torch tensors): name, dtype, shape and bytes, in ``order`` (default: by
    name)."""
    parts = []
    for name in (sorted(tensors) if order is None else order):
        a = tensors[name]
        a = np.ascontiguousarray(a.detach().cpu().numpy() if torch.is_tensor(a) else a)
        parts += [name, a.dtype.str, a.shape, a.tobytes()]
    return sha(*parts)


def number_digest(obj) -> str:
    """Digest of a JSON-able structure of numbers (floats by ``repr``: exact)."""
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=True))


def reference_tensors(reference, name: str, kind: str) -> dict:
    prefix = f"{name}/{kind}/"
    return {key[len(prefix):]: reference[key] for key in reference.files if key.startswith(prefix)}


def assert_reference_tensors(actual, expected) -> None:
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        observed = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        assert observed.shape == expected[key].shape and observed.dtype == expected[key].dtype, key
        # Float32 neural tensors get a fixed absolute bound. Stage C's
        # independently optimized coefficient grid has a separate bound.
        atol = 5e-4 if key == "xs.B" else 1e-6
        np.testing.assert_allclose(observed, expected[key], rtol=0., atol=atol, err_msg=key)


class _LegacyCheckpointReady(Exception):
    pass


def _train_from_legacy_self_checkpoint(train, config, out_dir, **kwargs):
    if config["net"]["mode"] != "self" or config["net"]["family"] == "A" or kwargs.get("resume", False):
        return train(config, out_dir, **kwargs)

    def checkpoint_before_updates(run):
        if not run.last_path.is_file():
            trainer._save_ckpt(run, run.last_path)
        for path in (run.last_path, run.best_path):
            if path.is_file():
                checkpoint = torch.load(path, weights_only=True)
                assert checkpoint.pop("isolated_self_batches") is True
                torch.save(checkpoint, path)
        raise _LegacyCheckpointReady

    hooks = dict(kwargs.get("hooks") or {})
    with pytest.raises(_LegacyCheckpointReady):
        train(config, out_dir, **{**kwargs, "hooks": {**hooks, "fit_start": checkpoint_before_updates}})
    return train(config, out_dir, **{**kwargs, "resume": True})


@contextlib.contextmanager
def legacy_self_checkpoint_replay():
    """Resume historical test fits from the pre-isolation checkpoint layout."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trainer, "train", partial(_train_from_legacy_self_checkpoint, trainer.train))
        yield


NOT_NUMBERS = ("seconds", "wall_s", "duration_s", "model_id")       # wall clock; an id (it moves at the identity cut)


def numbers(obj):
    """The numbers of a report: ``obj`` without the keys :data:`NOT_NUMBERS` and without free text (a string of more than
    24 characters: a description, not a value), recursively."""
    if isinstance(obj, dict):
        return {k: numbers(v) for k, v in obj.items() if k not in NOT_NUMBERS and not (isinstance(v, str) and len(v) > 24)}
    if isinstance(obj, (list, tuple)):
        return [numbers(v) for v in obj]
    return obj


@contextlib.contextmanager
def deterministic_cpu():
    """The switches a deterministic CPU training sets (``trainer.prepare_run``), restored afterwards."""
    threads = torch.get_num_threads()
    was, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(was, warn_only=warn)


# =====================================================================================================================
# A. the networks
# =====================================================================================================================
BARS = (60.0, 300.0, 900.0, 3600.0, 86400.0)
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-10T00:00:00+00:00",
         "validation_start": "2015-02-10T00:00:00+00:00", "validation_end": "2015-02-24T00:00:00+00:00"}
# the three sizes of every member: the profile arguments per variant
SIZES = {
    "core": {"SELF": {}, "REL": {}},
    "w1024": {"SELF": {"size": "w1024"}, "REL": {"size": "w1024", "rel_size": "default"}},
    "enc40k": {"SELF": {"size": 40_000, "policy": "balanced"},
               "REL": {"size": 40_000, "policy": "balanced", "rel_size": "w16"}},
}
FINE = {900.0: "release-identity-fine"}
# four more at 3600 s: (variant, name) -> profile arguments
MORE = {
    ("SELF", "core_rv"): {"sources": FINE},                                    # L26: + 4 query scalars
    ("SELF", "core_ladder"): {"sources": FINE, "external": True},              # L35: + 7 query scalars; the external keys
    ("SELF", "summary40k"): {"size": 40_000, "policy": {"allocation": "balanced", "encoder_kind": "summary"}},
    ("REL", "core_relblock"): {"rel_size": "default"},                         # L36 on the measured core
}
NETS = [(v, b, s) for v in P.VARIANTS for b in BARS for s in SIZES] + [(v, HOUR, s) for v, s in MORE]
# the vocabulary the networks are built for: two asset classes, three markets (+ UNKNOWN each)
VOCAB = {"asset_class": ["crypto", "equity"], "quote_currency": ["USD"], "calendar_id": ["XA", "XB", "XC"],
         "volume_kind": ["base"], "price_adjustment": ["none"]}
assert tuple(VOCAB) == tuple(CATEGORY_FIELDS)
DIMS = {"n_groups": len(VOCAB["calendar_id"]) + 1, "n_classes": len(VOCAB["asset_class"]) + 1}
ROWS = 24


def net_id(key) -> str:
    return f"{key[0]}-{key[1]:g}-{key[2]}"


def member(variant: str, bar: float, size: str):
    """``(config, NetConfig, Net)`` of one grid entry, built as ``trainer.prepare_fit`` builds a run's network."""
    kw = dict(SIZES[size][variant] if size in SIZES else MORE[(variant, size)])
    entry = {"name": "P-ID", "path": "release-identity", "bar_seconds": bar}
    if "sources" in kw:
        entry["sources"] = [{"bar_seconds": f, "path": p} for f, p in kw.pop("sources").items()]
    cfg = P.profile_config(variant, bar, panels=[entry], split=SPLIT, dims=DIMS, **kw)
    fcfg = FeatureConfig.from_config(cfg)
    ncfg = trainer.net_config_from(cfg["net"], SimpleNamespace(vocab=VOCAB), n_features=fcfg.n_features, n_q=fcfg.n_q,
                                   slot_season=bool(fcfg.slot_season))
    torch.manual_seed(int(cfg["train"]["seed"]))
    net = trainer.build_net(ncfg, DataConfig.from_config(cfg), cfg, torch.device("cpu"))
    return cfg, ncfg, net


def _gen(name: str) -> torch.Generator:
    return torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")))


def fixed_batch(cfg, ncfg, rows: int = ROWS) -> dict:
    """The keys a release network reads, each from a generator seeded with the key's name (so one key's values do not
    depend on another key's shape): the target block, the queries = the member's own evaluation grid, the slot factor of
    an intraday member, the same-market statistics of a REL member (a third of the rows below ``net.rel_min_peers``, with
    zero statistics there as the sampler writes them) and the target's pair series of the location shift (L25)."""
    lookback, n_pair = int(cfg["data"]["lookback"]), int(cfg["data"]["pair_window"])
    dh = torch.tensor(cfg["data"]["eval_dh"], dtype=torch.float32)
    q = dh.shape[0]
    mask = torch.rand(rows, lookback, generator=_gen("tgt_mask")) > 0.1
    mask[:, -1] = True
    queries = dh.unsqueeze(0).expand(rows, q, 2).contiguous()
    out = {
        "tgt_x": torch.randn(rows, lookback, int(ncfg.n_features), generator=_gen("tgt_x")).clamp_(-4.0, 4.0),
        "tgt_mask": mask,
        "tgt_q": 0.5 * torch.randn(rows, int(ncfg.n_q), generator=_gen("tgt_q")),
        "tgt_cat": torch.stack([torch.randint(0, int(v), (rows,), generator=_gen(f"tgt_cat{i}"))
                                for i, v in enumerate(ncfg.cat_vocab_sizes)], dim=1),
        "queries": queries,
        "tgt_scale_state": 0.3 * torch.randn(rows, generator=_gen("tgt_scale_state")),
        "scale": 0.01 * torch.sqrt(queries[..., 1]),
    }
    if ncfg.slot_season:
        out["tgt_slot_g"] = 0.1 * torch.randn(rows, q, generator=_gen("tgt_slot_g"))
    if ncfg.rel == "xs":
        xs_n = torch.randint(0, 3 * int(ncfg.rel_min_peers), (rows,), generator=_gen("xs_n")).to(torch.int32)
        xs = 0.5 * torch.randn(rows, len(ncfg.rel_stats), generator=_gen("xs_stat"))
        out["xs_n"] = xs_n
        out["xs_stat"] = torch.where((xs_n >= int(ncfg.rel_min_peers)).unsqueeze(-1), xs, torch.zeros(()))
    obs = torch.rand(rows, n_pair, generator=_gen("tgt_pair_obs")) > 0.05
    out["tgt_pair_obs"] = obs
    out["tgt_pair_z"] = torch.where(obs, torch.randn(rows, n_pair, generator=_gen("tgt_pair_z")), torch.zeros(()))
    return out


def fill(net) -> None:
    """Every parameter from a generator seeded with its own name.  The spread follows the tensor's largest dimension, so
    that a wide layer does not drive every row to the clamp of the scale term (the digest must see the blocks)."""
    with torch.no_grad():
        for name, p in net.named_parameters():
            std = 0.1 if p.dim() < 2 else 0.5 / float(max(p.shape)) ** 0.5
            p.copy_(std * torch.randn(p.shape, generator=_gen(name)))


def output_digest(net, batch) -> str:
    out = net(batch)
    return sha(tensor_digest({k: out[k] for k in OUT}), tensor_digest({"n_pooled": out["diag"]["n_pooled"]}),
               out["diag"]["selection_method"])


def measure_net(key) -> dict:
    """The identity of one grid entry (module docstring, A)."""
    with deterministic_cpu():
        cfg, ncfg, net = member(*key)
        state = net.state_dict()
        names = [[n, list(t.shape)] for n, t in state.items()]
        assert [n for n, _ in names] == [n for n, _ in net.named_parameters()]         # no buffers: parameters only
        got = {"n_params": int(net.n_params()), "n_tensors": len(names), "names": sha(json.dumps(names)),
               "initial": tensor_digest(state, order=list(state))}
        fill(net)
        batch = fixed_batch(cfg, ncfg)
        with torch.no_grad():
            net.eval()
            out = net(batch)
            got["eval"] = output_digest(net, batch)
            net.train()
            torch.manual_seed(20261113)                    # the dropout / stochastic-depth draws of one training forward
            got["train"] = output_digest(net, batch)
        # the digest is informative: finite outputs, and the scale term is not at its clamp everywhere
        assert all(bool(torch.isfinite(out[k]).all()) for k in OUT), key
        free = (out["scale_mult"].log().abs() < float(ncfg.sigma_term_clip) - 1e-4).float().mean()
        assert float(free) > 0.5, (key, float(free))
    return got


# (parameters, tensors, names + shapes, initial tensors, outputs in inference mode, outputs in training mode)
NET_FIELDS = ("n_params", "n_tensors", "names", "initial", "eval", "train")
GOLDEN_NETS: dict = {
    'SELF-60-core': (2841, 13, '530c25c0e72a7264', '4dd7851b6d4cd422', 'a0a9102fe9530c60', 'a0a9102fe9530c60'),
    'SELF-60-w1024': (1088089, 13, '8f3e7b54cef5f77d', '61f1b1a2d923d95e', '9c4aef7565a080a8', 'dfa1ba44f2afa1ea'),
    'SELF-60-enc40k': (39988, 48, '8c3d3bda648d7bef', '6b2ddd284d69071d', 'f02416533b8ee5b9', '7d3791872a7143c1'),
    'SELF-300-core': (2841, 13, '530c25c0e72a7264', '4dd7851b6d4cd422', 'c494b8d3a2de4f1c', 'c494b8d3a2de4f1c'),
    'SELF-300-w1024': (1088089, 13, '8f3e7b54cef5f77d', '61f1b1a2d923d95e', '82bc9f7c5bb03218', 'd75fdf9e9ceb4f3a'),
    'SELF-300-enc40k': (39988, 48, '8c3d3bda648d7bef', '6b2ddd284d69071d', '596ba5f8bacf6875', '1408c68f52d4d86d'),
    'SELF-900-core': (2841, 13, '530c25c0e72a7264', '4dd7851b6d4cd422', 'dfcb405d8fe63f8f', 'dfcb405d8fe63f8f'),
    'SELF-900-w1024': (1088089, 13, '8f3e7b54cef5f77d', '61f1b1a2d923d95e', 'ffee7d47326ee4c3', '367e153378f4577f'),
    'SELF-900-enc40k': (39988, 48, '8c3d3bda648d7bef', '6b2ddd284d69071d', 'd9bd3693057662c4', '35b76b422b1cc806'),
    'SELF-3600-core': (2841, 13, '530c25c0e72a7264', '4dd7851b6d4cd422', 'f0fd2989fd365826', 'f0fd2989fd365826'),
    'SELF-3600-w1024': (1088089, 13, '8f3e7b54cef5f77d', '61f1b1a2d923d95e', '80ab6697124bf738', '562fe6097574fb80'),
    'SELF-3600-enc40k': (39988, 48, '8c3d3bda648d7bef', '6b2ddd284d69071d', '69c276cdaf2a8cd5', '866089ac503bce02'),
    'SELF-86400-core': (2640, 12, '2ab82b8eccb4a1d4', 'ff7ebbc817e07550', '9a237462fa02e863', '9a237462fa02e863'),
    'SELF-86400-w1024': (1083920, 12, '9b35ef01668d29f9', '09ccd20af299376d', '18a3af1d159a1ecc', '7c73b66519317eaf'),
    'SELF-86400-enc40k': (39967, 47, '96b8045ec14fdac0', '2c10da07e710e639', '4ab555322ee4cd00', '7a2770863afa2f59'),
    'REL-60-core': (2921, 14, 'bec10873c7dba088', 'f26731c10f73856f', '6bd6c2ef7ace1fdb', '6bd6c2ef7ace1fdb'),
    'REL-60-w1024': (1095913, 23, '16ca677d7cf9f5dd', 'ed4e8ca1efcff74a', '7e9aba60e1d2e0a5', 'c5b96101165039e6'),
    'REL-60-enc40k': (41236, 58, 'dd8f2ecb227948d8', 'f4a4303f004fc5e2', '96b8258b03d5ab97', '73516c100a21c0cf'),
    'REL-300-core': (2921, 14, 'bec10873c7dba088', 'f26731c10f73856f', '66a611d7748fd260', '66a611d7748fd260'),
    'REL-300-w1024': (1095913, 23, '16ca677d7cf9f5dd', 'ed4e8ca1efcff74a', '6034e852817de9d5', '332a3f7d0e454edc'),
    'REL-300-enc40k': (41236, 58, 'dd8f2ecb227948d8', 'f4a4303f004fc5e2', 'f523d7ca9333f2ef', 'aa8de95df58960e2'),
    'REL-900-core': (2921, 14, 'bec10873c7dba088', 'f26731c10f73856f', '8b80e5bf823b08ab', '8b80e5bf823b08ab'),
    'REL-900-w1024': (1095913, 23, '16ca677d7cf9f5dd', 'ed4e8ca1efcff74a', 'dab9a39093c69391', 'a06b77e7ff8ae79f'),
    'REL-900-enc40k': (41236, 58, 'dd8f2ecb227948d8', 'f4a4303f004fc5e2', '7f0643ed0cf05c5a', '36d22bff58f0aa42'),
    'REL-3600-core': (2921, 14, 'bec10873c7dba088', 'f26731c10f73856f', '76d1cc1538c4f8cd', '76d1cc1538c4f8cd'),
    'REL-3600-w1024': (1095913, 23, '16ca677d7cf9f5dd', 'ed4e8ca1efcff74a', 'a2e708d054f3c75c', '32d92d85938dc228'),
    'REL-3600-enc40k': (41236, 58, 'dd8f2ecb227948d8', 'f4a4303f004fc5e2', 'db01c9b1e7e6e453', '04910fe57272dbc5'),
    'REL-86400-core': (2720, 13, '87170b72d4f9ab81', '08aae3459950a721', 'abd098dd20571744', 'abd098dd20571744'),
    'REL-86400-w1024': (1091488, 22, 'a121142e3e6b7ec3', '35ed36bb444a7c2e', '2cf103a69e787fbb', '8c41a47133c4a2dc'),
    'REL-86400-enc40k': (41151, 57, 'f186c4dcdc78d0a6', 'a82d0d43ec334731', '0c27d935b57ccf5b', 'ad97ee4b345b0da2'),
    'SELF-3600-core_rv': (3037, 13, 'e6cb78c33b79ab1d', '359adcda3ec92dea', '780cf2cf4ff9fdbc', '780cf2cf4ff9fdbc'),
    'SELF-3600-core_ladder': (3184, 13, '9fc17ea40f94c5a8', '859bb2e946b125e4', '6c5319531fd16a5d', '6c5319531fd16a5d'),
    'SELF-3600-summary40k': (40191, 23, '814564b6909a2f28', '265c4a1cb2c1c44d', 'abe5cc2d61066a99', 'b9e5b021283930e6'),
    'REL-3600-core_relblock': (10665, 23, '33cf3afbf1e71b6d', '4a1cdc0fee701a4a', '4c1bf9847ea909c8', '04e02468dfb393d6'),
}
# the tensors of the measured core, in construction order (readable form of the "names" digest of four entries)
CORE_TENSORS = {
    'SELF-3600': [
        ["head.shape_state_w", [12, 12]], ["head.shape_state_b", [12]], ["head.shape_lin.weight", [12, 18]],
        ["head.shape_lin.bias", [12]], ["scale_branch.skip_w", [27, 5]], ["scale_branch.slot_w", [5]],
        ["scale_branch.mlp.0.weight", [32, 35]], ["scale_branch.mlp.0.bias", [32]],
        ["scale_branch.mlp.2.weight", [32, 32]], ["scale_branch.mlp.2.bias", [32]],
        ["scale_branch.out.weight", [1, 32]], ["scale_branch.out.bias", [1]], ["loc_own.own_weight", [4, 19]]
    ],
    'SELF-86400': [
        ["head.shape_state_w", [8, 12]], ["head.shape_state_b", [12]], ["head.shape_lin.weight", [12, 18]],
        ["head.shape_lin.bias", [12]], ["scale_branch.skip_w", [23, 5]], ["scale_branch.mlp.0.weight", [32, 31]],
        ["scale_branch.mlp.0.bias", [32]], ["scale_branch.mlp.2.weight", [32, 32]],
        ["scale_branch.mlp.2.bias", [32]], ["scale_branch.out.weight", [1, 32]], ["scale_branch.out.bias", [1]],
        ["loc_own.own_weight", [4, 19]]
    ],
    'REL-3600': [
        ["head.shape_state_w", [12, 12]], ["head.shape_state_b", [12]], ["head.shape_lin.weight", [12, 18]],
        ["head.shape_lin.bias", [12]], ["scale_branch.skip_w", [27, 5]], ["scale_branch.slot_w", [5]],
        ["scale_branch.mlp.0.weight", [32, 35]], ["scale_branch.mlp.0.bias", [32]],
        ["scale_branch.mlp.2.weight", [32, 32]], ["scale_branch.mlp.2.bias", [32]],
        ["scale_branch.out.weight", [1, 32]], ["scale_branch.out.bias", [1]], ["loc_own.own_weight", [4, 19]],
        ["xs.B", [4, 4, 5]]
    ],
    'REL-86400': [
        ["head.shape_state_w", [8, 12]], ["head.shape_state_b", [12]], ["head.shape_lin.weight", [12, 18]],
        ["head.shape_lin.bias", [12]], ["scale_branch.skip_w", [23, 5]], ["scale_branch.mlp.0.weight", [32, 31]],
        ["scale_branch.mlp.0.bias", [32]], ["scale_branch.mlp.2.weight", [32, 32]],
        ["scale_branch.mlp.2.bias", [32]], ["scale_branch.out.weight", [1, 32]], ["scale_branch.out.bias", [1]],
        ["loc_own.own_weight", [4, 19]], ["xs.B", [4, 4, 5]]
    ],
}


def test_the_grid_holds_both_variants_every_bar_size_and_three_sizes():
    assert set(P.RELEASE_BARS).intersection(BARS) == set(BARS) - {300.0}
    assert {(v, b, s) for v, b, s in NETS if s in SIZES} == {(v, b, s) for v in ("SELF", "REL") for b in BARS for s in SIZES}
    assert sorted(GOLDEN_NETS) == sorted(net_id(k) for k in NETS) and len(NETS) == 34


@pytest.mark.parametrize("key", NETS, ids=net_id)
def test_network_names_shapes_initial_tensors_and_outputs_are_the_pinned_ones(key):
    got = measure_net(key)
    assert tuple(got[k] for k in NET_FIELDS) == GOLDEN_NETS[net_id(key)]


@pytest.mark.parametrize("key", sorted(CORE_TENSORS))
def test_the_measured_core_has_exactly_these_tensors_in_this_order(key):
    variant, bar = key.split("-")
    _, _, net = member(variant, float(bar), "core")
    assert [[n, list(t.shape)] for n, t in net.state_dict().items()] == CORE_TENSORS[key]


# =====================================================================================================================
# B. trainings
# =====================================================================================================================
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 400, "net.rel_min_peers": 3}
H_SPLIT = SPLIT                                                             # the hourly store: 2015-01-01 .. 2015-03-04
H_NEW = ("2015-02-24T00:00:00+00:00", "2015-03-03T00:00:00+00:00")          # the update's new bars
H_STAGED = {"train_start": "2015-02-02T00:00:00+00:00", "train_end": "2015-02-10T00:00:00+00:00",
            "validation_start": "2015-02-10T00:00:00+00:00", "validation_end": "2015-02-13T00:00:00+00:00"}
D_SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2016-02-01T00:00:00+00:00",
           "validation_start": "2016-02-01T00:00:00+00:00", "validation_end": "2016-06-01T00:00:00+00:00"}
B_SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-01-22T00:00:00+00:00",
           "validation_start": "2015-01-22T00:00:00+00:00", "validation_end": "2015-01-30T00:00:00+00:00"}
H_ASOF, D_ASOF, B_ASOF = "2015-02-23T12:00:00+00:00", "2016-05-27T22:00:00+00:00", "2015-01-29T12:00:00+00:00"
THRESHOLD_BPS = 25.0
# daily markets: streams, close hour (UTC), one common log-variance factor (else one per stream), first bar (day)
MARKETS = {"XA": dict(n=7, close_h=21, common=True, first=0), "XB": dict(n=7, close_h=15, common=False, first=0),
           "XT": dict(n=3, close_h=3, common=True, first=330)}
N_DAYS = 560
ROW_KEYS = ("target_stream", "d", "h", "status", "n_context_pooled", "selection_method", "reference_price",
            "expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
            "interval", "return_std_bps", "distribution")


def _build(frames, recs, name) -> Store:
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=name)


def _syn(kind, n_streams, n_bars, bar, seed, prefix, calendar, **kw):
    bars, inst = make_synthetic_bars(kind, n_streams, n_bars, bar, seed, prefix=prefix, **kw)
    for r in inst["instruments"]:
        r["calendar_id"] = calendar
    return bars, inst["instruments"]


def hourly_store(n_bars: int = 1500) -> Store:
    """Two markets: XA six streams with a common volatility regime and 2 % missing bars, XB two streams (fewer than the
    relational term's peers and rows: an unsupported market)."""
    a, ra = _syn("regime", 6, n_bars, HOUR, 5, "HA", "XA", missing_fraction=0.02)
    b, rb = _syn("null", 2, n_bars, HOUR, 6, "HB", "XB")
    return _build([a, b], ra + rb, "id-hourly")


def bound_stores(n_bars: int = 800) -> tuple[Store, Store]:
    """A small hourly store and a 15-minute store of the same instruments (the pair of the L26 / L35 bindings)."""
    h, rh = _syn("regime", 4, n_bars, HOUR, 21, "HC", "XA", missing_fraction=0.02)
    f, rf = _syn("regime", 4, 4 * n_bars, 900.0, 22, "HC", "XA", missing_fraction=0.02)
    return _build([h], rh, "id-bound"), _build([f], rf, "id-fine")


def _ar1(rng, n: int, phi: float, eta: float) -> np.ndarray:
    out, x, e = np.empty(n), 0.0, rng.standard_normal(n)
    for t in range(n):
        x = phi * x + eta * e[t]
        out[t] = x
    return out


def daily_store(seed: int = 7, phi: float = 0.97, eta: float = 0.4) -> Store:
    """Three markets with different closing hours (so event-time anchors differ from close anchors).  XA: one persistent
    log-variance factor common to its streams -- the peers' squared returns carry it far better than a stream's own
    history (a relational gain at every horizon: the forward gate admits the market); XB: the same law, but one factor per
    stream (nothing in the peers: rejected); XT: three streams that start late (too few rows and peers: unsupported)."""
    rng = np.random.default_rng(seed)
    frames, recs = [], []
    for cal, m in MARKETS.items():
        common = _ar1(rng, N_DAYS, phi, eta)
        for j in range(m["n"]):
            logvar = common if m["common"] else _ar1(rng, N_DAYS, phi, eta)
            sd = 0.01 * np.exp(0.3 * rng.standard_normal()) * np.exp(0.5 * logvar)
            c = 100.0 * np.exp(np.cumsum(sd * rng.standard_normal(N_DAYS)))
            o = np.concatenate([[100.0], c[:-1]])
            wig = np.abs(rng.standard_normal((2, N_DAYS))) * 0.3 * sd
            close_t = T0 + (np.arange(N_DAYS, dtype=np.int64) + 1) * DAY_NS + m["close_h"] * HOUR_NS
            keep = np.arange(N_DAYS) >= m["first"]
            n, iid = int(keep.sum()), f"{cal}{j}"
            frames.append(pd.DataFrame({
                "instrument_id": np.full(n, iid, dtype=object), "bar_seconds": np.full(n, DAY),
                "bar_open": (close_t - DAY_NS)[keep], "bar_close": close_t[keep], "available_at": close_t[keep],
                "received_at": close_t[keep], "revision_id": np.zeros(n, dtype=np.int32), "open": o[keep],
                "high": (np.maximum(o, c) * np.exp(wig[0]))[keep], "low": (np.minimum(o, c) * np.exp(-wig[1]))[keep],
                "close": c[keep], "volume": np.full(n, np.nan)}))
            recs.append({"instrument_id": iid, "economic_id": iid, "asset_class": "equity", "quote_currency": "USD",
                         "venue": "SYN", "calendar_id": cal, "volume_kind": "base", "price_adjustment": "none",
                         "roll_policy": None, "effective_from_ns": int(T0 - DAY_NS), "effective_to_ns": None,
                         "available_at_ns": int(T0 - DAY_NS), "revision_id": 0})
    return _build(frames, recs, "id-daily")


def _rows(artifact, store, targets, asof, cfg, **kw) -> list[dict]:
    """Fixed forecasts on the member's own evaluation grid and a 25 bps threshold."""
    queries = [[int(d), int(h), THRESHOLD_BPS] for d, h in cfg["data"]["eval_dh"]]
    rep = L.predict(artifact, store, list(targets), asof=asof, queries=queries, device="cpu", issued_at=asof, **kw)
    assert rep["status"] == {"OK": len(targets) * len(queries)}, rep["status"]
    return [{k: r.get(k) for k in ROW_KEYS} for r in rep["rows"]]


def _trainer_run(out_dir: Path) -> dict:
    """What a trainer run left behind: the artifact (if one was written), the last checkpoint, the per-epoch trace."""
    rep = json.loads((out_dir / "training.json").read_text(encoding="utf-8"))
    ck = torch.load(out_dir / "last.pt", weights_only=True)
    got = {"n_params": int(rep["n_params"]), "best_epoch": int(rep["best_epoch"]), "epochs": int(rep["epochs_run"]),
           "last": ck["model"], "ema": ck["ema"]["shadow"],
           "trace": [[h["epoch"], h["train_loss"], h["selection_score_raw"], h["selection_score_ema"]]
                     for h in rep["history"]]}
    if (out_dir / "model.rmf").is_file():
        art = load_artifact(out_dir / "model.rmf")
        assert art.model_id == rep["model_id"] and art.configs["config_hash"] == rep["config_hash"]
        got.update(config_hash=art.configs["config_hash"], model_id=art.model_id, n_tensors=len(art.tensors),
                   tensors=art.tensors)
    return got


def _take_direction_diagnostics(selection: dict) -> dict:
    # Check the added Brier diagnostics separately while retaining every
    # original field in the historical report digest.
    direction = selection.pop("direction_brier")
    assert direction["rel"] == direction["self"]
    assert direction["rel_minus_self"]["block21"]["diff"] == 0.0
    for group in selection["by_group"].values():
        assert group.pop("direction_brier")["diff"] == 0.0
    for cell in selection["per_cell"].values():
        assert cell.pop("direction_brier_diff") == 0.0
        assert cell.pop("direction_brier_se") == 0.0
    return direction


def _rel_run(out_dir: Path) -> dict:
    """The artifact, market admission verdicts and the Stage C training and selection report."""
    rep = json.loads((out_dir / "training.json").read_text(encoding="utf-8"))
    art = load_artifact(out_dir / "model.rmf")
    assert art.model_id == rep["model_id"] and art.configs["config_hash"] == rep["config_hash"]
    groups = rep["relational"]["groups"]
    selection = rep["selection"]
    direction = _take_direction_diagnostics(selection)
    return {"n_params": int(rep["n_params"]), "config_hash": art.configs["config_hash"], "model_id": art.model_id,
            "n_tensors": len(art.tensors), "tensors": art.tensors,
            "markets": {m: [bool(g["supported"]), bool(g["admitted"]), bool(g["trained"])] for m, g in groups.items()},
            "report": numbers({"relational": rep["relational"], "selection": selection}),
            "direction_brier": direction}


def measure_runs(root: Path) -> dict:
    """Every training of B, in dependency order; ``root``: a new directory (the bound 15-minute store is written there
    and found through ``features.REPO_ROOT``, so that the configs hold a fixed relative path)."""
    out: dict = {}
    hs, ds = hourly_store(), daily_store()
    bs, fs = bound_stores()
    fs.save(root / FINE[900.0])
    hp = [{"name": "P-ID-H", "path": "release-identity-hourly", "bar_seconds": HOUR}]
    dp = [{"name": "P-ID-D", "path": "release-identity-daily", "bar_seconds": DAY}]
    bp = [{"name": "P-ID-B", "path": "release-identity-bound", "bar_seconds": HOUR,
           "sources": [{"bar_seconds": 900.0, "path": FINE[900.0]}]}]
    h_sids = sorted(s for s in hs.streams)
    d_sids = [f"{m}{j}@86400.0" for m in MARKETS for j in range(2)]             # two streams of every market
    b_sids = sorted(bs.streams)
    kw = dict(device="cpu", extra=EXTRA, preset="core")

    def cfg_of(d: Path) -> dict:
        return json.loads((d / "config.json").read_text(encoding="utf-8"))

    # ---- the hourly SELF member, the relational stage on it, an incremental update of it
    L.train("SELF", HOUR, panels=hp, split=H_SPLIT, out_dir=root / "self_hourly", store=hs, **kw)
    art = root / "self_hourly" / "model.rmf"
    out["self_hourly"] = {"data": hs.data_version, **_trainer_run(root / "self_hourly"),
                          "rows": _rows(art, hs, h_sids, H_ASOF, cfg_of(root / "self_hourly"))}
    L.train("REL", HOUR, panels=hp, split=H_SPLIT, out_dir=root / "rel_hourly", store=hs, self_artifact=art, **kw)
    rdir = root / "rel_hourly" / "rel"
    out["rel_hourly"] = {"data": hs.data_version, **_rel_run(rdir),
                         "rows": _rows(rdir / "model.rmf", hs, h_sids, H_ASOF, cfg_of(rdir))}
    up = L.update(art, out_dir=root / "update_hourly", device="cpu", new_start=H_NEW[0], new_end=H_NEW[1],
                  old_eval_start=H_SPLIT["validation_start"], old_eval_end=H_SPLIT["validation_end"],
                  extra={"update.epochs": 2}, store=hs)
    udir = root / "update_hourly"
    best = min(up["history"], key=lambda row: row["selection_score"])
    assert up["best_epoch"] == best["epoch"]
    assert up["parent_unchanged"]
    if best["epoch"] == 0:
        assert up["outcome"] == "parent_kept" and not (udir / "model.rmf").exists()
    else:
        assert up["outcome"] == "updated" and up["new_validation_block"]["improved"]
    out["update_hourly"] = {"data": hs.data_version, "outcome": up["outcome"], **_trainer_run(udir),
                            "blocks": numbers({k: up[k] for k in ("old_block_regression_check",
                                                                  "new_validation_block", "anchors")})}
    if up["outcome"] == "updated":
        out["update_hourly"]["rows"] = _rows(udir / "model.rmf", hs, h_sids, "2015-03-02T12:00:00+00:00", cfg_of(udir))
    # ---- one staged fit: the encoder allocation (stage A = the explicit core, stage B = everything)
    L.train("SELF", HOUR, panels=hp, split=H_STAGED, out_dir=root / "staged_hourly", store=hs, size=20_000,
            policy="balanced", device="cpu", preset="core", extra={**EXTRA, "train.max_epochs": 1, "data.batch": 128})
    sdir = root / "staged_hourly"
    out["staged_hourly"] = {"data": hs.data_version, **_trainer_run(sdir),
                            "rows": _rows(sdir / "model.rmf", hs, h_sids[:4], "2015-02-12T12:00:00+00:00", cfg_of(sdir))}
    # ---- the daily SELF member (event-time anchors, three markets) and the relational stage on it
    L.train("SELF", DAY, panels=dp, split=D_SPLIT, out_dir=root / "self_daily", store=ds, **kw)
    art = root / "self_daily" / "model.rmf"
    out["self_daily"] = {"data": ds.data_version, **_trainer_run(root / "self_daily"),
                         "rows": _rows(art, ds, d_sids, D_ASOF, cfg_of(root / "self_daily"))}
    L.train("REL", DAY, panels=dp, split=D_SPLIT, out_dir=root / "rel_daily", store=ds, self_artifact=art, **kw)
    rdir = root / "rel_daily" / "rel"
    out["rel_daily"] = {"data": ds.data_version, **_rel_run(rdir),
                        "rows": _rows(rdir / "model.rmf", ds, d_sids, D_ASOF, cfg_of(rdir))}
    # ---- a finer store bound by path (L26) and by role (L35; external: artifact schema v2, range scope)
    L.train("SELF", HOUR, panels=bp, split=B_SPLIT, out_dir=root / "rv_hourly", store=bs, **kw)
    vdir = root / "rv_hourly"
    out["rv_hourly"] = {"data": bs.data_version, "fine": fs.data_version, **_trainer_run(vdir),
                        "rows": _rows(vdir / "model.rmf", bs, b_sids, B_ASOF, cfg_of(vdir))}
    L.train("SELF", HOUR, panels=bp, split=B_SPLIT, out_dir=root / "ladder_hourly", store=bs, external=True, **kw)
    ldir = root / "ladder_hourly"
    out["ladder_hourly"] = {"data": bs.data_version, "fine": fs.data_version, **_trainer_run(ldir),
                            "rows": _rows(ldir / "model.rmf", bs, b_sids, B_ASOF, cfg_of(ldir), sources={900.0: fs})}
    return out


GOLDEN_RUNS: dict = {
    'ladder_hourly': {
        'data': '032b757ed63e80a3e1303035f1bebbf54aac67ffc070b86766d1fb18553e490d',
        'fine': 'c4fc585a4327b9e549d4692b0177ad4d15b093bded2aff3689c3479ce299c2eb',
        'n_params': 3184,
        'best_epoch': 2,
        'epochs': 2,
        'last': 'c8629e622e968c0e',
        'ema': 'b18ea346bc7b8502',
        'trace': '0816b8c300a15950',
        'config_hash': '6bcd389ac0e608ea87cdee30e960d905ee3e5033160d9e1b0e5a73c145f7b063',
        'model_id': 'bb18d07d9e461a7e518ced91f125fb91182af51758131a4955890cb5ef87caa9',
        'n_tensors': 13,
        'tensors': 'c8629e622e968c0e',
        'rows': 'a17b9da01e229f5c',
    },
    'rel_daily': {
        'data': 'ecbaa64bc01e4fa8b1b5213c33521da8cd9c6c3b7ef83e27c939eb809aa86b97',
        'n_params': 2720,
        'config_hash': '65bb3440e9b55a67af28744f611c7308f9bda6a60974ec52d030d9ce5c20c201',
        'model_id': '173d9c12fac9aa994f3d956501cfabe4be8d1ff8c785aca387dba47443296564',
        'n_tensors': 13,
        'tensors': '8340486c0bc7da13',
        'markets': {'XA': [True, True, True], 'XB': [True, False, False], 'XT': [False, False, False]},
        'report': '69e513aeae09948d',
        'rows': '303928189ce864c6',
    },
    'rel_hourly': {
        'data': 'ac64b49d7a61d7b64ce7fb57ab830d5cf6e6847e7a08a3a0992bd27d3f089a04',
        'n_params': 2901,
        'config_hash': '675540404c1fa4b984ca31118ba2aff1deac61a59a0e0de27bfae11f49f9177f',
        'model_id': '9790b17e2395b685f1acca4167a26c1cd6bb38822724090264dee7d828fc2c00',
        'n_tensors': 14,
        'tensors': '52c2b134fac9db93',
        'markets': {'XA': [True, False, False], 'XB': [False, False, False]},
        'report': '1d920a2606ef2443',
        'rows': 'c2e276c196df3710',
    },
    'rv_hourly': {
        'data': '032b757ed63e80a3e1303035f1bebbf54aac67ffc070b86766d1fb18553e490d',
        'fine': 'c4fc585a4327b9e549d4692b0177ad4d15b093bded2aff3689c3479ce299c2eb',
        'n_params': 3037,
        'best_epoch': 2,
        'epochs': 2,
        'last': '58867924519d550c',
        'ema': 'f39423a2b9bf5fd5',
        'trace': '18704996071d0916',
        'config_hash': '83bbd3a302277d53c3504c9a39800dfe317f9186c9dab6dadde864f475a2c3cd',
        'model_id': 'b354e12225820e3f5532c453a5e36393d19e7caef11ba1e4d73fd5819da3ef32',
        'n_tensors': 13,
        'tensors': '58867924519d550c',
        'rows': '765e81b660f5231c',
    },
    'self_daily': {
        'data': 'ecbaa64bc01e4fa8b1b5213c33521da8cd9c6c3b7ef83e27c939eb809aa86b97',
        'n_params': 2640,
        'best_epoch': 2,
        'epochs': 2,
        'last': 'dbf168fd20dd0d2b',
        'ema': '193ba0a4d128d78e',
        'trace': '4057b89fe4b9c17b',
        'config_hash': '57d3d9592a947543c67e0888a2683d6127c48a2e5d78a76ae9655b2898903c85',
        'model_id': 'ff14cb6178c8aef472fe5794d2a633d7d2479041ad8966c6571bcdf430d3bd93',
        'n_tensors': 12,
        'tensors': 'dbf168fd20dd0d2b',
        'rows': '896c6fbe4a70a3fa',
    },
    'self_hourly': {
        'data': 'ac64b49d7a61d7b64ce7fb57ab830d5cf6e6847e7a08a3a0992bd27d3f089a04',
        'n_params': 2841,
        'best_epoch': 2,
        'epochs': 2,
        'last': '60a6d41c8f23fca2',
        'ema': 'ae74cdbae67afe3c',
        'trace': '18410b72282bf93a',
        'config_hash': 'ba11851a060ac5be191823c76f475a354964b0d7e8a87e4b28b6e95355fa1dde',
        'model_id': 'ffd451930ec2ac0011c87ee2f39d49828c0467e9afbe4d737e3160f7e703dbcb',
        'n_tensors': 13,
        'tensors': 'ae74cdbae67afe3c',
        'rows': '9dadc917edac3d8e',
    },
    'staged_hourly': {
        'data': 'ac64b49d7a61d7b64ce7fb57ab830d5cf6e6847e7a08a3a0992bd27d3f089a04',
        'n_params': 19995,
        'best_epoch': 2,
        'epochs': 3,
        'last': 'c0369f609c9bede4',
        'ema': 'dbc164947b262505',
        'trace': '7cb0572b27f0b898',
        'config_hash': '330ab90ddcccf01d6d0d6ff78db0b41b7f7c1f46afaa3c3da6151dd38405f611',
        'model_id': 'fe8e9dd3fd227fd2ad1e704580f488044a5991fb6c8bf4e1d2d0307ff1ee4651',
        'n_tensors': 48,
        'tensors': '75c0b51f2763819c',
        'rows': 'ec29b1916b831b5a',
    },
    'update_hourly': {
        'data': 'ac64b49d7a61d7b64ce7fb57ab830d5cf6e6847e7a08a3a0992bd27d3f089a04',
        'outcome': 'updated',
        'n_params': 2841,
        'best_epoch': 2,
        'epochs': 2,
        'last': '8ae30bd58f912631',
        'ema': '79f2997ba19b15d5',
        'trace': 'ef73f372e8cb780a',
        'config_hash': '6a8c35620c8eea80bb80a197191a030af1c422af195e30c0889426b41e29f5b0',
        'model_id': 'fb2ca5d520328b9acdb680681520446fc9f7a125ce7b2d8d9733b99ee24b2b11',
        'n_tensors': 13,
        'tensors': '8ae30bd58f912631',
        'blocks': 'c0c196728dc6e2c3',
        'rows': '13984f47d32f75bb',
    },
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("release_identity")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FEAT, "REPO_ROOT", root)
        return measure_runs(root)


@pytest.fixture(scope="module")
def historical_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("release_identity_legacy")
    with pytest.MonkeyPatch.context() as mp, legacy_self_checkpoint_replay():
        mp.setattr(FEAT, "REPO_ROOT", root)
        return measure_runs(root)


@pytest.fixture(scope="module")
def historical_release():
    with np.load(REFERENCE, allow_pickle=False) as archive:
        meta = json.loads(str(archive["evidence_json"]))
        assert meta["digests"] == GOLDEN_RUNS
        yield archive, meta


def _assert_numbers(actual, expected, tolerance, path=()):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_numbers(actual[key], expected[key], tolerance, (*path, key))
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), path
        for value, ref in zip(actual, expected):
            _assert_numbers(value, ref, tolerance, path)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, atol=tolerance(path), rtol=0., err_msg="/".join(path))
    else:
        assert actual == expected, path


def _forecast_tolerance(path, daily_rel):
    if path[-1] == "reference_price":
        return 0.
    if path[-1].endswith("_bps"):
        return .005 if daily_rel else .0005
    if path[-1] == "expected_return_pct":
        return .00005 if daily_rel else .000005
    if path[-1] in ("p_above_threshold", "loc", "scale") and daily_rel:
        return 1e-5 if path[-1] == "p_above_threshold" else 5e-7
    if path[-1] in ("loc", "scale"):
        return 1e-7
    return 5e-7


@pytest.mark.parametrize("name", sorted(GOLDEN_RUNS))
def test_training_tensors_reports_and_forecasts_match_the_historical_reference(historical_runs, historical_release, name):
    archive, meta = historical_release
    got, pin = historical_runs[name], GOLDEN_RUNS[name]
    assert pin.keys() & NUMERIC_KEYS <= got.keys()
    kinds = {"last": "last", "ema": "ema", "tensors": "artifact"}
    for key in ARRAY_KEYS & pin.keys():
        expected = reference_tensors(archive, name, kinds[key])
        assert tensor_digest(expected) == pin[key]
        assert_reference_tensors(got[key], expected)
    historical = meta["training"][name]
    if "trace" in got:
        assert number_digest(historical["trace"]) == pin["trace"]
        _assert_numbers(got["trace"], historical["trace"], lambda _: 5e-7)
    if "report" in got:
        report, reference = got["report"], historical
        old_selection = copy.deepcopy(reference["selection"])
        old_direction = _take_direction_diagnostics(old_selection)
        assert number_digest({"relational": reference["relational"], "selection": old_selection}) == pin["report"]
        selection_keys = ("anchors", "anchors_with_term", "self", "rel")
        train_keys = ("anchors", "anchors_with_term", "fit_rows", "fit_valid_cells",
                      "queries", "loss_before", "loss_after")
        for actual, expected, keys in (
            (report["selection"], reference["selection"], selection_keys),
            (report["relational"]["train"], reference["relational"]["train"], train_keys),
        ):
            _assert_numbers({k: actual[k] for k in keys}, {k: expected[k] for k in keys}, lambda _: 1e-6)
        directions = {k: got["direction_brier"][k] for k in ("self", "rel")}
        expected = {k: old_direction[k] for k in directions}
        _assert_numbers(directions, expected, lambda _: 5e-7)
    if "blocks" in got:
        assert number_digest(meta["update_blocks"]) == pin["blocks"]
        _assert_numbers(got["blocks"], meta["update_blocks"], lambda _: 5e-6)
    if "rows" in got:
        expected = meta["rows"][name]
        assert number_digest(expected) == pin["rows"]
        _assert_numbers(got["rows"], expected, lambda path: _forecast_tolerance(path, name == "rel_daily"))


@pytest.mark.parametrize("name", sorted(GOLDEN_RUNS))
def test_release_keeps_the_exact_config_and_support_contract(historical_runs, name):
    got, pin = historical_runs[name], GOLDEN_RUNS[name]
    assert {k: v for k, v in got.items() if k not in NUMERIC_KEYS} == {
        k: v for k, v in pin.items() if k not in NUMERIC_KEYS}


def test_the_runs_are_the_ones_the_plan_lists(runs):
    assert sorted(runs) == sorted(GOLDEN_RUNS) and len(runs) == 8
    assert runs["rel_daily"]["markets"] == {"XA": [True, True, True], "XB": [True, False, False], "XT": [False, False, False]}
    assert runs["rel_hourly"]["markets"] == {"XA": [True, False, False], "XB": [False, False, False]}
    # REL = the SELF tensors + the loading (one tensor more), also where nothing was admitted
    for rel, base in (("rel_hourly", "self_hourly"), ("rel_daily", "self_daily")):
        assert runs[rel]["n_tensors"] == runs[base]["n_tensors"] + 1 and runs[rel]["data"] == runs[base]["data"]
        self_tensors, rel_tensors = runs[base]["tensors"], runs[rel]["tensors"]
        assert rel_tensors.keys() - self_tensors.keys() == {"xs.B"}
        for key, value in self_tensors.items():
            np.testing.assert_array_equal(rel_tensors[key], value, err_msg=key)
    for name, got in runs.items():
        pin = GOLDEN_RUNS[name]
        keys = ("data", "n_params", "config_hash", "n_tensors") if "config_hash" in got else ("data", "n_params")
        assert {k: got[k] for k in keys} == {k: pin[k] for k in keys}
        if "trace" in got:
            assert np.isfinite(got["trace"]).all()


# =====================================================================================================================
# taking the golden values:  python rmf/tests/test_release_identity.py
# =====================================================================================================================
def _print_golden() -> None:
    print("GOLDEN_NETS: dict = {")
    for key in NETS:
        g = measure_net(key)
        print(f"    {net_id(key)!r}: {tuple(g[k] for k in NET_FIELDS)!r},")
    print("}")
    print("CORE_TENSORS = {")
    for variant in P.VARIANTS:
        for bar in (HOUR, DAY):
            _, _, net = member(variant, bar, "core")
            shapes = [[n, list(t.shape)] for n, t in net.state_dict().items()]
            print(f"    {variant + '-' + format(bar, 'g')!r}: {json.dumps(shapes)},")
    print("}")
    root = Path(tempfile.mkdtemp(prefix="release_identity_"))
    old = FEAT.REPO_ROOT
    FEAT.REPO_ROOT = root
    try:
        with contextlib.redirect_stdout(io.StringIO()):          # the trainers' progress lines
            got = measure_runs(root)
    finally:
        FEAT.REPO_ROOT = old
    print("GOLDEN_RUNS: dict = {")
    for name in sorted(got):
        print(f"    {name!r}: {{")
        for k, v in got[name].items():
            if k == "direction_brier":
                continue
            if k in ARRAY_KEYS:
                v = tensor_digest(v)
            elif k in {"report", "trace", "rows", "blocks"}:
                v = number_digest(v)
            print(f"        {k!r}: {v!r},")
        print("    },")
    print("}")


if __name__ == "__main__":
    sys.exit(_print_golden())
