"""Artifact schema v2 and the hash neutrality of the artifact configuration keys (contract F2; rmf/artifact.py).

* every new key (``protocol.seal_policy``, ``artifact.schema``, ``forecast.scope_mode``) at its default leaves the golden
  config hash unchanged; explicit defaults and absent keys have the same model id and v1 bytes in each runtime;
* the default flow writes a v1 file byte-identical to the earlier layout; v1 files load and verify unchanged;
* v2 round trip; the v2 model id covers the vocabulary and every other v2 field;
* vocabulary stability: a v2 artifact maps category VALUES through its own vocabulary, so a store whose category lists
  shifted gives an existing target bit-equal predictions (API and record writer); a v1 artifact keeps the store's codes.
Synthetic data only; CPU; tiny nets."""
from __future__ import annotations

import copy
import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from rmf import api
from rmf import artifact as art
from rmf import config as C
from rmf import trainer, update
from rmf.api import ApiError, Query, predict
from rmf.config import ConfigError, config_hash, load_config
from rmf.controls import TrainControls
from rmf.evaluate import bind_artifact_vocab, load_member, write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import CATEGORY_FIELDS, MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from test_records import GOLDEN_CREATED_AT, GOLDEN_PILOT, GOLDEN_TRAIN_CONFIG_HASH, golden_cfg
from test_records import WEIGHTS as GOLDEN_WEIGHTS
from test_trainer import PANEL, WEIGHTS, make_cfg

DAY = 86400.0
NEW_KEYS = {"protocol.seal_policy": ("research", "external"), "artifact.schema": ("v1", "v2"),
            "forecast.scope_mode": ("grid", "range")}
V1_HEADER_KEYS = {"schema", "model_id", "kind", "configs", "scope", "calibration", "meta", "parent_model_id", "update_kind",
                  "created_at", "tensors"}
ASOF = "2015-11-20T00:00:00+00:00"
QS = [Query(1, 1), Query(0, 1), Query(1, 3)]


def _explicit_defaults(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    for path, (default, _) in NEW_KEYS.items():
        sec, key = path.split(".")
        out.setdefault(sec, {})[key] = default
    return out


def _without_new_sections(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    for path in NEW_KEYS:
        out.pop(path.split(".")[0], None)
    return out


@pytest.fixture(scope="module")
def golden_store():
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY, 1)
    return Store.build(bars, MetaTable.from_dict(inst), name="syn")


def _one_more(prefix: str, seed: int, **meta) -> tuple[pd.DataFrame, list, str]:
    bars, inst = make_synthetic_bars("null", 1, 360, DAY, seed, prefix=prefix)
    inst["instruments"][0].update(**meta)
    return bars, inst["instruments"], inst["truth"]["sids"][0]


@pytest.fixture(scope="module")
def stores():
    """``a`` (the training store): four streams (asset classes crypto / equity) plus one instrument of class "zzz".
    ``b``: ``a`` plus one instrument whose category values sort BEFORE the existing ones in three fields -- every existing
    code of those fields shifts by one and the lists grow.  ``c``: the four streams plus that new instrument, WITHOUT the
    "zzz" one -- the lists have the sizes of ``a`` but the existing codes are shifted by one."""
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY, 1)
    zb, zi, _ = _one_more("ZED", 8, asset_class="zzz", quote_currency="ZZZ")
    nb, ni, new_sid = _one_more("NEW", 9, asset_class="bond", quote_currency="AAA", calendar_id="0-first")

    def build(name, parts):
        return Store.build(pd.concat([bars] + [x[0] for x in parts], ignore_index=True),
                           MetaTable.from_dict({"instruments": inst["instruments"] + [r for x in parts for r in x[1]]}),
                           name=name)

    cb, ci, _ = _one_more("NEW", 9, asset_class="bond", quote_currency="AAA")     # c: no new calendar (sizes of ``a``)
    a, b, c = build("va", [(zb, zi)]), build("vb", [(zb, zi), (nb, ni)]), build("vc", [(cb, ci)])
    assert all(len(c.meta.vocab[f]) == len(a.meta.vocab[f]) for f in CATEGORY_FIELDS)
    assert a.meta.vocab["asset_class"] == ["crypto", "equity", "zzz"] and a.meta.vocab["quote_currency"] == ["USD", "ZZZ"]
    assert b.meta.vocab["asset_class"] == ["bond", "crypto", "equity", "zzz"] and b.meta.vocab["calendar_id"][0] == "0-first"
    assert c.meta.vocab["asset_class"] == ["bond", "crypto", "equity"] and c.meta.vocab["quote_currency"] == ["AAA", "USD"]
    return {"a": a, "b": b, "c": c, "sids": inst["truth"]["sids"], "new": new_sid}


def _panel_cfg(sids, **extra):
    """The tiny training config with the panel fixed to the four common streams (the same panel in every store).

    The vocabulary assertions of this file need a network whose outputs read the category codes: the pilot family B
    network (category embeddings of the state encoder), asked for explicitly.  The release SELF network reads no
    category; the release REL network reads the market group through ``xs.B`` -- re-basing these tests onto a REL
    artifact (SELF + relational.train_relational) is open work (purge phase 2 report)."""
    cfg = make_cfg("<memory>", epochs=1, family="B", mode="relational", **extra)
    cfg["panels"][0].update(target_streams=list(sids), context_streams=list(sids))
    return load_config(cfg, command="train")


@pytest.fixture(scope="module")
def runs(stores, tmp_path_factory):
    """The same tiny training written once as a v1 artifact (the default) and once as a v2 artifact."""
    a, sids = stores["a"], stores["sids"]
    root = tmp_path_factory.mktemp("v2")
    rep1 = trainer.train(_panel_cfg(sids), root / "v1", device="cpu", weights=WEIGHTS, store=a)
    rep2 = trainer.train(_panel_cfg(sids, artifact__schema="v2"), root / "v2", device="cpu", weights=WEIGHTS, store=a)
    return root, rep1, rep2


def _v1_bytes(a: art.Artifact) -> bytes:
    """Independent re-implementation of the v1 file layout (module docstring of rmf/artifact.py before schema v2)."""
    def canon(o):
        return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    index, blob = {}, bytearray()
    for name in sorted(a.tensors):
        t = np.ascontiguousarray(a.tensors[name])
        blob.extend(b"\x00" * ((-len(blob)) % 8))
        raw = t.tobytes(order="C")
        index[name] = {"dtype": str(t.dtype), "shape": list(t.shape), "offset": len(blob), "nbytes": len(raw)}
        blob.extend(raw)
    header = {"schema": "rmf-artifact/v1", "model_id": a.model_id, "kind": a.kind, "configs": a.configs, "scope": a.scope,
              "calibration": a.calibration, "meta": a.meta, "parent_model_id": a.parent_model_id,
              "update_kind": a.update_kind, "created_at": a.created_at, "tensors": index}
    hb = canon(header)
    body = b"RMFART1\n" + struct.pack("<Q", len(hb)) + hb + bytes(blob)
    return body + hashlib.sha256(body).digest()


def _header(path) -> dict:
    data = path.read_bytes()
    (hlen,) = struct.unpack("<Q", data[8:16])
    return json.loads(data[16:16 + hlen].decode("utf-8"))


# ------------------------------------------------------------------------------------------------- hash neutrality
def test_new_keys_at_their_defaults_keep_the_golden_config_hash():
    cfg = golden_cfg(GOLDEN_PILOT)
    for path, (default, _) in NEW_KEYS.items():
        sec, key = path.split(".")
        assert cfg[sec][key] == default == C.HASH_NEUTRAL_DEFAULTS[path]          # defaults.json holds the default
        assert C.SCHEMA[path].enum == list(NEW_KEYS[path])
    assert config_hash(cfg) == GOLDEN_TRAIN_CONFIG_HASH
    assert config_hash(_without_new_sections(cfg)) == GOLDEN_TRAIN_CONFIG_HASH    # a config written before the keys existed
    assert config_hash(_explicit_defaults(_without_new_sections(cfg))) == GOLDEN_TRAIN_CONFIG_HASH
    for path, (_, other) in NEW_KEYS.items():                                     # every non-default value enters the hash
        c = copy.deepcopy(cfg)
        sec, key = path.split(".")
        c[sec][key] = other
        assert config_hash(c) != GOLDEN_TRAIN_CONFIG_HASH
    # one key non-default, the others at their default: the hash is that of the config holding only the non-default key
    c = copy.deepcopy(cfg)
    c["artifact"]["schema"] = "v2"
    only = _without_new_sections(cfg)
    only["artifact"] = {"schema": "v2"}
    assert config_hash(c) == config_hash(only)


def test_range_scope_needs_schema_v2_and_family_a_refuses_schema_v2(golden_store, tmp_path):
    with pytest.raises(ConfigError, match="artifact.schema=v2"):
        make_cfg("<memory>", forecast__scope_mode="range")
    assert make_cfg("<memory>", forecast__scope_mode="range", artifact__schema="v2")["forecast"]["scope_mode"] == "range"
    with pytest.raises(trainer.TrainingError, match="neural families"):
        trainer.train(make_cfg("<memory>", family="A", mode="self", epochs=1, artifact__schema="v2"), tmp_path / "a",
                      device="cpu", weights=WEIGHTS, store=golden_store)


def test_explicit_defaults_and_absent_keys_keep_the_same_model_id_and_v1_bytes(golden_store, tmp_path):
    explicit = load_config({**_without_new_sections(golden_cfg(GOLDEN_PILOT)), "protocol": {"seal_policy": "research"},
                            "artifact": {"schema": "v1"}, "forecast": {"scope_mode": "grid"}}, command="train")
    absent = _without_new_sections(golden_cfg(GOLDEN_PILOT))                                  # e.g. the config.json of an older run
    identities = []
    for name, cfg in (("explicit", explicit), ("absent", absent)):
        rep = trainer.train(cfg, tmp_path / name, device="cpu", weights=GOLDEN_WEIGHTS, store=golden_store,
                            controls=TrainControls(created_at=GOLDEN_CREATED_AT))
        assert rep["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH
        assert "seal_policy" not in rep and "research_evidence" not in rep and "artifact_schema" not in rep
        path = tmp_path / name / "model.rmf"
        a = art.load_artifact(path)
        assert a.model_id == rep["model_id"] and a.schema == art.SCHEMA and not a.is_v2 and a.research_evidence
        assert all(getattr(a, k) is None for k in art.V2_HEADER_FIELDS)
        assert set(_header(path)) == V1_HEADER_KEYS
        assert not {"dh_range", "scope_mode", "research_evidence", "seal_policy"} & set(a.scope)
        raw = path.read_bytes()
        assert raw == _v1_bytes(a)                                                # independent legacy layout writer
        identities.append((a.model_id, raw))
    assert identities[0] == identities[1]


# ------------------------------------------------------------------------------------------------- v2 round trip / id
def test_artifact_created_during_save_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "model.rmf"
    winner = tmp_path / "winner.rmf"
    options = dict(kind=art.KIND_NET, configs={}, scope={}, calibration={"method": "none"})
    winner_id = art.save_artifact(winner, tensors={"w": np.array([1.0])}, **options)
    fsync = art.os.fsync

    def publish_other_file(fd):
        fsync(fd)
        winner.rename(target)

    with monkeypatch.context() as patch:
        patch.setattr(art.os, "fsync", publish_other_file)
        with pytest.raises(FileExistsError):
            art.save_artifact(target, tensors={"w": np.array([2.0])}, **options)
    assert art.load_artifact(target).model_id == winner_id
    assert not list(tmp_path.glob("*.tmp"))

    replacement = art.save_artifact(target, tensors={"w": np.array([2.0])}, overwrite=True, **options)
    assert art.load_artifact(target).model_id == replacement != winner_id


def test_v2_round_trip_carries_the_vocabulary_schema_range_and_limits(stores, runs):
    a_store, sids = stores["a"], stores["sids"]
    root, rep1, rep2 = runs
    a1, a2 = art.load_artifact(root / "v1" / "model.rmf"), art.load_artifact(root / "v2" / "model.rmf")
    assert a1.schema == art.SCHEMA and a2.schema == art.SCHEMA_V2 and a2.is_v2 and rep2["artifact_schema"] == "v2"
    assert a2.model_id == rep2["model_id"] != rep1["model_id"]
    assert set(a1.tensors) == set(a2.tensors) and all(np.array_equal(a1.tensors[k], a2.tensors[k]) for k in a1.tensors)
    assert a2.cat_vocab == a_store.meta.vocab and set(a2.cat_vocab) == set(CATEGORY_FIELDS)
    assert a2.configs["net"]["cat_vocab_sizes"] == [len(a2.cat_vocab[f]) + 1 for f in CATEGORY_FIELDS]
    assert a2.feature_schema == {"features": list(trainer.FEATURE_NAMES_BASE), "query_scalars": list(trainer.QUERY_NAMES_BASE)}
    assert len(a2.feature_schema["features"]) == a2.configs["net"]["n_features"]
    assert len(a2.feature_schema["query_scalars"]) == a2.configs["net"]["n_q"]
    assert a2.basis_version == "fourier-v1" and a2.core_version == art.CORE_VERSION == "latvora-core/1"
    assert a2.variant == "REL" and a2.base_model_id is None
    assert a2.predict_limits == {"max_age_bars": 2.0, "max_store_age_bars": 2.0}
    assert a2.scope["dh_range"] == {"delays": [0, 1], "h_min": 1, "h_max": 5} and a2.scope["scope_mode"] == "grid"
    assert a2.scope["supported"] == a1.scope["supported"]                         # the evaluation grid is unchanged
    assert set(_header(root / "v2" / "model.rmf")) == V1_HEADER_KEYS | set(art.V2_HEADER_FIELDS)
    # the query-scalar names follow the columns actually present (L1 seasonality, L24 calendar HAR)
    cfg = make_cfg("<memory>", feature__seasonality=True, feature__calendar_har=True, feature__extra_scale_features=True,
                   feature__vol_estimator="yang_zhang")
    prep = prepare(a_store, FeatureConfig.from_config(cfg))
    fs = trainer.feature_schema(prep)
    assert fs["features"] == list(trainer.FEATURE_NAMES_BASE + trainer.FEATURE_NAMES_EXTRA) and len(fs["features"]) == 12
    assert fs["query_scalars"] == list(trainer.QUERY_NAMES_BASE + trainer.QUERY_NAMES_SEASON + trainer.QUERY_NAMES_HAR)
    assert len(fs["query_scalars"]) == prep.n_q


def test_v2_model_id_covers_the_vocabulary_and_every_other_v2_field(runs, tmp_path):
    root, _, _ = runs
    a = art.load_artifact(root / "v2" / "model.rmf")
    fields = {k: getattr(a, k) for k in art.V2_HEADER_FIELDS}

    def save(name, f=fields, scope=a.scope, schema="v2"):
        return art.save_artifact(tmp_path / name, kind=a.kind, tensors=a.tensors, configs=a.configs, scope=scope,
                                 calibration=a.calibration, meta=a.meta, parent_model_id=a.parent_model_id,
                                 update_kind=a.update_kind, schema=schema, v2=f)

    assert save("same.rmf") == a.model_id                                         # same content -> same id
    vocab = copy.deepcopy(a.cat_vocab)
    vocab["asset_class"] = ["bond"] + vocab["asset_class"]                        # one more value, the old codes shifted
    other = save("vocab.rmf", {**fields, "cat_vocab": vocab})
    assert other != a.model_id and art.load_artifact(tmp_path / "vocab.rmf").cat_vocab == vocab
    swapped = copy.deepcopy(a.cat_vocab)
    swapped["asset_class"] = swapped["asset_class"][::-1]                         # same values, another order = other codes
    assert save("order.rmf", {**fields, "cat_vocab": swapped}) not in (a.model_id, other)
    ids = {a.model_id, other}
    changes = {"feature_schema": {"features": ["x"], "query_scalars": ["y"]}, "basis_version": "termstruct-v1",
               "variant": "SELF", "base_model_id": "0" * 64, "predict_limits": {"max_age_bars": 3.0, "max_store_age_bars": 2.0}}
    for i, (k, v) in enumerate(changes.items()):
        ids.add(save(f"f{i}.rmf", {**fields, k: v}))
    ids.add(save("range.rmf", scope={**a.scope, "dh_range": {"delays": [0, 1], "h_min": 1, "h_max": 9}}))
    ids.add(save("mode.rmf", scope={**a.scope, "scope_mode": "range"}))
    assert len(ids) == 2 + len(changes) + 2                                       # every change gives another id
    for name in ("same.rmf", "vocab.rmf", "range.rmf", "mode.rmf"):
        art.load_artifact(tmp_path / name)                                        # all verify
    # malformed requests
    with pytest.raises(ValueError, match="v2 header fields"):
        save("bad0.rmf", None)
    with pytest.raises(ValueError, match="v2 header fields"):
        save("bad1.rmf", fields, schema="v1")
    with pytest.raises(ValueError, match="variant"):
        save("bad2.rmf", {**fields, "variant": "BOTH"})
    with pytest.raises(ValueError, match="core_version"):
        save("bad3.rmf", {**fields, "core_version": "latvora-core/0"})
    with pytest.raises(ValueError, match="dh_range"):
        save("bad4.rmf", scope={k: v for k, v in a.scope.items() if k != "dh_range"})
    with pytest.raises(ValueError, match="artifact.schema"):
        save("bad5.rmf", None, schema="v3")
    with pytest.raises(ValueError, match="v1 artifact cannot carry"):            # a v2 scope is never written as a v1 file
        save("bad6.rmf", None, schema="v1")
    assert not any((tmp_path / f"bad{i}.rmf").exists() for i in range(7))
    assert art.schema_key_of(a) == "v2" and art.v2_fields_of(a) == fields         # what a derived artifact passes on
    assert save("derived.rmf", art.v2_fields_of(a), schema=art.schema_key_of(a)) == a.model_id
    v1 = art.load_artifact(root / "v1" / "model.rmf")
    assert art.schema_key_of(v1) == "v1" and art.v2_fields_of(v1) is None
    # a v2 file whose header lost a field does not load
    data = (tmp_path / "same.rmf").read_bytes()
    (hlen,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16:16 + hlen].decode("utf-8"))
    del header["cat_vocab"]
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    body = data[:8] + struct.pack("<Q", len(hb)) + hb + data[16 + hlen:-32]
    (tmp_path / "cut.rmf").write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(art.ArtifactIntegrityError, match="cat_vocab"):
        art.load_artifact(tmp_path / "cut.rmf")
    # ... and a header whose vocabulary was edited (digest re-made) fails the model id check
    header = json.loads(data[16:16 + hlen].decode("utf-8"))
    header["cat_vocab"]["asset_class"] = header["cat_vocab"]["asset_class"][::-1]
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    body = data[:8] + struct.pack("<Q", len(hb)) + hb + data[16 + hlen:-32]
    (tmp_path / "edit.rmf").write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(art.ArtifactIntegrityError, match="model_id"):
        art.load_artifact(tmp_path / "edit.rmf")


# ------------------------------------------------------------------------------------------------- inference
def _triples(preds):
    return [(p.status, p.forecast.weights, p.forecast.loc, p.forecast.scale, p.numbers) for p in preds]


def test_vocabulary_stability_v2_is_bit_equal_after_categories_are_added_and_v1_keeps_the_store_codes(stores, runs):
    a, b, c, sids, new_sid = (stores[k] for k in ("a", "b", "c", "sids", "new"))
    root, _, _ = runs
    ctx = sids[1:]                                                                # the same explicit context in every store
    v1, v2 = root / "v1" / "model.rmf", root / "v2" / "model.rmf"

    def run(artifact, store):
        return predict(artifact, store, [sids[0]], ctx, asof=ASOF, queries=QS, device="cpu")

    p2a = run(v2, a)
    assert all(p.status == "OK" for p in p2a)
    assert _triples(p2a) == _triples(run(v2, b)) == _triples(run(v2, c))          # bit-equal: lists of Python floats
    # v1, the earlier behaviour, unchanged.  On the training store: the numbers of v2 (same weights, same codes) ...
    p1a = run(v1, a)
    assert [x[1:] for x in _triples(p1a)] == [x[1:] for x in _triples(p2a)]
    # ... on store c (lists of the trained sizes, existing codes shifted) the store's codes select OTHER embedding rows:
    # the forecast silently changes (contract F2, as it was) ...
    p1c = run(v1, c)
    assert all(p.status == "OK" for p in p1c)
    assert all(x[2] != y[2] or x[3] != y[3] for x, y in zip(_triples(p1a), _triples(p1c)))
    # ... and on store b (longer lists) a store code lies beyond the embedding table (F2 as it was: v1 files are not repaired)
    with pytest.raises(IndexError):
        run(v1, b)
    # the codes themselves
    asof_ns = C.iso_to_ns(ASOF)
    m1, m2 = load_member(v1, "cpu"), load_member(v2, "cpu")
    fcfg = FeatureConfig.from_config(_panel_cfg(sids))
    prep_a, prep_b, prep_c = (prepare(s, fcfg) for s in (a, b, c))
    assert bind_artifact_vocab(prep_b, [m1]) is prep_b                            # v1: the store's own table
    assert bind_artifact_vocab(prep_a, [m2]) is prep_a                            # v2 on a store with the same vocabulary
    fields = list(CATEGORY_FIELDS)
    for prep_x, store_x in ((prep_b, b), (prep_c, c)):
        bound = bind_artifact_vocab(prep_x, [m2])
        assert bound is not prep_x and bound.meta.vocab == m2.art.cat_vocab and prep_x.meta.vocab == store_x.meta.vocab
        assert bound.data_version == prep_x.data_version and bound.streams is prep_x.streams
        for sid in sids:
            inst = sid.split("@")[0]
            want = prep_a.meta.category_codes(inst, asof_ns)
            assert np.array_equal(bound.meta.category_codes(inst, asof_ns), want)
            assert not np.array_equal(prep_x.meta.category_codes(inst, asof_ns), want)  # the store's codes did shift
        new_codes = bound.meta.category_codes(new_sid.split("@")[0], asof_ns)
        assert new_codes[fields.index("asset_class")] == 0 and new_codes[fields.index("quote_currency")] == 0   # UNKNOWN
        assert new_codes[fields.index("volume_kind")] == 1                        # a value the artifact knows keeps its code
    # a v1 and a v2 artifact cannot share one batch
    with pytest.raises(ApiError, match="incompatible artifacts"):
        predict([v1, v2], a, [sids[0]], ctx, asof=ASOF, queries=QS, device="cpu")


def test_record_writer_maps_categories_through_the_v2_vocabulary(stores, runs, tmp_path):
    sids = stores["sids"]
    root, _, _ = runs
    fcfg = FeatureConfig.from_config(_panel_cfg(sids))
    args = dict(start="2015-11-01T00:00:00+00:00", end="2015-11-20T00:00:00+00:00", dh=None, system="B-rel", variant="s11",
                seed=11, fold="T", panel=PANEL, device="cpu")
    tabs = {}
    for ver in ("v1", "v2"):
        for name in ("a", "b", "c"):
            if (ver, name) == ("v1", "b"):
                continue                                                          # (IndexError, see the API test)
            out = tmp_path / f"{ver}_{name}.parquet"
            write_records([root / ver / "model.rmf"], None, None, out_parquet=out, prepared=prepare(stores[name], fcfg),
                          **args)
            tabs[ver, name] = pq.read_table(out)
    cols = ("target_stream", "asof", "d", "h", "status", "weights", "loc", "scale")

    def same(x, y):
        return all(tabs[x].column(c).to_pylist() == tabs[y].column(c).to_pylist() for c in cols)

    assert tabs["v2", "a"].num_rows > 0 and set(tabs["v2", "a"].column("status").to_pylist()) == {"OK"}
    assert same(("v2", "a"), ("v2", "b")) and same(("v2", "a"), ("v2", "c"))      # v2: bit-equal on the shifted stores
    assert same(("v1", "a"), ("v2", "a")) and not same(("v1", "a"), ("v1", "c"))  # v1: the store's codes, as before


def test_predict_limits_come_from_the_v2_artifact_and_from_the_defaults_file_for_v1(stores, runs, monkeypatch):
    a, sids = stores["a"], stores["sids"]
    root, _, _ = runs
    calls = []
    real = api.load_defaults
    monkeypatch.setattr(api, "load_defaults", lambda *x, **k: (calls.append(1), real(*x, **k))[1])
    assert predict(root / "v2" / "model.rmf", a, [sids[0]], [], asof=ASOF, queries=QS[:1], device="cpu")[0].status == "OK"
    assert calls == []                                                            # v2: the defaults file is not read
    assert predict(root / "v1" / "model.rmf", a, [sids[0]], [], asof=ASOF, queries=QS[:1], device="cpu")[0].status == "OK"
    assert calls == [1]                                                           # v1: read, as before
    # the artifact's own limits decide: the same request on an as-of 1.5 bars after the target's last visible bar
    m = load_member(root / "v2" / "model.rmf", "cpu")
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY, 1)                 # the bars of store ``a`` ...
    cut = Store.build(bars[bars["available_at"] <= C.iso_to_ns(ASOF)].reset_index(drop=True),   # ... up to ASOF
                      MetaTable.from_dict(inst), name="cut")
    assert max(int(cut.data(s).available.max()) for s in cut.streams) == C.iso_to_ns(ASOF)
    asof15 = C.iso_to_ns(ASOF) + int(1.5 * DAY * 1e9)
    assert predict([m], cut, [sids[0]], [], asof=asof15, queries=QS[:1], device="cpu")[0].status == "OK"     # 1.5 <= 2.0
    m.art.predict_limits = {"max_age_bars": 1.0, "max_store_age_bars": 9.0}
    assert predict([m], cut, [sids[0]], [], asof=asof15, queries=QS[:1], device="cpu")[0].status == "TARGET_NOT_CURRENT"
    m.art.predict_limits = {"max_age_bars": 9.0, "max_store_age_bars": 1.0}
    assert predict([m], cut, [sids[0]], [], asof=asof15, queries=QS[:1], device="cpu")[0].status == "STALE_DATA"
    # an explicit ``limits`` argument still overrides
    assert predict([m], cut, [sids[0]], [], asof=asof15, queries=QS[:1], device="cpu",
                   limits={"max_store_age_bars": 9.0})[0].status == "OK"
    assert calls == [1]


# ------------------------------------------------------------------------------------------------- rmf.update
def test_update_of_a_v2_parent_uses_the_parents_vocabulary_on_a_store_with_shifted_categories(tmp_path):
    import test_update as tu
    from rmf.bars import validate_bars
    from rmf.synthetic import make_async_bars

    bars, inst = make_async_bars(4, 420, tu.DAY, 7)
    nb, ni = make_async_bars(2, 420, tu.DAY, 5, prefix="NEW")
    for r in ni["instruments"]:
        r.update(asset_class="bond", quote_currency="AAA")
    new_sids = ni["truth"]["sids"]

    def store_of(b, i, name):
        b, _ = validate_bars(b, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
        return Store.build(b, MetaTable.from_dict(i), name=name)

    sa = store_of(bars, inst, "ua")
    sb = store_of(pd.concat([bars, nb], ignore_index=True), {"instruments": inst["instruments"] + ni["instruments"]}, "ub")
    assert sa.meta.vocab["asset_class"] != sb.meta.vocab["asset_class"]

    def cfg(command, **extra):
        exp = tu._exp(update__epochs=2, **extra)
        exp["panels"][0]["exclude_streams"] = list(new_sids)        # the same panel in both stores
        return load_config(exp, command=command)

    for ver in ("v1", "v2"):
        trainer.train(cfg("train", artifact__schema=ver), tmp_path / f"p_{ver}", device="cpu", weights=tu.WEIGHTS, store=sa)
    p1, p2 = tmp_path / "p_v1" / "model.rmf", tmp_path / "p_v2" / "model.rmf"
    # v1 parent: the store's vocabulary has another size -> refused, as before
    with pytest.raises(update.UpdateError, match="vocabulary sizes"):
        update.incremental_update(p1, cfg("update"), tmp_path / "u1b", device="cpu", weights=tu.WEIGHTS, store=sb, **tu.SPANS)
    # a v2 parent's child must be v2 too
    with pytest.raises(update.UpdateError, match="artifact.schema=v2"):
        update.incremental_update(p2, cfg("update"), tmp_path / "u2x", device="cpu", weights=tu.WEIGHTS, store=sa, **tu.SPANS)
    ra = update.incremental_update(p2, cfg("update", artifact__schema="v2"), tmp_path / "u2a", device="cpu",
                                   weights=tu.WEIGHTS, store=sa, **tu.SPANS)
    rb = update.incremental_update(p2, cfg("update", artifact__schema="v2"), tmp_path / "u2b", device="cpu",
                                   weights=tu.WEIGHTS, store=sb, **tu.SPANS)
    # the shifted store gives the same update, number for number (the codes are the parent's)
    assert ra.outcome == rb.outcome and ra.best_epoch == rb.best_epoch
    for blk in ("old_block_regression_check", "new_validation_block"):
        for side in ("before", "after"):
            assert getattr(ra, blk)[side]["score"] == getattr(rb, blk)[side]["score"]
    assert [h["selection_score"] for h in ra.history] == [h["selection_score"] for h in rb.history]
    parent = art.load_artifact(p2)
    if ra.outcome == update.OUTCOME_UPDATED:
        ca, cb = art.load_artifact(ra.artifact_path), art.load_artifact(rb.artifact_path)
        assert ca.is_v2 and cb.is_v2 and ca.cat_vocab == cb.cat_vocab == parent.cat_vocab == sa.meta.vocab
        assert all(np.array_equal(ca.tensors[k], cb.tensors[k]) for k in ca.tensors)
        assert ca.scope["dh_range"] == parent.scope["dh_range"]
