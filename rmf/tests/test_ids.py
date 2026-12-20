"""ids.py (stream ids, as-of metadata, categories) and config.py (section 22 loader)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rmf import config as C
from rmf.ids import (
    CATEGORY_FIELDS, N_CAT, UNKNOWN, InstrumentMeta, MetaTable, split_stream_id, stream_id,
)


# ----------------------------------------------------------------------------- stream ids
def test_stream_id_format_and_roundtrip():
    assert stream_id("BTCUSDT", 3600) == "BTCUSDT@3600.0"
    assert stream_id("SPY", 86400.0) == "SPY@86400.0"
    assert split_stream_id("BTCUSDT@3600.0") == ("BTCUSDT", 3600.0)
    # instrument ids are opaque: they may contain '@'
    sid = stream_id("A@B", 0.25)
    assert split_stream_id(sid) == ("A@B", 0.25)
    with pytest.raises(ValueError):
        split_stream_id("nobar")
    with pytest.raises(ValueError):
        split_stream_id("@3600.0")


def test_1h_and_1d_of_same_instrument_are_different_streams():
    assert stream_id("X", 3600) != stream_id("X", 86400)


# ----------------------------------------------------------------------------- metadata as-of
def rec(iid="X", **kw):
    r = dict(
        instrument_id=iid, economic_id=iid, asset_class="equity", quote_currency="USD", venue="V",
        calendar_id="cal", volume_kind="base", price_adjustment="none", roll_policy=None,
        effective_from_ns=100, effective_to_ns=None, available_at_ns=100, revision_id=0,
    )
    r.update(kw)
    return r


def test_instrument_meta_has_architecture_fields():
    names = list(InstrumentMeta.__dataclass_fields__)
    assert names == [
        "instrument_id", "economic_id", "asset_class", "quote_currency", "venue", "calendar_id",
        "volume_kind", "price_adjustment", "roll_policy", "effective_from_ns", "effective_to_ns",
        "available_at_ns", "revision_id",
    ]
    with pytest.raises(Exception):  # frozen
        MetaTable.from_records([rec()]).as_of("X", 100).asset_class = "z"


def test_category_fields_exclude_identifiers():
    assert CATEGORY_FIELDS == ("asset_class", "quote_currency", "calendar_id", "volume_kind", "price_adjustment")
    assert N_CAT == 5 and UNKNOWN == 0
    for banned in ("instrument_id", "economic_id", "venue", "symbol"):
        assert banned not in CATEGORY_FIELDS


def test_as_of_economic_validity_interval():
    t = MetaTable.from_records(
        [rec(effective_from_ns=100, effective_to_ns=400, asset_class="a"),
         rec(effective_from_ns=400, effective_to_ns=None, asset_class="b")]
    )
    assert t.as_of("X", 99) is None  # before economic validity
    assert t.as_of("X", 100).asset_class == "a"
    assert t.as_of("X", 399).asset_class == "a"
    assert t.as_of("X", 400).asset_class == "b"  # effective_to exclusive
    assert t.as_of("nope", 500) is None


def test_as_of_knowledge_time_blocks_retroactive_rows():
    # the second row is economically valid from 1000 but only *learned* at 2000
    t = MetaTable.from_records(
        [rec(effective_from_ns=100, effective_to_ns=1000, asset_class="old", available_at_ns=100),
         rec(effective_from_ns=1000, effective_to_ns=None, asset_class="new", available_at_ns=2000)]
    )
    # row "old" ended at 1000 and row "new" is unknown until 2000 -> nothing known in between
    assert t.as_of("X", 1500) is None
    assert t.as_of("X", 2500).asset_class == "new"


def test_metadata_correction_cannot_leak_into_older_cutoff():
    t = MetaTable.from_records(
        [rec(asset_class="equity", revision_id=0, available_at_ns=100),
         rec(asset_class="etf", revision_id=1, available_at_ns=500)]  # same effective key, learned at 500
    )
    assert t.as_of("X", 300).asset_class == "equity"
    assert t.as_of("X", 499).asset_class == "equity"
    assert t.as_of("X", 500).asset_class == "etf"
    assert t.as_of("X", 10_000).asset_class == "etf"  # highest available revision wins
    assert t.category_codes("X", 300)[0] != t.category_codes("X", 600)[0]


def test_correction_that_closes_the_interval():
    t = MetaTable.from_records(
        [rec(revision_id=0, available_at_ns=100, effective_to_ns=None),
         rec(revision_id=1, available_at_ns=200, effective_to_ns=300)]
    )
    assert t.as_of("X", 150) is not None
    assert t.as_of("X", 250) is not None
    assert t.as_of("X", 350) is None  # the highest revision of the key says it ended at 300


def test_category_codes_vocab_and_unknown():
    t = MetaTable.from_records(
        [rec("A", asset_class="equity", quote_currency="USD"), rec("B", asset_class="crypto", quote_currency="USDT")]
    )
    v = t.vocab
    assert v["asset_class"] == ["crypto", "equity"]  # sorted, built from the table
    a, b = t.category_codes("A", 200), t.category_codes("B", 200)
    assert a.dtype == np.int64 and a.shape == (N_CAT,)
    assert a[0] == 2 and b[0] == 1 and a[1] == 1 and b[1] == 2
    assert (t.category_codes("nobody", 200) == UNKNOWN).all()
    assert (t.category_codes("A", 5) == UNKNOWN).all()  # not yet valid
    # a value outside a frozen vocabulary maps to UNKNOWN
    t2 = t.with_vocab({**v, "asset_class": ["crypto"]})
    assert t2.category_codes("A", 200)[0] == UNKNOWN and t2.category_codes("B", 200)[0] == 1


def test_category_codes_grid_matches_pointwise():
    rows = [
        rec("A", effective_to_ns=500, asset_class="x"),
        rec("A", effective_from_ns=500, asset_class="y", available_at_ns=450),
        rec("A", effective_from_ns=500, asset_class="z", revision_id=1, available_at_ns=700),
        rec("B", asset_class="y"),
    ]
    t = MetaTable.from_records(rows)
    asofs = np.array([0, 99, 100, 449, 450, 499, 500, 699, 700, 10_000], dtype=np.int64)
    grid = t.category_codes_grid(["A", "B", "ghost"], asofs)
    assert grid.shape == (len(asofs), 3, N_CAT)
    for i, a in enumerate(asofs):
        for j, iid in enumerate(["A", "B", "ghost"]):
            assert (grid[i, j] == t.category_codes(iid, int(a))).all()


def test_economic_id_alias_and_invariance():
    t = MetaTable.from_records([rec("A1", economic_id="E"), rec("A2", economic_id="E"), rec("B", economic_id="F")])
    assert t.economic_id("A1") == t.economic_id("A2") == "E"
    assert t.economic_id("B") == "F"
    assert t.economic_id("unknown") == "unknown"
    with pytest.raises(ValueError):
        MetaTable.from_records([rec("A", economic_id="E"), rec("A", economic_id="F", revision_id=1)])
    with pytest.raises(ValueError):  # duplicate key
        MetaTable.from_records([rec(), rec()])


def test_from_dict_formats_defaults_and_iso():
    r = {"instrument_id": "X", "effective_from": "2020-01-01T00:00:00Z"}
    for obj in ([r], {"instruments": [r]}, {"X": {"effective_from": "2020-01-01T00:00:00+00:00"}}):
        t = MetaTable.from_dict(obj)
        m = t.as_of("X", 1_577_836_800 * 10**9)
        assert m is not None and m.revision_id == 0 and m.available_at_ns == m.effective_from_ns
        assert m.economic_id == "X" and m.asset_class == "unknown"
        assert m.effective_from_ns == 1_577_836_800 * 10**9
    with pytest.raises(Exception):
        MetaTable.from_dict([{"instrument_id": "X", "effective_from": "2020-01-01T00:00:00"}])  # naive ISO
    with pytest.raises(ValueError):
        MetaTable.from_dict([{"effective_from_ns": 1}])


def test_digest_changes_with_any_field(tmp_path):
    base = [rec("A"), rec("B")]
    d0 = MetaTable.from_records(base).digest()
    assert MetaTable.from_records(base).digest() == d0
    assert MetaTable.from_records(list(reversed(base))).digest() == d0  # order independent
    for field_, val in [("asset_class", "zz"), ("available_at_ns", 101), ("revision_id", 1), ("venue", "W"),
                        ("effective_to_ns", 999), ("economic_id", "Q")]:
        changed = [rec("A", **{field_: val}), rec("B")]
        assert MetaTable.from_records(changed).digest() != d0, field_
    p = tmp_path / "instruments.json"
    p.write_text(json.dumps({"instruments": base}))
    assert MetaTable.from_json(p).digest() == d0


# ----------------------------------------------------------------------------- config.py
def test_defaults_load_and_validate():
    cfg = C.load_config()
    assert cfg["schema_version"] == "rmf-config/v1"
    assert cfg["data"]["lookback"] == 64 and cfg["data"]["placebo"]["shift_max_bars"] == 400
    assert cfg["net"]["tcn_dilations"] == [1, 2, 4, 8, 16, 32]
    assert cfg["device"]["force_exit_on_hang"] is False


def test_defaults_cover_exactly_the_schema_minus_required():
    defaults = C.load_defaults()
    flat = C._flatten(defaults)
    required_without_default = {"bars.build_cutoff", "label.span_slack_seconds", "device.name", "hpo.space", "panels", "split"}
    # These REL/context switches deliberately stay absent from base SELF
    # configurations. They have explicit runtime defaults and opt-in tests.
    optional_without_default = {"budget.compact_hybrid_context", "net.cross_loc_bound",
                                "net.cross_loc_mass_floor", "train.joint_rel_l2"}
    assert set(flat) == set(C.SCHEMA) - required_without_default - optional_without_default
    # every command-required key is a real key
    for keys in C.COMMAND_REQUIRED.values():
        assert set(keys) <= set(C.SCHEMA)


def test_unknown_and_missing_keys_are_errors():
    with pytest.raises(C.ConfigError):
        C.load_config({"data": {"lookbak": 64}})
    with pytest.raises(C.ConfigError):
        C.load_config({"bogus": 1})
    with pytest.raises(C.ConfigError):
        C.load_config(overrides=["data.nope=1"])
    with pytest.raises(C.ConfigError):
        C.load_config(command="train")  # device.name, panels, split, span_slack missing
    with pytest.raises(C.ConfigError):
        C.load_config(command="import-bars")
    ok = C.load_config(overrides=['bars.build_cutoff="2025-01-01T00:00:00Z"'], command="import-bars")
    assert ok["bars"]["build_cutoff"].startswith("2025")
    with pytest.raises(C.ConfigError):
        C.load_config(command="not-a-command")
    with pytest.raises(C.ConfigError):
        C.validate_config({"data": {"lookback": 64}})  # schema_version missing


def test_types_and_ranges_validated():
    bad = [
        "data.lookback=4", "data.lookback=64.5", "data.lookback=true", 'data.lookback="64"',
        "data.universe_dropout_p=1.0", "data.universe_keep_min=0", "data.context_dropout=-0.1",
        "data.horizon_min=30", "data.pair_window=8", "net.d_model=65", 'net.mode="bogus"',
        "net.tcn_dilations=[1,0]", "calibration.bounds=[2.0,0.5]", "calibration.bounds=[0.5]",
        ["train.w_nll=0", "train.w_crps=0"], "feature.clip_ret=0", "feature.vol_warmup_bars=0",
        'label.horizon_clock="calendar"', "data.eval_dh=[[1]]", "data.eval_dh=[[1,0]]", "hpo.workers=2",
        'data.placebo.match_keys=["weekday","nope"]', "data.placebo.shift_min_bars=500",
        "net.tcn_dilations=[1]", "update.validation_fraction=1.0",
    ]
    for ov in bad:
        with pytest.raises(C.ConfigError):
            C.load_config(overrides=ov if isinstance(ov, list) else [ov])
    # integral floats are accepted for int keys and normalised
    cfg = C.load_config(overrides=["budget.max_vram_bytes=16e9", "data.lookback=64.0"])
    assert cfg["budget"]["max_vram_bytes"] == 16_000_000_000 and isinstance(cfg["data"]["lookback"], int)
    with pytest.raises(C.ConfigError):
        C.load_config(overrides=["noequals"])


def test_config_hash_covers_overrides():
    a = C.load_config()
    b = C.load_config(overrides=["data.batch=16"])
    c = C.load_config({"data": {"batch": 16}})
    assert C.config_hash(a) == C.config_hash(C.load_config())
    assert C.config_hash(a) != C.config_hash(b)
    assert C.config_hash(b) == C.config_hash(c)  # override or experiment file: same merged config, same hash


def test_experiment_file_split_panels_hpo_space(tmp_path):
    exp = {
        "device": {"name": "cpu"},
        "label": {"span_slack_seconds": 259200},
        "panels": [{"name": "P", "path": "data/p.parquet", "bar_seconds": 86400,
                    "target_streams": None, "context_streams": None, "exclude_streams": []}],
        "split": {"train_start": "2011-01-01T00:00:00Z", "train_end": "2019-01-01T00:00:00Z",
                  "validation_start": "2019-01-01T00:00:00Z", "validation_end": "2020-01-01T00:00:00Z",
                  "test_start": None, "test_end": None},
        "hpo": {"space": {"net.d_model": {"choices": [32, 64]},
                          "train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}}},
    }
    p = tmp_path / "exp.json"
    p.write_text(json.dumps(exp))
    cfg = C.load_config(p, command="hpo")
    assert cfg["split"]["train_end"].startswith("2019")
    assert C.iso_to_ns("1970-01-02T00:00:00Z") == 86400 * 10**9
    assert C.iso_to_ns("2020-01-01T01:00:00+01:00") == C.iso_to_ns("2020-01-01T00:00:00Z")
    with pytest.raises(C.ConfigError):
        C.iso_to_ns("2020-01-01T00:00:00")  # naive
    for mutate in (
        lambda e: e["split"].update(train_end="2010-01-01T00:00:00Z"),
        lambda e: e["split"].update(train_start="2011-01-01T00:00:00"),
        lambda e: e["split"].pop("validation_end"),
        lambda e: e["split"].update(test_start="2020-06-01T00:00:00Z"),
        lambda e: e["panels"][0].update(bogus=1),
        lambda e: e["panels"][0].update(bar_seconds=0),
        lambda e: e["hpo"]["space"].update({"not.a.key": {"choices": [1]}}),
        lambda e: e["hpo"]["space"].update({"net.d_model": {"low": 1}}),
    ):
        e2 = json.loads(json.dumps(exp))
        mutate(e2)
        with pytest.raises(C.ConfigError):
            C.load_config(e2, command="hpo")


def test_set_overrides_json_values():
    cfg = C.load_config(overrides=["data.delays=[0,1,2]", "net.mode=relational", "train.deterministic=true"])
    assert cfg["data"]["delays"] == [0, 1, 2] and cfg["train"]["deterministic"] is True
