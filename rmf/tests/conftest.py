"""Shared fixtures for the data-layer tests."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

import release_shape as RS
from rmf import config as C
from rmf.bars import validate_bars
from rmf.features import FeatureConfig, Prepared, prepare
from rmf.ids import MetaTable
from rmf.labels import LabelConfig
from rmf.sampler import DataConfig, PanelSpec
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

DAY_S = 86400.0
HOUR_S = 3600.0


# The read-only diagnostic scripts (rmf/scripts/dense_diagnostic.py, ...) hide the GPU at
# import time (``CUDA_VISIBLE_DEVICES=""``: a diagnostic never competes with a training run).  Tests import them as
# modules, which would hide the GPU from every later test of the same process (test_device's cuda test then fails with
# "Invalid device id").  The environment value seen when the test session started is restored around every test.
import os as _os

_ORIG_CUDA_VISIBLE = _os.environ.get("CUDA_VISIBLE_DEVICES")


def _restore_cuda_visible() -> None:
    if _ORIG_CUDA_VISIBLE is None:
        _os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        _os.environ["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE


def pytest_collection_finish(session):          # modules imported during collection
    _restore_cuda_visible()


@pytest.fixture(autouse=True)
def _gpu_visibility_is_not_changed_by_imports():
    _restore_cuda_visible()
    yield
    _restore_cuda_visible()


@dataclass
class World:
    bars: pd.DataFrame
    instruments: dict
    meta: MetaTable
    store: Store
    prepared: Prepared
    panel: PanelSpec
    cfg: dict
    fcfg: FeatureConfig
    dcfg: DataConfig
    lcfg: LabelConfig
    truth: dict = field(default_factory=dict)


def small_overrides(net: str = "release") -> list[str]:
    """Short windows so tests stay fast; semantics are identical to the defaults.  ``net="release"`` (default): the network
    section is the release SELF shape (``release_shape.py``; purge plan phase 2), so a world's config never names a
    removed network by default.  ``net="defaults"``: the network of ``defaults.json`` (the pilot family B) -- for a file
    that enumerates its networks itself on top of the defaults (``test_rel_wiring``, ``test_scale_encoder_wiring``)."""
    base = [
        "data.lookback=16", "data.context_lookback=16", "data.pair_window=32", "data.min_observed=8",
        "data.placebo.shift_min_bars=20", "data.placebo.shift_max_bars=200",
        "label.span_slack_seconds=0",
    ]
    if net == "defaults":
        return base
    if net != "release":
        raise ValueError(f"small_overrides: net={net!r} (release | defaults)")
    return base + [o for o in RS.overrides("self") if o.startswith("net.")]


@pytest.fixture(scope="session")
def cfg_default() -> dict:
    """Defaults only (+ the one key that has no default)."""
    return C.load_config(overrides=["label.span_slack_seconds=0"])


@pytest.fixture(scope="session")
def cfg_small() -> dict:
    return C.load_config(overrides=small_overrides())


def build_world(
    bars: pd.DataFrame,
    instruments: dict,
    cfg: dict,
    *,
    bar_seconds: float,
    targets: list[str] | None = None,
    contexts: list[str] | None = None,
    name: str = "world",
    exclude_same_economic_id: bool = True,
    ohlc_tol: float = 1e-6,
    allow_close_only: bool = True,
) -> World:
    bars, _ = validate_bars(bars, ohlc_tol=ohlc_tol, allow_close_only=allow_close_only, build_cutoff_ns=None)
    meta = MetaTable.from_dict(instruments)
    store = Store.build(bars, meta, name=name)
    fcfg = FeatureConfig.from_config(cfg)
    prepared = prepare(store, fcfg)
    sids = [s for s in store.streams if abs(store.bar_seconds(s) - bar_seconds) < 1e-9]
    panel = PanelSpec(
        name, list(targets if targets is not None else sids), list(contexts if contexts is not None else store.streams),
        bar_seconds, exclude_same_economic_id,
    )
    return World(
        bars, instruments, meta, store, prepared, panel, cfg, fcfg, DataConfig.from_config(cfg),
        LabelConfig.from_config(cfg), instruments.get("truth", {}),
    )


@pytest.fixture(scope="session")
def make_world():
    """Factory: ``make_world(kind, n_streams, n_bars, bar_seconds, seed, cfg=..., **synthetic_kwargs)``."""

    def _make(kind="leadlag", n_streams=6, n_bars=600, bar_seconds=DAY_S, seed=1, cfg=None, **kw) -> World:
        cfg = cfg if cfg is not None else C.load_config(overrides=small_overrides())
        bars, inst = make_synthetic_bars(kind, n_streams, n_bars, bar_seconds, seed, **kw)
        return build_world(bars, inst, cfg, bar_seconds=bar_seconds)

    return _make


def merge_synthetic(parts: list[tuple[pd.DataFrame, dict]]) -> tuple[pd.DataFrame, dict]:
    """Concatenate synthetic worlds (use distinct ``prefix`` values)."""
    bars = pd.concat([p[0] for p in parts], ignore_index=True)
    recs = [r for p in parts for r in p[1]["instruments"]]
    return bars, {"instruments": recs, "truth": [p[1]["truth"] for p in parts]}


def mk_bars(
    closes,
    close_times_ns,
    *,
    bar_seconds: float = DAY_S,
    iid: str = "X",
    available_lag_ns: int = 0,
    volume=None,
    ohlc: bool = True,
) -> pd.DataFrame:
    """Hand-made single-stream bar table (open=prev close, high/low bracket open/close)."""
    c = np.asarray(closes, dtype=float)
    ct = np.asarray(close_times_ns, dtype=np.int64)
    o = np.concatenate([[c[0]], c[:-1]])
    hi = np.maximum(o, c) * 1.001
    lo = np.minimum(o, c) * 0.999
    n = len(c)
    bar_ns = int(round(bar_seconds * 1e9))
    df = pd.DataFrame(
        {
            "instrument_id": np.full(n, iid, dtype=object),
            "bar_seconds": np.full(n, float(bar_seconds)),
            "bar_open": ct - bar_ns,
            "bar_close": ct,
            "available_at": ct + available_lag_ns,
            "received_at": ct + available_lag_ns,
            "revision_id": np.zeros(n, dtype=np.int32),
            "open": o if ohlc else np.nan,
            "high": hi if ohlc else np.nan,
            "low": lo if ohlc else np.nan,
            "close": c,
            "volume": np.full(n, np.nan) if volume is None else np.asarray(volume, dtype=float),
        }
    )
    return df


def meta_for(*iids: str, **over) -> MetaTable:
    recs = []
    for i in iids:
        r = {"instrument_id": i, "economic_id": i, "asset_class": "equity", "quote_currency": "USD",
             "venue": "V", "calendar_id": "c", "volume_kind": "base", "price_adjustment": "none",
             "effective_from_ns": 0}
        r.update(over)
        recs.append(r)
    return MetaTable.from_records(recs)


def dh_arrays(pairs):
    d = np.array([p[0] for p in pairs], dtype=np.int64)
    h = np.array([p[1] for p in pairs], dtype=np.int64)
    return d, h


def tstat(x: np.ndarray, y: np.ndarray) -> float:
    """t-statistic of the OLS slope of y on x (with intercept)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xc = x - x.mean()
    beta = (xc * (y - y.mean())).sum() / (xc**2).sum()
    resid = y - y.mean() - beta * xc
    se = np.sqrt((resid**2).sum() / (len(x) - 2) / (xc**2).sum())
    return float(beta / se)
