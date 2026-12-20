"""From-scratch target-history GRU reference for paired probabilistic research."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, log1p
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from rmf.dist import gmm_nll
from rmf.features import FEATURE_NAMES, season_scalars

from .inputs import ns_vector, query, timestamp
from .laws import GaussianMixture, NumericalRefusal


FEATURE_SCHEMA = "latvora-gru-native-target-history/v1"
NATIVE_FEATURES = ("ret", "range", "body", "gap", "relvol", "vol_present",
                   "ohlc_present", "gap_obs", "vol_ratio")
FEATURES = (*NATIVE_FEATURES, "log_observed_gap_bars", "log_publication_lag_bars")
QUERY_FEATURES = ("log1p_delay", "log_horizon", "sin_utc_hour", "cos_utc_hour", "sin_utc_weekday", "cos_utc_weekday")
_NATIVE_COLUMNS = [FEATURE_NAMES.index(name) for name in NATIVE_FEATURES]
_MASKS = [FEATURES.index(name) for name in ("vol_present", "ohlc_present")]
_VOLUME = FEATURES.index("relvol")
_OHLC = [FEATURES.index(name) for name in ("range", "body", "gap")]
WINDOW = 64
SEEDS = (11, 23, 47)
SIGMA_FLOOR_Z = 0.05


@dataclass(frozen=True)
class GRURow:
    """One as-of target history supplied by the campaign runner."""

    x: np.ndarray
    event_ns: np.ndarray
    available_ns: np.ndarray
    asof_ns: int
    reference_ns: int
    feature_available_ns: int
    bar_seconds: int
    delay: int
    horizon: int
    protocol_scale: float
    feature_schema: str = FEATURE_SCHEMA

    def validate(self, bar_seconds, cells):
        asof = timestamp(self.asof_ns)
        reference = timestamp(self.reference_ns)
        known = timestamp(self.feature_available_ns)
        cell = query(self.delay, self.horizon)
        if (isinstance(self.bar_seconds, bool) or not isinstance(self.bar_seconds, Integral)
                or self.bar_seconds != bar_seconds or cell not in cells or self.feature_schema != FEATURE_SCHEMA):
            raise ValueError("GRU input resolution, target-bar query or feature schema does not match")
        x = np.asarray(self.x, dtype=np.float64)
        if (x.ndim != 2 or x.shape[1] != len(FEATURES) or not 1 <= len(x) <= WINDOW
                or not np.isfinite(x).all() or not np.isin(x[:, _MASKS], [0., 1.]).all()):
            raise ValueError("GRU history needs finite observed tokens and binary feature masks")
        no_volume = x[:, _MASKS[0]] == 0.
        no_ohlc = x[:, _MASKS[1]] == 0.
        if (x[no_volume, _VOLUME] != 0.).any() or (x[no_ohlc][:, _OHLC] != 0.).any():
            raise ValueError("GRU absent OHLC and relative-volume features require native zero sentinels")
        event = ns_vector(self.event_ns, len(x))
        visible = ns_vector(self.available_ns, len(x))
        if (event[-1] != reference or (event[1:] <= event[:-1]).any() or (visible < event).any()
                or visible.max() > known or known > asof):
            raise ValueError("GRU history must be ordered, visible by as-of and end at the reference event")
        if not isfinite(self.protocol_scale) or self.protocol_scale <= 0.:
            raise ValueError("GRU requires positive finite as-of protocol scale")
        return x


def row_from_prepared(stream, *, asof_ns, snapshot_asof_ns, reference_ns, delay, horizon, protocol_scale):
    """Build a row from native features of the as-of vintage declared by the caller.

    Native prepared streams have non-decreasing first-publication times. For a
    revised stream the runner must prepare that exact forecast snapshot. The
    first-publication time is kept for the lag feature; feature availability
    records the snapshot cutoff because selected values may include revisions.
    """
    asof, reference = timestamp(asof_ns), timestamp(reference_ns)
    d, h = query(delay, horizon)
    if timestamp(snapshot_asof_ns) != asof:
        raise ValueError("GRU requires the prepared vintage at the requested as-of")
    bar_seconds = float(stream.bar_seconds)
    if not isfinite(bar_seconds) or bar_seconds <= 0. or not bar_seconds.is_integer():
        raise ValueError("GRU needs an integral positive bar resolution")
    visible, event = stream.available, stream.close_time
    end = int(np.searchsorted(visible, asof, side="right"))
    if end == 0 or int(event[end - 1]) != reference or not stream.obs[end - 1]:
        raise ValueError("GRU reference must be the latest visible observed target bar")
    start = max(0, end - WINDOW)
    sel = start + np.flatnonzero(stream.obs[start:end])
    event, visible = event[sel], visible[sel]
    # Subtract Python integers first to preserve short lags without int64 overflow.
    gap = np.array([0, *(int(b) - int(a) for a, b in zip(event[:-1], event[1:]))], dtype=np.float64)
    lag = np.array([int(a) - int(e) for a, e in zip(visible, event)], dtype=np.float64)
    if (gap < 0).any() or (lag < 0).any():
        raise ValueError("GRU prepared stream has invalid observed event or availability times")
    units = 1e9 * bar_seconds
    x = np.column_stack((stream.X[np.ix_(sel, _NATIVE_COLUMNS)],
                         np.log1p(gap / units), np.log1p(lag / units)))
    row = GRURow(x, event, visible, asof, reference, asof, int(bar_seconds), d, h, protocol_scale)
    row.validate(int(bar_seconds), {(d, h)})
    for array in (x, event, visible):
        array.setflags(write=False)
    return row


@dataclass(frozen=True)
class GRUPlan:
    bar_seconds: int
    cells: tuple[tuple[int, int], ...]
    stop_start_ns: int
    fit_end_ns: int
    batch_size: int
    max_epochs: int
    max_updates: int
    patience: int
    min_rows_per_cell: int = 32
    learning_rate: float = 0.001

    def __post_init__(self):
        if (not all(type(v) is int and v > 0 for v in
                    (self.bar_seconds, self.batch_size, self.max_epochs, self.max_updates,
                     self.patience, self.min_rows_per_cell))
                or timestamp(self.stop_start_ns) >= timestamp(self.fit_end_ns)
                or not isfinite(self.learning_rate) or self.learning_rate <= 0.):
            raise ValueError("invalid frozen GRU training plan")
        if not self.cells or len(set(self.cells)) != len(self.cells) or any(query(*c) != c for c in self.cells):
            raise ValueError("GRU plan requires unique target-bar cells")


@dataclass(frozen=True)
class CellSupport:
    delay: int
    horizon: int
    fit_rows: int
    stop_rows: int
    objective_weight: float


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    updates: int
    stop_nll_z: float


class _GRUGMM(nn.Module):
    def __init__(self):
        super().__init__()
        options = {"device": "cpu", "dtype": torch.float32}
        self.encoder = nn.GRU(len(FEATURES), 64, num_layers=2, batch_first=True, **options)
        self.head = nn.Sequential(nn.Linear(64 + len(QUERY_FEATURES), 64, **options), nn.SiLU(), nn.Linear(64, 12, **options))

    def forward(self, padded, lengths, cells):
        packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        _, state = self.encoder(packed)
        logits, location, raw_scale = self.head(torch.cat((state[-1], cells), dim=-1)).chunk(3, dim=-1)
        return logits, location, SIGMA_FLOOR_Z + softplus(raw_scale)


def _normalizer(rows, fit):
    total = np.zeros(len(FEATURES))
    squares = np.zeros(len(FEATURES))
    n_tokens = 0
    for i in fit:
        x = np.asarray(rows[i].x, dtype=np.float64)
        total += x.sum(0)
        squares += np.square(x).sum(0)
        n_tokens += len(x)
    mean = total / n_tokens
    std = np.sqrt(np.maximum(squares / n_tokens - mean ** 2, 0.0))
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise NumericalRefusal("non-finite GRU fit-side history moments")
    std[std <= 1e-12 * np.maximum(np.abs(mean), 1.)] = 1.
    mean[_MASKS], std[_MASKS] = 0., 1.
    mean.setflags(write=False)
    std.setflags(write=False)
    return mean, std, n_tokens


def _batch(rows, mean, std):
    sequences = [torch.from_numpy(((row.x - mean) / std).astype(np.float32)) for row in rows]
    padded = pad_sequence(sequences, batch_first=True)
    durations = np.array([(log1p(row.delay), log(row.horizon)) for row in rows])
    asof = np.fromiter((row.asof_ns for row in rows), dtype=np.int64, count=len(rows))
    cells = torch.from_numpy(np.column_stack((durations, season_scalars(asof))).astype(np.float32))
    if not torch.isfinite(padded).all() or not torch.isfinite(cells).all():
        raise NumericalRefusal("non-finite normalized GRU batch")
    return padded, [len(x) for x in sequences], cells


@dataclass(frozen=True)
class FittedGRU:
    plan: GRUPlan
    seed: int
    network: nn.Module
    feature_mean: np.ndarray
    feature_std: np.ndarray
    fit_tokens: int
    cell_support: tuple[CellSupport, ...]
    trace: tuple[EpochResult, ...]
    best: EpochResult
    stop_reason: str
    torch_version: str
    intraop_threads: int
    trainable_parameters: int
    device: str = "cpu"

    def predict(self, rows: Sequence[GRURow]):
        """Return one physical log-return GaussianMixture per supported row."""
        cells = set(self.plan.cells)
        output = []
        with torch.no_grad():
            for first in range(0, len(rows), self.plan.batch_size):
                block = rows[first:first + self.plan.batch_size]
                for row in block:
                    row.validate(self.plan.bar_seconds, cells)
                    if row.asof_ns < self.plan.fit_end_ns:
                        raise ValueError("GRU forecast precedes frozen fit boundary")
                logits, loc, scale = self.network(*_batch(block, self.feature_mean, self.feature_std))
                weights = torch.softmax(logits.double(), dim=-1).numpy()
                b = np.array([row.protocol_scale for row in block], dtype=np.float64)[:, None]
                loc, scale = loc.double().numpy() * b, scale.double().numpy() * b
                if (not np.isfinite(weights).all() or (weights <= 0.).any()
                        or not np.isfinite(loc).all() or not np.isfinite(scale).all() or (scale <= 0.).any()):
                    raise NumericalRefusal("invalid GRU Gaussian-mixture forecast")
                output.extend(GaussianMixture(w, m, s) for w, m, s in zip(weights, loc, scale))
        return output


def _split(rows, labels, maturities, plan):
    n = len(rows)
    y = np.asarray(labels, dtype=np.float64)
    maturity = ns_vector(maturities, n)
    if y.shape != (n,):
        raise ValueError("GRU labels must match forecast rows")
    asof = np.fromiter((timestamp(row.asof_ns) for row in rows), dtype=np.int64, count=n)
    if (asof >= plan.fit_end_ns).any() or (maturity <= asof).any():
        raise ValueError("GRU training requires prior anchors and later label availability")
    fit = np.flatnonzero((asof < plan.stop_start_ns) & (maturity < plan.stop_start_ns))
    stop = np.flatnonzero((asof >= plan.stop_start_ns) & (maturity < plan.fit_end_ns))
    cells = set(plan.cells)
    z = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)
    counts = []
    for selected in (fit, stop):
        observed = Counter((rows[i].delay, rows[i].horizon) for i in selected)
        if any(observed[cell] < plan.min_rows_per_cell for cell in plan.cells):
            raise ValueError("GRU fit and stop slices require mature support in every declared cell")
        counts.append(observed)
        for i in selected:
            row = rows[i]
            row.validate(plan.bar_seconds, cells)
            z[i] = y[i] / row.protocol_scale
            weights[i] = len(selected) / (len(cells) * observed[row.delay, row.horizon])
        if not np.isfinite(z[selected]).all():
            raise ValueError("GRU used labels must be finite after standardization")
    support = tuple(CellSupport(d, h, counts[0][d, h], counts[1][d, h], 1. / len(cells))
                    for d, h in plan.cells)
    return fit, stop, z, weights, support


def fit_gru(rows: Sequence[GRURow], labels, label_available_ns, *, plan: GRUPlan, seed: int) -> FittedGRU:
    """Train on the purged fit slice and keep the earliest minimum stop-NLL checkpoint."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("GRU seed must be in the frozen 11/23/47 roster")
    fit, stop, z, weights, support = _split(rows, labels, label_available_ns, plan)
    mean, std, n_tokens = _normalizer(rows, fit)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = _GRUGMM()
    order_rng = torch.Generator(device="cpu").manual_seed(seed)
    optim = torch.optim.AdamW(network.parameters(), lr=plan.learning_rate, weight_decay=1e-4, foreach=False)

    def batch_score(idx):
        logits, loc, scale = network(*_batch([rows[i] for i in idx], mean, std))
        losses = gmm_nll(logits.double(), loc.double(), scale.double(), torch.from_numpy(z[idx]))
        if not torch.isfinite(losses).all():
            raise NumericalRefusal("non-finite GRU training or stopping NLL")
        return losses * torch.from_numpy(weights[idx])

    updates, stale = 0, 0
    trace, best, best_state = [], None, None
    reason = "MAX_EPOCHS"
    for epoch in range(1, plan.max_epochs + 1):
        network.train()
        order = fit[torch.randperm(len(fit), generator=order_rng, device="cpu").numpy()]
        for first in range(0, len(order), plan.batch_size):
            idx = order[first:first + plan.batch_size]
            optim.zero_grad(set_to_none=True)
            loss = batch_score(idx).mean()
            loss.backward()
            try:
                nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
            except RuntimeError as exc:
                raise NumericalRefusal("non-finite GRU gradient norm") from exc
            optim.step()
            updates += 1
            if updates >= plan.max_updates:
                break

        network.eval()
        with torch.no_grad():
            total = sum(float(batch_score(stop[i:i + plan.batch_size]).sum())
                        for i in range(0, len(stop), plan.batch_size))
        step = EpochResult(epoch, updates, total / len(stop))
        trace.append(step)
        if best is None or step.stop_nll_z < best.stop_nll_z:
            best = step
            best_state = {k: value.detach().clone() for k, value in network.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if updates >= plan.max_updates:
            reason = "MAX_UPDATES"
            break
        if stale >= plan.patience:
            reason = "EARLY_STOP"
            break

    network.load_state_dict(best_state)
    network.eval()
    count = sum(p.numel() for p in network.parameters() if p.requires_grad)
    network.requires_grad_(False)
    return FittedGRU(plan, seed, network, mean, std, n_tokens, support, tuple(trace), best,
                     reason, str(torch.__version__), torch.get_num_threads(), count)


def predict_gru_ensemble(members: Sequence[FittedGRU], rows: Sequence[GRURow]):
    """Pool the three independent seed laws per row before the proper scores."""
    seeds = {member.seed: member for member in members}
    if len(members) != len(SEEDS) or set(seeds) != set(SEEDS):
        raise ValueError("GRU ensemble requires one fitted model per frozen seed")
    if any(seeds[seed].plan != seeds[SEEDS[0]].plan for seed in SEEDS):
        raise ValueError("GRU ensemble requires one shared frozen fit plan")
    return [GaussianMixture.union(laws) for laws in zip(*(seeds[seed].predict(rows) for seed in SEEDS))]
