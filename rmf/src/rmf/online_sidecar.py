"""Live calibration side-state, anytime-valid drift alarms and their automatic two-level response.

The artifact stays immutable: like the warm feature state, a JSON side-file carries per-(d, h) online calibrators
(``online_calibration``: AgACI level + exponentially forgotten PIT transport). A forecast issued at ``asof`` with
outcome time ``label_available`` enters the queue; at ``advance(now)`` every matured row (label_available <= now)
updates its cell in publication order (delayed feedback, Angelopoulos et al. 2023; Gibbs & Candes 2024). Overlapping
multi-bar outcomes are down-weighted by a deterministic fractional weight 1/h in both the AgACI step and the PIT
transport (no random thinning: the same matured rows give the same state on every machine and seed).

``PITEProcess`` is a betting martingale on the PIT stream (mixture over bets lambda * (|2u-1| - 1/2), mean zero under
uniform PITs): M_t > 1/delta is a drift alarm with false-alarm probability <= delta at any stopping time (Ville).
``CoverageCUSUM`` is a Page-Hinkley test on the coverage error. ``respond`` maps them to: "none", "yellow"
(fast forgetting of the online maps) or "red" (shadow refit: feedback.recalibrate_from_ledger + update gates).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .online_calibration import AgACICalibrator, ConformalPIDCalibrator, MultiQTCalibrator, OnlinePITTransport, _clock, _weight

SIDECAR_LEVEL_METHODS = ("agaci", "conformal_pid", "multiqt")   # calibration.online_method (agaci = earlier)

LAMBDAS = np.linspace(-1.8, 1.8, 13)


def _pits(u) -> np.ndarray:
    """PIT values in [0, 1]; a non-finite or out-of-range value is refused (NaN would stay in the e-process and the
    CUSUM for good)."""
    x = np.atleast_1d(np.asarray(u, dtype=np.float64))
    if not np.all(np.isfinite(x)) or np.any((x < 0.0) | (x > 1.0)):
        raise ValueError(f"PIT values must be finite and in [0, 1], got {x[~(np.isfinite(x) & (x >= 0) & (x <= 1))][:3]}")
    return x


@dataclass
class PITEProcess:
    """Betting e-process on PITs with two arms, averaged (an average of e-values is an e-value): a dispersion arm on
    |2u - 1| - 1/2 (too narrow / too wide) and a signed DIRECTION arm on u - 1/2 (level / bias drift). ``w`` in (0, 1]
    tempers a bet (the 1/h weight of overlapping outcomes): (1 + lambda psi)^w keeps the supermartingale property."""
    log_m: np.ndarray = field(default_factory=lambda: np.zeros(len(LAMBDAS)))
    n: int = 0
    log_m_dir: np.ndarray = field(default_factory=lambda: np.zeros(len(LAMBDAS)))

    def update(self, u, w: float = 1.0) -> float:
        w = _weight(w)
        for x in _pits(u):
            x = min(max(x, 0.0), 1.0)
            self.log_m += w * np.log1p(LAMBDAS * (abs(2.0 * x - 1.0) - 0.5))
            self.log_m_dir += w * np.log1p(LAMBDAS * (x - 0.5))
            self.n += 1
        return self.e_value()

    @staticmethod
    def _mix(lm) -> float:
        m = float(lm.max())
        log_average = m + math.log(float(np.exp(lm - m).mean()))
        # Saturate the reported alarm magnitude only. The running log
        # capital stays intact and can later fall below the threshold.
        maximum = np.finfo(np.float64).max
        return float(maximum) if log_average >= math.log(maximum) else math.exp(log_average)

    def e_value(self) -> float:
        return self._mix(np.concatenate((self.log_m, self.log_m_dir))) if self.n else 1.0


@dataclass
class CoverageCUSUM:
    target: float = 0.8
    delta: float = 0.005
    threshold: float = 8.0
    s: float = 0.0
    m: float = 0.0
    n: int = 0

    def update(self, u, w: float = 1.0) -> bool:
        w = _weight(w)
        for x in _pits(u):
            miss = float(abs(2.0 * x - 1.0) > self.target)
            self.s += float(w) * (miss - (1.0 - self.target) - self.delta)
            self.m = min(self.m, self.s)
            self.n += 1
        return self.s - self.m > self.threshold


def respond(e_value: float, cusum_alarm: bool, *, e_yellow: float = 20.0, e_red: float = 100.0) -> str:
    if e_value >= e_red or (cusum_alarm and e_value >= e_yellow):
        return "red"
    if e_value >= e_yellow or cusum_alarm:
        return "yellow"
    return "none"


@dataclass
class _Cell:
    agaci: AgACICalibrator
    transport: OnlinePITTransport
    eproc: PITEProcess
    cusum: CoverageCUSUM
    drift: "LevelScaleDrift | None" = None
    drift_kind: str = "none"
    alt: "ConformalPIDCalibrator | MultiQTCalibrator | None" = None   # level tracker when method != "agaci"


class OnlineCalibrationSidecar:
    """Per-(d, h) online calibration: AgACI level, PIT transport, e-process + CUSUM alarms (yellow / red), and the
    level-vs-scale drift split. ``on_red_callback(cell_key, kind)`` is called once when a cell turns red (``kind`` =
    the drift split's last verdict: "level" -> a recalibration suffices, "scale" -> refit); use it to trigger the
    shadow recalibration."""

    def __init__(self, target: float = 0.8, decay: float = 0.995, fast_decay: float = 0.97, seed: int = 0,
                 on_red_callback=None, method: str = "agaci"):
        if method not in SIDECAR_LEVEL_METHODS:
            raise ValueError(f"sidecar method must be one of {SIDECAR_LEVEL_METHODS}, got {method!r}")
        self.method = method
        self.on_red_callback = on_red_callback
        self.target, self.decay, self.fast_decay = float(target), float(decay), float(fast_decay)
        self.cells: dict[str, _Cell] = {}
        self.queue: list[tuple[int, str, float, int]] = []          # (label_available, cell, u, h)
        self.rng = np.random.default_rng(seed)
        self.status: dict[str, str] = {}
        # Missing key = unused cell. None = populated legacy cell of unknown vintage.
        self.last_label_at: dict[str, int | None] = {}

    def _cell(self, key: str) -> _Cell:
        if key not in self.cells:
            self.cells[key] = _Cell(AgACICalibrator(target=self.target), OnlinePITTransport(decay=self.decay),
                                    PITEProcess(), CoverageCUSUM(target=self.target), LevelScaleDrift())
            if self.method == "conformal_pid":
                self.cells[key].alt = ConformalPIDCalibrator(target=self.target)
            elif self.method == "multiqt":
                self.cells[key].alt = MultiQTCalibrator(targets=tuple(sorted({0.5, 0.8, 0.95, self.target})))
        return self.cells[key]

    @staticmethod
    def key(d: int, h: int) -> str:
        return f"{int(d)},{int(h)}"

    def record(self, d: int, h: int, u: float, label_available: int) -> None:
        """Queue the realised PIT of a forecast; it is used only once ``label_available <= now``."""
        when = _clock(label_available)
        if isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or h <= 0:
            raise ValueError("positive integer forecast horizon required")
        key = self.key(d, h)
        previous = self.last_label_at.get(key)
        if previous is not None and when < previous:
            raise ValueError("out-of-order outcome for this cell requires chronological replay")
        self.queue.append((when, key, float(_pits(u)[0]), int(h)))

    def acknowledge_recalibration(self, d: int, h: int) -> None:
        """The cell was recalibrated after an alarm: its e-process and CUSUM start afresh (a supermartingale that
        crossed the red level stays above it in expectation, so without a restart the cell stays red and the next
        drift never calls back)."""
        k = self.key(d, h)
        if k in self.cells:
            c = self.cells[k]
            c.eproc, c.cusum = PITEProcess(), CoverageCUSUM(target=self.target)
            if c.drift is not None:
                c.drift.reset()
            c.drift_kind = "none"
            c.transport.decay = self.decay
        self.status[k] = "none"

    def unavailable_at(self, d: int, h: int, asof: int) -> str | None:
        """Why this cell cannot be applied to a forecast at this time."""
        k = self.key(d, h)
        if k not in self.last_label_at:
            return None
        latest = self.last_label_at[k]
        if latest is None:
            return "unknown_label_time"
        return "future_labels" if latest > int(asof) else None

    def advance(self, now: int) -> dict:
        now = _clock(now)
        self.queue.sort(key=lambda r: r[0])
        ready = [r for r in self.queue if r[0] <= int(now)]
        self.queue = [r for r in self.queue if r[0] > int(now)]
        for i, (time, k, u, h) in enumerate(ready):
            c = self._cell(k)
            w = 1.0 / max(h, 1)                                       # 1/h: overlapping outcomes share information
            c.agaci.update_weighted(u, w)
            if c.alt is not None:                                     # every level tracker takes the 1/h weight
                c.alt.update_weighted(u, w)
            c.eproc.update(u, w)
            dk = c.drift.update(u, weight=w) if c.drift is not None else "none"
            if dk != "none":
                c.drift_kind = dk
            prev = self.status.get(k, "none")
            self.status[k] = respond(c.eproc.e_value(), c.cusum.update(u, w))
            # the forgetting rate of this observation follows the status it raised (before the transport update)
            c.transport.decay = self.fast_decay if self.status[k] != "none" else self.decay
            c.transport.update_weighted(u, w)
            previous = self.last_label_at.get(k, time)
            if previous is not None:
                self.last_label_at[k] = max(previous, time)
            if self.status[k] == "red" and prev != "red" and self.on_red_callback is not None:
                try:
                    self.on_red_callback(k, c.drift_kind)
                except BaseException:
                    # The triggering PIT is already consumed. Preserve the alarm and
                    # the rest of this batch, including rows queued by the callback.
                    self.queue[:0] = ready[i + 1:]
                    raise
                # the callback recalibrates: monitoring restarts, so a later drift alarms (and calls back) again
                self.acknowledge_recalibration(*map(int, k.split(",")))
        return dict(self.status)

    def level(self, d: int, h: int) -> float:
        """Nominal central level to request so the issued interval covers ``target``."""
        c = self._cell(self.key(d, h))
        if isinstance(c.alt, MultiQTCalibrator):
            return c.alt.level(self.target)
        return c.alt.level() if c.alt is not None else c.agaci.level()

    def transport(self, d: int, h: int, u):
        return self._cell(self.key(d, h)).transport.transport(u)

    def quantile_levels(self, d: int, h: int, levels):
        """Raw-law quantile levels that the recalibrated law maps to ``levels``."""
        return self._cell(self.key(d, h)).transport.quantile_level(levels)

    def to_json(self) -> str:
        def optional(x):
            return None if math.isnan(x) else x

        extra = {} if self.method == "agaci" else {"method": self.method, "alt": {
            k: ({"q": c.alt.q.tolist(), "n": c.alt.n} if isinstance(c.alt, MultiQTCalibrator) else
                {"q": c.alt.q, "int": c.alt._int, "base": c.alt._base, "s_mean": optional(c.alt._s_mean),
                 "s_prev": optional(c.alt._s_prev), "n": c.alt.n})
            for k, c in self.cells.items() if c.alt is not None}}
        return json.dumps({**extra, "target": self.target, "decay": self.decay, "fast_decay": self.fast_decay,
                           "queue": self.queue, "status": self.status, "last_label_at": self.last_label_at,
                           "cells": {k: {"a": c.agaci.a.tolist(), "logw": c.agaci.logw.tolist(),
                                         "counts": c.transport.counts.tolist(), "log_m": c.eproc.log_m.tolist(),
                                         "log_m_dir": c.eproc.log_m_dir.tolist(), "drift_kind": c.drift_kind,
                                         "en": c.eproc.n, "cs": [c.cusum.s, c.cusum.m, c.cusum.n],
                                         "an": c.agaci.n, "tn": c.transport.n,
                                         **({} if c.drift is None else {"drift": {
                                             "log_lvl": c.drift.log_lvl.tolist(), "log_scl": c.drift.log_scl.tolist(),
                                             "n": c.drift.n}})}
                                     for k, c in self.cells.items()}}, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str, *, on_red_callback=None) -> "OnlineCalibrationSidecar":
        """The saved sidecar; ``on_red_callback`` (not serialisable) is attached again when given."""
        d = json.loads(raw)
        s = cls(d["target"], d["decay"], d["fast_decay"], on_red_callback=on_red_callback,
                method=d.get("method", "agaci"))
        s.queue = [tuple(r) for r in d["queue"]]
        s.status = dict(d["status"])
        for k, c in d["cells"].items():
            cell = s._cell(k)
            cell.agaci.a, cell.agaci.logw = np.asarray(c["a"]), np.asarray(c["logw"])
            cell.transport.counts = np.asarray(c["counts"])
            cell.eproc.log_m, cell.eproc.n = np.asarray(c["log_m"]), int(c["en"])
            cell.cusum.s, cell.cusum.m, cell.cusum.n = c["cs"][0], c["cs"][1], int(c["cs"][2])
            if "log_m_dir" in c:
                cell.eproc.log_m_dir = np.asarray(c["log_m_dir"])
            cell.drift_kind = c.get("drift_kind", "none")
            cell.agaci.n, cell.transport.n = int(c.get("an", cell.agaci.n)), int(c.get("tn", cell.transport.n))
            if cell.agaci.n or cell.transport.n or cell.eproc.n or np.any(cell.transport.counts):
                stamp = d.get("last_label_at", {}).get(k)
                if stamp is not None and type(stamp) is not int:
                    raise ValueError("invalid last_label_at")
                s.last_label_at[k] = stamp
            if "drift" in c and cell.drift is not None:       # the level / scale e-processes continue (older: restart)
                cell.drift.log_lvl = np.asarray(c["drift"]["log_lvl"], dtype=np.float64)
                cell.drift.log_scl = np.asarray(c["drift"]["log_scl"], dtype=np.float64)
                cell.drift.n = int(c["drift"]["n"])
            a = d.get("alt", {}).get(k)
            if a is not None and isinstance(cell.alt, MultiQTCalibrator):
                cell.alt.q, cell.alt.n = np.asarray(a["q"], dtype=np.float64), int(a["n"])
            elif a is not None and cell.alt is not None:
                cell.alt.q, cell.alt._int, cell.alt._base = float(a["q"]), float(a["int"]), float(a["base"])
                cell.alt._s_mean = math.nan if a["s_mean"] is None else float(a["s_mean"])
                cell.alt._s_prev = math.nan if a["s_prev"] is None else float(a["s_prev"])
                cell.alt.n = int(a["n"])
            # an alarmed cell resumes with the fast forgetting it had when it was saved
            cell.transport.decay = s.fast_decay if s.status.get(k, "none") != "none" else s.decay
        return s


class LevelScaleDrift:
    """Separates a LEVEL drift (the probit PIT z = Phi^-1(u) shifts its mean: a recalibration of the location /
    level suffices) from a SCALE / skill drift (E z^2 departs from 1: the dispersion of the model is wrong, refit).
    Two betting processes share one false-alarm budget equally. The bound is per monitoring run
    under conditionally uniform PITs. Overlap weighting alone cannot guarantee that assumption."""

    LAM = np.linspace(-0.5, 0.5, 11)
    Z2_CAP = 7.0
    Z2_CAP_MEAN = 0.9851590286579602     # E[min(z^2, 7)] under N(0, 1) (the truncated statistic's own null mean)
    SCALE_DIV = 3.01                     # >= max|lambda| (7 - E) = 3.0074: every scale bet stays positive

    def __init__(self, delta: float = 0.05):
        self.delta = float(delta)
        if not 0. < self.delta < 1.:
            raise ValueError("drift delta must be in (0, 1)")
        self.reset()

    def reset(self) -> None:
        self.log_lvl = np.zeros(len(self.LAM))
        self.log_scl = np.zeros(len(self.LAM))
        self.n = 0

    def update(self, u, weight: float = 1.) -> str:
        """Temper both log bets for overlapping labels. n counts observations."""
        from scipy.special import ndtri
        if not 0. < weight <= 1.:
            raise ValueError("drift weight must be in (0, 1]")
        if not 0. <= float(u) <= 1.:
            raise ValueError("drift PIT must be in [0, 1]")
        z = float(ndtri(min(max(float(u), 1e-9), 1 - 1e-9)))
        lam = self.LAM
        # E exp(l z - l^2/2) = 1 and E (1 + l (min(z^2, 7) - E[min(z^2, 7)]) / 3.01) = 1 under N(0, 1): fair bets.
        # (Centring the truncated z^2 on 1 gave E[bet] > 1 for l < 0 -- not an e-process: 9 % first false alarms in
        # 20 000 calibrated PITs against the delta = 5 % bound.)
        self.log_lvl += weight * (lam * z - lam * lam / 2)
        self.log_scl += weight * np.log(1 + lam * (min(z * z, self.Z2_CAP) - self.Z2_CAP_MEAN) / self.SCALE_DIV)
        self.n += 1
        e_l = PITEProcess._mix(self.log_lvl)
        e_s = PITEProcess._mix(self.log_scl)
        threshold = 2. / self.delta  # either process can trigger a restart
        kind = "scale" if e_s >= threshold else ("level" if e_l >= threshold else "none")
        if kind != "none":
            self.reset()
        return kind
