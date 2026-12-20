"""Opt-in enrichment of issued forecasts and an opt-in serving wrapper (the canonical ``Forecast`` and
``api.predict`` are unchanged; call these on their output).

- ``enrich``: from a log-return mixture (weights, loc, scale) -> lower / upper VaR and ES (``tailrisk.gmm_var_es``),
  barrier touch probabilities at 1/2/3 mixture sd (reflection principle), expected intra-horizon drawdown,
  P(R > c) / P(R < -c) of the SIMPLE return R = exp(r) - 1 after costs (log thresholds log1p(+-c)), the expected
  simple return and its long / short value after costs, and (with a seed/architecture ensemble) the
  aleatoric / epistemic split and CRPS disagreement (``uncertainty.decompose``).
- ``decide``: Venn-Abers gate + ES-penalised fractional Kelly + epistemic veto (``decision_sizing.size``).
- ``LiveServing``: predict -> online calibration sidecar (level / PIT transport per (d, h), drift status) -> pre-emit
  health gate with the degradation ladder (``health.serve``) -> enrichment. Matured outcomes are fed back through
  ``observe`` (PIT of the realised return under the issued mixture) and applied at ``advance(now)`` only.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from . import tailrisk as TR
from .decision_sizing import size
from .health import LatencyTracker, serve
from .online_sidecar import OnlineCalibrationSidecar
from .uncertainty import PITDiagnostics, calibrated_rows, decompose


def _mix(weights, loc, scale):
    w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    m, s = (np.asarray(v, dtype=np.float64).reshape(1, -1) for v in (loc, scale))
    if (w.shape != m.shape or w.shape != s.shape or not np.isfinite(w).all() or (w < 0).any()
            or not (w > 0).any() or not np.isfinite(w.sum())):
        raise ValueError("invalid mixture weights or dimensions")
    live = w[0] > 0
    w, m, s = (v[:, live] for v in (w, m, s))
    if not (np.isfinite(m).all() and np.isfinite(s).all() and (s > 0).all()):
        raise ValueError("invalid active mixture parameters")
    return w / w.sum(), m, s


def _tail_simple(logits, m, s, cutoff, upper):
    """Conditional arithmetic mean via the exponentially tilted normal CDF."""
    from scipy.special import log_ndtr, logsumexp
    sign = -1. if upper else 1.
    z = (cutoff - m) / s
    mass = logsumexp(logits + log_ndtr(sign * z))
    if np.max(np.abs(m) + s) < 1.e-6:
        # Subtract the two nearby CDFs analytically before rounding to gross returns near 1.
        a, step = sign * z, -sign * s
        shift = m + .5 * s**2
        with np.errstate(over="ignore", invalid="ignore"):
            x = np.clip(a, -40., 40.)
            delta = (np.exp(-.5*x*x) / math.sqrt(2.*math.pi) * step
                     * (1. - x*step/2. + (x*x-1.)*step**2/6.))
        cond = np.exp(logits + log_ndtr(a) - mass)
        return float((cond * np.expm1(shift) + np.exp(logits + shift - mass) * delta).sum())
    gross = logsumexp(logits + m + .5 * s**2 + log_ndtr(sign * (z - s)))
    return float(np.expm1(gross - mass))


def enrich(weights, loc, scale, *, cost: float = 0.0, alpha: float = 0.05, members: Sequence | None = None) -> dict:
    if not (0.0 <= float(cost) < 1.0):
        raise ValueError(f"cost is a simple-return fraction in [0, 1), got {cost!r}")
    w, m, s = _mix(weights, loc, scale)
    from . import dist
    if not 0. < alpha < 1.:
        raise ValueError("alpha must be strictly between 0 and 1")
    logits = dist._np_log_weights(w)
    lg = torch.as_tensor(logits)
    mt, st = torch.as_tensor(m), torch.as_tensor(s)
    with torch.no_grad():
        v_lo, e_lo = TR.gmm_var_es(lg, mt, st, alpha)
        v_hi, e_hi = TR.gmm_var_es(lg, -mt, st, alpha)
    mean = float((w * m).sum())
    sd = math.sqrt(float(dist.gmm_var_np(logits, m, s)[0]))
    # the mixture is of LOG returns: a simple-return cost c is the log threshold log1p(+-c); E[exp(r)] - 1 is the
    # expected simple return (lognormal Jensen term), signed per side
    e_simple = float(dist.gmm_arith_mean_np(logits, m, s)[0])
    baseline = float(dist.gmm_arith_mean_np(logits, m - mean, s)[0])
    excess = (1. + baseline) * math.expm1(mean) if mean < 0. else -(1. + e_simple) * math.expm1(-mean)
    e_long, e_short = e_simple - float(cost), -e_simple - float(cost)
    out = {"mean": mean, "sd": sd, "var_lo": float(v_lo), "es_lo": float(e_lo), "var_hi": float(-v_hi),
           "es_hi": float(-e_hi), "baseline_simple_return": baseline, "location_excess_simple": excess,
           "simple_var": float(dist.gmm_arith_var_np(logits, m, s)[0]),
           "es_lo_simple": _tail_simple(logits, m, s, float(v_lo), False),
           "es_hi_simple": _tail_simple(logits, m, s, float(-v_hi), True),
           "p_up_after_cost": float(dist.gmm_prob_above_np(logits, m, s, np.array([math.log1p(cost)]))[0]),
           "p_down_after_cost": float(dist.gmm_cdf_np(logits, m, s, np.array([math.log1p(-cost)]))[0]),
           "expected_simple_return": e_simple, "e_long_after_cost": e_long, "e_short_after_cost": e_short,
           "mean_after_cost": max(e_long, e_short),
           "touch_prob": {f"{k}sd": float(TR.gmm_touch_prob(w, m, s, k * sd)[0]) for k in (1, 2, 3)},
           "expected_drawdown": float(TR.expected_drawdown(w, m, s)[0])}
    if members:
        mem = [_mix(*mm) for mm in members]
        means = [dist.gmm_arith_mean_np(dist._np_log_weights(a), b, c)[0] for a, b, c in mem]
        out["simple_epistemic_var"] = float(np.var(means))
        d = decompose(mem)
        out["uncertainty"] = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in d.items()}
    return out


def decide(extra: Mapping, p0: float, p1: float, *, cost: float, p0_short: float | None = None,
           p1_short: float | None = None, **kw) -> dict:
    """``p0`` / ``p1``: Venn-Abers bounds of the long cost event; ``p0_short`` / ``p1_short`` those of the short one
    (without them the short side trades only at cost 0, see ``decision_sizing.size``)."""
    if not 0. <= cost < 1. or (p0_short is None) != (p1_short is None):
        raise ValueError("invalid cost or incomplete short bounds")
    if not {"simple_var", "location_excess_simple", "es_lo_simple", "es_hi_simple"} <= extra.keys():
        raise ValueError("recompute enrichment from the issued mixture for arithmetic risk units")
    ep = extra.get("simple_epistemic_var", 0.)
    var_ale = max(extra["simple_var"] - ep, 0.)
    es_long = max(-float(extra["es_lo_simple"]), 0.)
    es_short = max(float(extra["es_hi_simple"]), 0.)
    sh = {} if p0_short is None else {"p0_short": np.array([p0_short]), "p1_short": np.array([p1_short])}
    r = size(np.array([extra["location_excess_simple"]]), np.array([var_ale]), cost, np.array([p0]), np.array([p1]),
             es=np.array([es_long]), es_hi=np.array([es_short]), epistemic_var=np.array([ep]), **sh, **kw)
    return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in r.items()}


def mixture_pit(weights, loc, scale, y: float) -> float:
    w, m, s = _mix(weights, loc, scale)
    from scipy.special import ndtr
    if not math.isfinite(y):
        raise ValueError("non-finite observation")
    return float(np.clip((w * ndtr((y - m) / s)).sum(), 0., 1.))


def _issued_pit(fc, y):
    from .fast_crps import sqf_cdf
    from scipy.special import ndtr
    if not math.isfinite(y):
        raise ValueError("non-finite observation")
    if {"weights", "loc", "scale"} <= fc.keys():
        return mixture_pit(fc["weights"], fc["loc"], fc["scale"], y)
    sq = fc.get("sqf_quantiles")
    if isinstance(sq, Mapping) and {"tau", "log_return"} <= sq.keys():
        return float(sqf_cdf(sq["tau"], sq["log_return"], y, xi_lo=sq.get("xi_lower", 0.),
                             xi_hi=sq.get("xi_upper", 0.)))
    if {"sqf_quantiles", "sqf_levels"} <= fc.keys() and not isinstance(sq, Mapping):
        return float(sqf_cdf(fc["sqf_levels"], sq, y, xi_lo=fc.get("xi_lower", 0.),
                             xi_hi=fc.get("xi_upper", 0.)))
    if {"quantiles", "quantile_levels"} <= fc.keys():
        q, t = (np.asarray(fc[k], float) for k in ("quantiles", "quantile_levels"))
        if (q.ndim == 1 and q.shape == t.shape and len(t) >= 2 and np.isfinite(q).all()
                and (np.diff(q) >= 0.).all() and (np.diff(t) > 0.).all() and 0. <= t[0] < t[-1] <= 1.):
            return float(np.interp(y, q, t))
    elif {"mean", "std"} <= fc.keys():
        m, s = (np.asarray(fc[k], dtype=float).reshape(-1) for k in ("mean", "std"))
        if m.size == s.size == 1 and np.isfinite(m[0]) and np.isfinite(s[0]) and s[0] > 0:
            return float(ndtr((y - m[0]) / s[0]))
    raise ValueError("cannot infer PIT from the issued forecast")


class LiveServing:
    def __init__(self, ladder: Sequence[tuple[str, Callable[[], Mapping]]], *, bar_seconds: float,
                 sidecar: OnlineCalibrationSidecar | None = None, cost: float = 0.0,
                 max_staleness_s: float | None = None):
        self.ladder = list(ladder)
        self.bar_seconds = float(bar_seconds)
        self.sidecar = sidecar or OnlineCalibrationSidecar()
        self.cost = float(cost)
        self.max_staleness_s = max_staleness_s
        self.tracker = LatencyTracker()

    def predict(self, d: int, h: int) -> dict:
        res = serve(self.ladder, bar_seconds=self.bar_seconds, max_staleness_s=self.max_staleness_s,
                    tracker=self.tracker)
        if res["status"] != "OK":
            return res
        fc = dict(res["forecast"])
        k = self.sidecar.key(d, h)
        unavailable = self.sidecar.unavailable_at(d, h, fc["asof"]) if "asof" in fc else None
        if unavailable:
            fc["online_unavailable"] = unavailable
        else:
            fc["online_level"] = self.sidecar.level(d, h)
            fc["drift_status"] = self.sidecar.status.get(k, "none")
        if {"weights", "loc", "scale"} <= set(fc):
            fc["extra"] = enrich(fc["weights"], fc["loc"], fc["scale"], cost=self.cost)
        res["forecast"] = fc
        return res

    def observe(self, d: int, h: int, fc: Mapping, y: float, label_available: int) -> None:
        from numbers import Integral
        if isinstance(label_available, bool) or not isinstance(label_available, Integral):
            raise ValueError("label_available must be an integer timestamp")
        for key in ("asof", "issued_at"):
            if fc.get(key) is None:
                continue
            if isinstance(fc[key], bool) or not isinstance(fc[key], Integral):
                raise ValueError(f"{key} must be an integer timestamp")
            if label_available < fc[key] or (key == "asof" and label_available == fc[key]):
                raise ValueError("label_available must be after asof and cannot precede issued_at")
        self.sidecar.record(d, h, _issued_pit(fc, y), label_available)

    def advance(self, now: int) -> dict:
        return self.sidecar.advance(now)


HEALTH_CHECKS = ("finite", "quantiles_monotone", "positive_scale", "staleness", "latency_budget")


def apply_serving(preds, *, sidecar: OnlineCalibrationSidecar | None = None, bar_seconds: float | None = None,
                  latency_ms: float | None = None, cost: float = 0.0, enrich_risk: bool = True,
                  max_staleness_s: float | None = None, apply_online: bool = False,
                  levels: Sequence[float] = (0.1, 0.5, 0.9), members: Sequence | None = None,
                  daily_width: Mapping | None = None) -> None:
    """Opt-in post-processing of ``api.predict`` output (``predict(..., serving={...})``) for every OK prediction --
    mixture forecasts AND conformal PIT-pool forecasts (``f.pit_pool``): ``numbers["serving"]`` gets

    - the five pre-emit health checks (``HEALTH_CHECKS``: finite numbers, monotone quantiles, positive scale / std,
      input staleness ``(asof - last_target_event_time)`` against ``max_staleness_s`` (default: 2 bars), latency
      against the bar's p99 SLA; ``latency_ms`` defaults to the measured predict time) and ``healthy`` / ``failed``;
    - with ``sidecar``: its online level and drift status for (d, h); with ``apply_online``: ``online_quantiles`` --
      the issued law's quantiles at the raw levels the sidecar's PIT transport maps to ``levels``;
    - with ``members`` (one list of per-member ``(weights, loc, scale)`` per prediction; ``api.predict`` passes them
      for a seed ensemble): log-return variance and CRPS disagreement of the issued laws.
      Calibrated pools use their own member maps and weights. An unresolved numerical
      integral gives ``uncertainty_unavailable`` without replacing the issued law;
    - for a mixture: the risk enrichment (VaR / ES, touch probabilities, drawdown, cost-adjusted probabilities).
    - with ``daily_width`` (``{"d,h": {"outcome", "lower80", "upper80", "issue_ns", "label_available_ns"}}``: the matured
      ledger rows of the same model per cell): the validated daily width policy (``rmf.daily_width``, d = 1, h in
      {5, 21}) as ``daily_width = {"scale", "support_days", "lower_bps", "upper_bps"}`` -- the 80 % interval of ``scale * X``.
    The canonical forecast and every other number are unchanged."""
    from .health import check_forecast, sla_for
    p99 = sla_for(bar_seconds)[1] if bar_seconds is not None else None
    for n, p in enumerate(preds):
        f = p.forecast
        if p.numbers is None or (f.weights is None and getattr(f, "pit_pool", None) is None):
            continue
        nb = p.numbers
        iv = nb.get("interval") or {}
        q_bps = [iv.get("lower_bps"), nb.get("median_return_bps"), iv.get("upper_bps")]
        fc = {"quantiles": np.asarray([np.nan if v is None else v for v in q_bps], dtype=np.float64)}
        if nb.get("return_std_bps") is not None:
            fc["std"] = float(nb["return_std_bps"])
        if f.weights is not None:
            fc.update(weights=np.asarray(f.weights, dtype=np.float64), loc=np.asarray(f.loc, dtype=np.float64),
                      scale=np.asarray(f.scale, dtype=np.float64))
        stale_s = max(0.0, (int(f.asof) - int(f.last_target_event_time)) / 1e9)
        fc["staleness_s"] = stale_s
        max_st = max_staleness_s if max_staleness_s is not None else (
            2.0 * float(bar_seconds) if bar_seconds is not None else None)
        bad = check_forecast(fc, latency_ms=latency_ms, max_latency_ms=p99, max_staleness_s=max_st)
        if "weights" in fc and (np.any(fc["weights"] < 0) or not np.isclose(fc["weights"].sum(), 1.0, atol=1e-6)):
            bad.append("weights_not_simplex")
        out = {"healthy": not bad, "failed": bad, "checks": list(HEALTH_CHECKS), "latency_ms": latency_ms,
               "latency_p99_ms": p99, "staleness_s": stale_s, "max_staleness_s": max_st}
        if sidecar is not None and (reason := sidecar.unavailable_at(f.d, f.h, f.asof)):
            out["online_unavailable"] = reason
        elif sidecar is not None:
            out["online_level"] = sidecar.level(f.d, f.h)
            out["drift_status"] = sidecar.status.get(sidecar.key(f.d, f.h), "none")
            if apply_online:
                raw_lv = np.asarray(sidecar.quantile_levels(f.d, f.h, np.asarray(levels, dtype=np.float64)))
                out["online_quantiles"] = {"levels": [float(x) for x in levels],
                                           "raw_levels": raw_lv.tolist(),
                                           "log_return": _law_quantiles(f, raw_lv).tolist()}
                if nb.get("sqf_quantiles") is not None:          # the network's own spline quantile layer
                    out["online_quantiles"]["sqf_log_return"] = sqf_quantiles(nb["sqf_quantiles"], raw_lv).tolist()
        if members is not None and members[n]:
            if getattr(f, "pit_pool", None) is not None:
                stats = members[n] if isinstance(members[n], PITDiagnostics) else calibrated_rows(f.pit_pool)[0]
                if stats.values is not None:
                    out["uncertainty"] = stats.values
                else:
                    out["uncertainty_unavailable"] = "numerical_precision"
            else:
                d = decompose([tuple(np.asarray(x, dtype=np.float64).reshape(1, -1) for x in m) for m in members[n]])
                out["uncertainty"] = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in d.items()}
        if enrich_risk and not bad and f.weights is not None:
            out["risk"] = enrich(fc["weights"], fc["loc"], fc["scale"], cost=cost)
        if daily_width and not bad and (hist := daily_width.get(f"{int(f.d)},{int(f.h)}")) is not None:
            dw = _daily_width_numbers(p, hist)
            if dw is not None:
                out["daily_width"] = dw
        nb["serving"] = out



def _daily_width_numbers(p, hist: Mapping) -> dict | None:
    """The validated daily width of one prediction from its cell's matured ledger rows (``apply_serving``)."""
    from .daily_width import daily_width_for, interval_ratios
    f, iv = p.forecast, (p.numbers or {}).get("interval") or {}
    try:                                         # the target stream id carries the bar size: "<instrument>@<seconds>"
        bar = float(str(f.target_stream).rsplit("@", 1)[1])
    except (AttributeError, IndexError, ValueError):
        bar = None
    # the policy was validated on DAILY bars and the 80 % interval only (rmf.daily_width)
    if (int(f.d) != 1 or bar is None or abs(bar - 86400.0) > 1e-6 or iv.get("lower_bps") is None
            or iv.get("upper_bps") is None or abs(float(iv.get("confidence", 0.8)) - 0.8) > 1e-9):
        return None
    known = np.asarray(hist["label_available_ns"], dtype=np.int64)
    if hist.get("recorded_ns") is not None:     # a row is known once its label is available AND recorded (no late leak)
        known = np.maximum(known, np.asarray(hist["recorded_ns"], dtype=np.int64))
    w = daily_width_for(int(f.h), int(f.asof), np.asarray(hist["issue_ns"], dtype=np.int64), known,
                        interval_ratios(hist["outcome"], hist["lower80"], hist["upper80"]))

    def scaled(bps):
        return float(np.expm1(w.scale * np.log1p(float(bps) / 1e4)) * 1e4)
    return {"scale": float(w.scale), "support_days": int(w.support_days), "lower_bps": scaled(iv["lower_bps"]), "upper_bps": scaled(iv["upper_bps"])}

def sqf_quantiles(sq, levels) -> np.ndarray:
    """Quantiles of a ``numbers["sqf_quantiles"]`` law at ``levels``: linear between the knots, GPD tails beyond
    (scale = tail mass / boundary body density, the same tails ``fast_crps.sqf_gpd_crps`` scores)."""
    t, q = np.asarray(sq["tau"], dtype=np.float64), np.asarray(sq["log_return"], dtype=np.float64)
    lv = np.asarray(levels, dtype=np.float64)
    if not ((lv > 0.) & (lv < 1.)).all():
        raise ValueError("quantile levels must lie strictly in (0,1)")
    out = np.asarray(np.interp(lv, t, q))
    lo_s = t[0] * (q[1] - q[0]) / (t[1] - t[0])
    hi_s = (1 - t[-1]) * (q[-1] - q[-2]) / (t[-1] - t[-2])

    def gpd(p, s, xi):
        return s * (-np.log(p)) if abs(xi) < 1e-9 else s / xi * np.expm1(-xi * np.log(p))
    lo, hi = lv < t[0], lv > t[-1]
    out[lo] = q[0] - gpd(lv[lo] / t[0], lo_s, float(sq["xi_lower"]))
    out[hi] = q[-1] + gpd((1 - lv[hi]) / (1 - t[-1]), hi_s, float(sq["xi_upper"]))
    return out


def _law_quantiles(f, levels) -> np.ndarray:
    """Quantiles (log return) of an issued forecast at ``levels``: the PIT pool's own, else the mixture's."""
    from .forecast_distribution import pool_for_forecast
    lv = np.asarray(levels, dtype=np.float64).reshape(1, -1)
    return pool_for_forecast(f).quantiles_rows(lv).reshape(-1)
