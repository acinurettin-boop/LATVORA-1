"""Closed-form location read-out (``train.loc_readout = "ridge"``): the signed signal weights fitted on TRAIN outcomes.

The explicit location paths -- :class:`rmf.models.loc_signals.LocSignals` (L22, the target's return RELATIVE to its
same-market peers over 1 / 5 / 21 / 63 bars) and :class:`~rmf.models.loc_signals.OwnSignals` (L25, the target's own
returns over the same windows) -- are linear in their weights:

    loc[b, q] = sum_{w, m} weight[w, m] * signal[b, w] * psi[b, q, m]          (psi = the query basis of (d, h))

They start at zero and learn through the distribution score at the location learning rate. A cross-sectional reversal
of a few percent rank correlation is a weak per-row gradient next to the scale and shape terms, so the trained weights
stay a small fraction of what the TRAIN data support (4h crypto REL, three seeds: ``|beta_w(h)| <= 0.004`` while the
TRAIN rank correlation of the 1- and 3-bar relative returns with the next 12 hours is about -0.06).

After the best epoch is restored this stage refits those weights by ridge regression, holding the rest of the network
fixed:

* rows: TRAIN anchors (labels mature before the selection interval), every training query ``(d, h)``;
* target: the standardised outcome minus the network's own mixture mean, ``z - mean`` in the network's z-space (the
  volatility normalisation of the location), clipped to ``+-CLIP``;
* relative paths (L22, relational mode): the target and the features are demeaned within each cohort of rows that share
  the as-of, query and peer group (asset class and, for calendar-aware paths, calendar). This gives the market-relative
  ("beta-neutral") target, so the common market move, which these
  signals cannot predict, does not enter the fit as noise;
* own paths (L25, a SELF network): the same market-relative target when the first fit prefix holds at least two targets per
  decision time on average (pooled training), else the plain time-series target. On the 4h crypto TRAIN rows the plain
  target has no out-of-time value at any ridge strength, while the market-relative part of the reversal has;
* the ridge strength is chosen by up to three expanding-window checks on TRAIN (fit only on previously matured rows) from
  ``LAMBDAS`` (relative to the row count, on standardised features) and "no change"; a fitted change is kept only if its
  out-of-fold squared error beats no change significantly (z of the per-row error reduction >= ``Z_CRIT``). Day
  clusters and a Bartlett estimate over the longest scored label span account for dependence. The larger variance
  is used. An admitted coefficient is then estimated on every eligible training row;
* the new weights replace the trained ones only if the selection score (the trainer's validation sCRPS) is not worse;
  otherwise the trained weights are restored. Either way the report records the fit.

Nothing else changes: the calibration that follows is fitted on the network with the admitted weights.
"""
from __future__ import annotations

import numpy as np
import torch

from .models.fourier import query_basis
from ._timestamps import elapsed_ns
from .models.loc_signals import CALENDAR_COL, CLASS_COL, LocSignals, OwnSignals, own_signals, relative_signals

LOC_READOUT_MODES = ("off", "ridge", "recursive")
RLS_FORGET = 0.9995          # "recursive": per-row forgetting factor of the RLS refit (effective memory ~2000 rows)
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CLIP = 4.0
FOLDS = 3
MAX_ANCHORS = 24_000
Z_CRIT = 1.96
DAY_NS = 86_400_000_000_000


def _psi(module, batch, q_psi):
    """The query basis the path multiplies (the same construction as ``LocSignals.psi``)."""
    if q_psi is None:
        q_psi = query_basis(batch["queries"], module.query_basis, *module.basis)
    return torch.cat([q_psi, torch.ones_like(q_psi[..., :1])], dim=-1) if module.add_const else q_psi


def readout_targets(net, *, include_own: bool = False,
                    bounded: bool = False) -> list[tuple[str, torch.nn.Module, str, bool]]:
    """``(name, module, parameter name, relative)`` of the location paths the stage refits: the relative path (L22) when
    the network has one, else the unbounded own path (L25, a SELF network). With peers the relative path carries the
    cross-section and the own path keeps its trained weights.

    ``include_own`` (``train.loc_readout_include_own``): with a relative path, the own path (no missing-window weight) is
    refitted too -- JOINTLY with it on the cohort-demeaned design (:func:`fit`), so the two increments never double-count
    one residual. ``bounded`` (``train.loc_readout_bounded``): paths with ``loc_bound > 0`` qualify; the fit is then the
    linearisation of ``b tanh(lin / b)`` at the trained weights (exact to first order while ``|lin| << b``) and the
    selection gate decides as before."""
    def _ok(module):
        return module.loc_bound == 0.0 or bounded
    out = []
    ls = getattr(net, "loc_signals", None)
    lo = getattr(net, "loc_own", None)
    own_ok = (isinstance(lo, OwnSignals) and lo.miss_weight is None and _ok(lo) and lo.own_weight.requires_grad)
    if isinstance(ls, LocSignals) and _ok(ls):
        if not ls.weight.requires_grad:
            return []
        out.append(("loc_signals", ls, "weight", True))
        if include_own and own_ok:
            out.append(("loc_own", lo, "own_weight", True))
        return out
    if isinstance(ls, LocSignals):
        return []
    if own_ok:
        return [("loc_own", lo, "own_weight", False)]
    return []


class _Capture:
    """Forward hooks that record each linear path's design tensor ``signal x psi`` of the current batch."""

    def __init__(self, targets):
        self.targets, self.handles, self.store = targets, [], {}
        for name, module, _, _ in targets:
            self.handles.append(module.register_forward_hook(self._hook(name), with_kwargs=True))

    def _hook(self, name):
        def fn(module, args, kwargs, output):
            batch = args[0]
            if isinstance(module, LocSignals):
                valid = args[1]
                sig = relative_signals(batch, valid, by_calendar=module.by_calendar, beta_neutral=module.beta_neutral)[0]
            else:
                sig = own_signals(batch)[0]
            psi = _psi(module, batch, kwargs.get("q_psi"))
            self.store[name] = (sig.to(psi.dtype).unsqueeze(1).unsqueeze(-1) * psi.unsqueeze(2)).detach()   # [B,Q,W,M]
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


def collect(net, batches, *, prepared=None, queries=None, **opts) -> dict:
    """Run ``net`` (eval) over ``batches`` = iterable of ``(batch numpy, torch batch, model scale)`` and return the fit
    rows: ``X[name] [N, W*M]``, ``r [N]`` (z - mean, unclipped), ``asof [N]``, ``q [N]`` (query index)."""
    from .models.net import effective_scale
    targets = readout_targets(net, **opts)
    cap = _Capture(targets)
    X = {t[0]: [] for t in targets}
    rs, asofs, qs, availability, cohorts = [], [], [], [], []
    unknown_sids = {}
    path = targets[0][1] if targets else None
    by_calendar = not isinstance(path, LocSignals) or path.by_calendar or path.beta_neutral
    columns = [CLASS_COL, CALENDAR_COL] if by_calendar else [CLASS_COL]
    training_modes = [(module, module.training) for module in net.modules()]
    net.eval()
    try:
        with torch.no_grad():
            for batch, tb, sc_model in batches:
                cap.store.clear()
                # A forecast-only reserve must not change the ridge target y / scale.
                isolate = getattr(getattr(net, "cfg", None), "long_scale_recovery", False)
                out = net(dict(tb, _fit_location=True) if isolate else tb)
                # Distribution statistics are consumed by NumPy. DirectML does not implement float64.
                logits = out["logits"].cpu().double()
                w = torch.softmax(logits, dim=-1)
                mu = torch.where(logits != -torch.inf, out["mu"].cpu().double(), 0.)
                mean = (w * mu).sum(-1).numpy()
                eff = effective_scale({"scale": sc_model}, out)
                y = batch["y"].astype(np.float64)
                valid = batch["y_valid"]
                if np.any(valid & (~np.isfinite(eff) | (eff <= 0) | (sc_model <= 0))):
                    raise LocationReadoutError("LATVORA_READOUT_SCALE_INVALID",
                                               "invalid effective scale on a mature location label")
                z = np.where(valid, y / np.where(valid, eff, 1.0), 0.0)
                bi, qi = np.nonzero(valid)
                if not len(bi):
                    continue
                rs.append((z - mean)[bi, qi])
                asofs.append(np.asarray(batch["asof"])[bi])
                qs.append(qi)
                # Demean against the same peer population that supplies the signal.
                # Unknown metadata cannot establish that two streams share a market.
                tags = batch["tgt_cat"][:, columns]
                fallback = np.zeros(len(tags), dtype=np.int64)
                for i in np.flatnonzero((tags == 0).any(axis=1)):
                    sid = batch["target_sid"][i]
                    fallback[i] = unknown_sids.setdefault(sid, len(unknown_sids) + 1)
                cohorts.append(np.column_stack((tags, fallback))[bi])
                if prepared is not None:
                    from .calibration import stack_label_available
                    d, h = queries
                    availability.append(stack_label_available(prepared, np.asarray(batch["target_sid"])[bi],
                                                               asofs[-1], d[qi], h[qi]))
                for name in X:
                    f = cap.store[name].cpu().double().numpy()                                  # [B,Q,W,M]
                    X[name].append(f[bi, qi].reshape(len(bi), -1))
    finally:
        cap.close()
        for module, training in training_modes:
            module.training = training
    return {"X": {k: np.concatenate(v) if v else np.zeros((0, 0)) for k, v in X.items()},
            "r": np.concatenate(rs) if rs else np.zeros(0), "asof": np.concatenate(asofs) if asofs else np.zeros(0, np.int64),
            "q": np.concatenate(qs) if qs else np.zeros(0, np.int64), "targets": targets,
            "cohort": np.concatenate(cohorts) if cohorts else np.empty((0, len(columns) + 1), np.int64),
            **({"label_avail": np.concatenate(availability) if availability else np.empty(0, np.int64)}
               if prepared is not None else {})}


def _demean(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if a.ndim == 1:
        return a - np.bincount(inv, weights=a)[inv] / cnt[inv]
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        out[:, j] = a[:, j] - np.bincount(inv, weights=a[:, j])[inv] / cnt[inv]
    return out


def _overlap_energy(centered, start, end):
    """Variance proxy using the overlap of actual observation intervals.

    The Gram matrix of unit-energy boxes gives overlap / sqrt(length_i * length_j).
    Integrate the squared sum by sweeping endpoints, without a pair matrix or
    rounding sub-day labels to UTC dates. For equal lengths this is Bartlett.
    """
    keep = end > start
    if not keep.any():
        return 0.
    start, end = start[keep], end[keep]
    mass = centered[keep] / np.sqrt(elapsed_ns(end, start).astype(np.float64))
    edges, inv = np.unique(np.r_[start, end], return_inverse=True)
    delta = np.bincount(inv, weights=np.r_[mass, -mass])
    sums = np.cumsum(delta)[:-1]
    lengths = elapsed_ns(edges[1:], edges[:-1]).astype(np.float64)
    return float(lengths @ (sums * sums))


def _cluster_z(d: np.ndarray, days: np.ndarray, span_days: int = 1, *, intervals=None) -> float:
    """Day-clustered gain, allowing dependent daily sums through the label span."""
    days, inv = np.unique(days, return_inverse=True)
    groups = np.unique((days - days[0]) // span_days).size
    if groups < 2:
        return 0.0
    c = np.bincount(inv, weights=d - d.mean())
    energy = float(c @ c)
    if span_days > 1:
        # Integrate squared rolling sums over every block origin. This is the
        # Bartlett covariance estimate with weights (1 - lag/span_days).
        # Sweep occupied dates only, including for assets with long gaps.
        edges, index = np.unique(np.r_[days, days + span_days], return_inverse=True)
        changes = np.bincount(index, weights=np.r_[c, -c])
        rolling = np.cumsum(changes)[:-1]
        hac = float(np.diff(edges) @ (rolling * rolling)) / span_days
        energy = max(energy, hac)
    if intervals is not None:
        energy = max(energy, _overlap_energy(d - d.mean(), *intervals))
    var = (groups / (groups - 1)) * energy / d.size ** 2
    return float(d.mean() / np.sqrt(var)) if var > 0 else 0.0


def _ridge_candidates(X, r, lambdas):
    # Scale and select columns on the fit rows only. Reuse the normal equations
    # for each lambda, then return coefficients in the original feature units.
    sd = X.std(axis=0)
    live = sd > 1e-12
    scaled = X[:, live] / sd[live]
    gram, rhs = scaled.T @ scaled, scaled.T @ r
    penalty = len(r) * np.eye(gram.shape[0])
    for lam in lambdas:
        beta = np.zeros(X.shape[1])
        if live.any():
            try:
                beta[live] = np.linalg.solve(gram + lam * penalty, rhs) / sd[live]
            except np.linalg.LinAlgError as exc:
                raise LocationReadoutError("LATVORA_READOUT_SINGULAR", "singular ridge system") from exc
            if not np.isfinite(beta).all():
                raise LocationReadoutError("LATVORA_READOUT_NONFINITE", "non-finite ridge coefficient")
        yield lam, beta


def _forward_folds(asof, available):
    times = np.unique(asof)
    for block in np.array_split(times, FOLDS + 1)[1:]:
        if block.size:
            train = (asof < block[0]) & (available < block[0])
            if train.any():
                yield train, (asof >= block[0]) & (asof <= block[-1])


def _cohort_design(X, r, groups, relative):
    if relative:
        return _demean(X, groups), _demean(r, groups)
    return X, r


class LocationReadoutError(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def _clock(values, n):
    try:
        t = np.asarray(values)
    except (ValueError, TypeError, OverflowError) as exc:
        raise LocationReadoutError("LATVORA_READOUT_CLOCK_INVALID", "malformed readout clock") from exc
    bounds = np.iinfo(np.int64)
    if t.shape != (n,) or t.dtype.kind not in "iu" or np.any(t > bounds.max) or np.any(t == bounds.min):
        raise LocationReadoutError("LATVORA_READOUT_CLOCK_INVALID", "expected aligned UTC nanoseconds")
    return t.astype(np.int64, copy=False)


def _recursive_candidates(X, r, asof, lambdas):
    """Weighted least squares equivalent of forgetting-factor ridge on the fit prefix.

    Each issue time receives the sum of its geometric row weights, split evenly
    over simultaneous rows. The initial ridge precision n*lambda decays n times.
    Compress the data by block QR and solve every penalty with one small SVD.
    Inverting a recursively updated covariance loses weak or repeated columns.
    """
    sd = X.std(axis=0, dtype=np.float64)
    live = sd > 1e-12
    p, n = int(live.sum()), len(r)
    if not p:
        for lam in lambdas:
            yield lam, np.zeros(X.shape[1])
        return
    log_f = np.log(RLS_FORGET)
    _, group, count = np.unique(asof, return_inverse=True, return_counts=True)
    log_mass = (n - count.cumsum()) * log_f
    if log_f != 0.:
        log_mass += np.log(np.expm1(count * log_f) / (count * np.expm1(log_f)))
    # A long trailing run of zero design rows decays all useful information
    # and the prior equally. Remove that common factor before exponentiating.
    active = np.zeros(n, dtype=bool)
    for start in range(0, n, 4096):
        active[start:start+4096] = X[start:start+4096, live].any(axis=1)
    shift = log_mass[group[active]].max()
    prior = n * np.exp(n * log_f - shift)
    root_weights = np.exp(.5 * (log_mass[group[active]] - shift))
    indices = np.flatnonzero(active)
    R = np.empty((0, p+1))
    try:
        for start in range(0, len(indices), 4096):
            rows = indices[start:start+4096]
            block = np.column_stack((X[rows][:, live] / sd[live], r[rows]))
            block *= root_weights[start:start+len(rows), None]
            R = np.linalg.qr(np.vstack((R, block)), mode="r")
        u, s, vt = np.linalg.svd(R[:, :-1], full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise LocationReadoutError("LATVORA_READOUT_SINGULAR", "recursive decomposition failed") from exc
    resolved = s > np.finfo(float).eps * max(128, p) * s[0]
    # Null directions have minimum-norm coefficient zero, including when the
    # discounted prior is below machine precision.
    s, vt = s[resolved], vt[resolved]
    rhs = u[:, resolved].T @ R[:, -1]
    for lam in lambdas:
        beta = np.zeros(X.shape[1])
        beta[live] = (vt.T @ (rhs * s / (s*s + lam * prior))) / sd[live]
        if not np.isfinite(beta).all():
            raise LocationReadoutError("LATVORA_READOUT_NONFINITE", "non-finite recursive ridge coefficient")
        yield lam, beta


def _recursive_fit(X, r, asof, lam):
    return next(_recursive_candidates(X, r, asof, (lam,)))[1]


def fit(rows: dict, mode: str = "ridge") -> dict:
    """Fit and validate a location increment using whole issue times and mature training outcomes. ``mode="recursive"``:
    evaluate the same discounted estimator in each forward fold and the final fit."""
    if not np.isfinite(rows["r"]).all():
        raise LocationReadoutError("LATVORA_READOUT_NONFINITE", "non-finite training residual")
    r = np.clip(rows["r"], -CLIP, CLIP)
    asof = _clock(rows["asof"], len(r))
    available = _clock(rows["label_avail"], len(r)) if "label_avail" in rows else asof
    # stack_label_available uses INT64_MAX for an exit bar absent from the store.
    if np.any(available < asof) or np.any(available == np.iinfo(np.int64).max):
        raise LocationReadoutError("LATVORA_READOUT_CLOCK_INVALID", "missing or premature label availability")
    # Index the pair itself: packing a nanosecond timestamp and query into
    # one int64 aliases cohorts at large dates or with more than 64 queries.
    keys = [asof, rows["q"]]
    if "cohort" in rows:
        keys.append(rows["cohort"])
    _, groups = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    folds = list(_forward_folds(asof, available))
    result = {}
    targets = rows["targets"]
    if len(targets) > 1:
        # several paths (train.loc_readout_include_own): ONE joint ridge on the stacked design; the increment is split
        # back per path below
        names = [t[0] for t in targets]
        widths = [rows["X"][n].shape[1] for n in names]
        units = [("+".join(names), None, None, any(t[3] for t in targets),
                  np.concatenate([rows["X"][n] for n in names], axis=1), names, widths)]
    else:
        units = [(n, m, pn, fr, rows["X"][n], [n], [rows["X"][n].shape[1]]) for n, m, pn, fr in targets]
    for name, module, pname, forced_relative, X, parts, widths in units:
        if not np.isfinite(X).all():
            raise LocationReadoutError("LATVORA_READOUT_NONFINITE", f"non-finite features for {name}")
        scored = np.zeros(len(r), dtype=bool)
        truth = np.zeros(len(r))
        oof = {lam: np.zeros(len(r)) for lam in LAMBDAS}
        # Freeze the target on the earliest mature prefix. A late singleton
        # cannot switch the final fit from relative to absolute or vice versa.
        prefix = groups[folds[0][0]] if folds else groups
        relative = forced_relative or (len(prefix) > 0 and 2 * len(np.unique(prefix)) <= len(prefix))
        for train, check in folds:
            Xt, rt = _cohort_design(X[train], r[train], groups[train], relative)
            Xv, residual = _cohort_design(X[check], r[check], groups[check], relative)
            truth[check] = residual
            candidates = (_recursive_candidates(Xt, rt, asof[train], LAMBDAS) if mode == "recursive"
                          else _ridge_candidates(Xt, rt, LAMBDAS))
            for lam, beta in candidates:
                oof[lam][check] = Xv @ beta
            scored |= check
        cv, base, best, z = {}, None, None, 0.
        delta = np.zeros(X.shape[1])
        if scored.any():
            y = truth[scored]
            base = float(np.mean(y ** 2))
            cv = {lam: float(np.mean((y - pred[scored]) ** 2)) for lam, pred in oof.items()}
            lam = min(cv, key=cv.get)
            span = int(elapsed_ns(available[scored], asof[scored]).max())
            span_days = max(1, (span + DAY_NS - 1) // DAY_NS)
            z = _cluster_z(y ** 2 - (y - oof[lam][scored]) ** 2, asof[scored] // DAY_NS, span_days,
                           intervals=(asof[scored], available[scored]))
            if cv[lam] < base and z >= Z_CRIT:
                Xall, rall = _cohort_design(X, r, groups, relative)
                if mode == "recursive":
                    best, delta = lam, _recursive_fit(Xall, rall, asof, lam)
                else:
                    best, delta = next(_ridge_candidates(Xall, rall, (lam,)))
        doc = {"lambda": best, "cv_mse": {str(k): v for k, v in cv.items()},
               "base_mse": base, "cv_z": z, "cv_gain": best is not None, "rows": len(r),
               "forward_rows": int(scored.sum()), "cv_block_days": span_days if scored.any() else None,
               "relative": bool(relative)}
        cuts = np.cumsum([0] + widths)
        for i, part in enumerate(parts):
            pn = pname if pname is not None else next(t[2] for t in targets if t[0] == part)
            result[part] = {"delta": delta[cuts[i]:cuts[i + 1]], **doc, "param": pn,
                            **({"joint": name} if len(parts) > 1 else {})}
    return result


def apply(net, fitted: dict, **opts) -> dict:
    """Add each path's ``delta`` to its weights; returns the previous weights (for a restore)."""
    old = {}
    for name, module, pname, _ in readout_targets(net, **opts):
        if name not in fitted:
            continue
        p = getattr(module, pname)
        old[name] = p.detach().clone()
        with torch.no_grad():
            p.add_(torch.as_tensor(fitted[name]["delta"], dtype=p.dtype, device=p.device).reshape(p.shape))
    return old


def restore(net, old: dict, **opts) -> None:
    for name, module, pname, _ in readout_targets(net, **opts):
        if name in old:
            with torch.no_grad():
                getattr(module, pname).copy_(old[name])


def beta_table(net, queries, **opts) -> dict:
    """``beta_w(d, h)`` of every path at the given ``(d, h)`` queries (report)."""
    out = {}
    for name, module, pname, _ in readout_targets(net, **opts):
        weight = getattr(module, pname).detach()
        q = weight.new_tensor(queries).reshape(1, -1, 2)
        psi = _psi(module, {"queries": q}, None)
        b = (psi @ weight.t())[0].cpu().tolist()
        out[name] = {f"{int(d)},{int(h)}": b[i] for i, (d, h) in enumerate(queries)}
    return out
