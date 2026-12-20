"""Family A: ridge reference (branch A; K = 1 Gaussian in z-space).  numpy only, no torch.

``a_features(batch) -> [B, D_A]``  (fixed-size set summary; nothing is per-symbol).  Field order is fixed and returned
by ``a_feature_names``; all feature values are float64 and finite.  With ``self_only=True`` only the target block
(``T`` columns) is produced (variant A-self); the full vector is A-ctx.

Column layout (``l`` runs over ``lead_lags``, anchors are oldest -> newest, anchor lag ``l`` = ``pair_z[..., Lp - l]``,
so ``l = 1`` is the most recent anchor)::

  T  t_f0 .. t_f8                 features of the last valid target bar (0 if none)
     t_has_bar                    1 if the target has a valid bar
     t_ret_lag0 .. t_ret_lag{a_lags-1}      f0 (standardised return) of the i-th last valid bar (0 if absent)
     t_ret_lag0_obs .. _obs       observation flags of the above
  C  for each l:  c_mean_l{l}, c_median_l{l}, c_std_l{l}, c_count_l{l}, c_has_l{l}
                  (masked over valid contexts observed at anchor lag l; empty -> 0 and c_has = 0; std is the
                  population std, 0 for a single observation)
     for each l:  t_minus_mean_l{l}, t_minus_mean_l{l}_obs     (target pair_z at the same anchor - context mean)
     c_top_rho_ret, c_top_rho_ret_obs   sum_j rho0_j z_j[last anchor] / sum_j |rho0_j| over the ``a_top_pairs``
                                        valid contexts with the largest |rho0| (z observed at the last anchor)
     c_leadlag_signal, c_leadlag_signal_obs   sum_{j,l} rho_lead_l,j z_{j,l} / sum |rho_lead_l,j|  over valid,
                                        observed (j, l)

Valid contexts = ``ctx_valid & ~econ_excl & ctx_mask.any(-1)`` (same set as ``Net``).  rho0 / rho_lead are the shrunk
pairwise correlations of branch C (``pair_features_np`` mirrors ``context_attention.pair_features``).

``RidgeA``: ridge for the mean of z and ridge for log(|z| + eps) (scale), penalty selected by grouped (blocked) CV;
``predict(X) -> (mu, sigma)`` is a K = 1 Gaussian in z-space (``as_gmm`` gives the ``rmf.dist`` triple).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

CORR_EPS = 1e-8
EULER_GAMMA = 0.5772156649015329
LOG_ABS_NORMAL_MEAN = -0.5 * (EULER_GAMMA + np.log(2.0))   # E[log|u|], u ~ N(0,1) = -0.6351814...


@dataclass(frozen=True)
class ACfg:
    a_lags: int = 5
    lead_lags: tuple = (1, 2, 3)
    a_top_pairs: int = 10
    pair_shrinkage: float = 10.0

    @classmethod
    def from_net(cls, cfg: Any) -> "ACfg":
        return cls(int(cfg.a_lags), tuple(int(x) for x in cfg.lead_lags), int(cfg.a_top_pairs), float(cfg.pair_shrinkage))


def _acfg(cfg: Any) -> ACfg:
    if cfg is None:
        return ACfg()
    return cfg if isinstance(cfg, ACfg) else ACfg.from_net(cfg)


# ----------------------------------------------------------------------------------------------------------------------
# pair statistics (numpy float64 twin of models.context_attention.pair_features)
# ----------------------------------------------------------------------------------------------------------------------
def _shrunk_corr_np(a, b, w, shrinkage):
    n = w.sum(-1)
    nz = np.maximum(n, 1.0)[..., None]
    ma = (a * w).sum(-1, keepdims=True) / nz
    mb = (b * w).sum(-1, keepdims=True) / nz
    da, db = (a - ma) * w, (b - mb) * w
    cov = (da * db).sum(-1)
    den = np.maximum(np.sqrt((da * da).sum(-1) * (db * db).sum(-1)), CORR_EPS)
    rho = np.clip(cov / den, -1.0, 1.0)
    return rho * n / np.maximum(n + float(shrinkage), 1e-12)


def pair_features_np(pair_z, pair_obs, tgt_pair_z, tgt_pair_obs, ctx_dt, ctx_bar, lead_lags, pair_shrinkage):
    """numpy float64 twin of ``pair_features`` -> [B, Nc, len(lead_lags) + 5]."""
    pz = np.asarray(pair_z, np.float64)
    po = np.asarray(pair_obs, bool)
    tz = np.asarray(tgt_pair_z, np.float64)
    to = np.asarray(tgt_pair_obs, bool)
    b, nc, lp = pz.shape
    lags = [int(l) for l in lead_lags]
    if any(l < 1 or l >= lp for l in lags):
        raise ValueError(f"lead_lags {lags} must satisfy 1 <= l < Lp={lp}")
    zj = np.where(po, pz, 0.0)
    zt = np.where(to, tz, 0.0)[:, None, :]
    oj = po.astype(np.float64)
    ot = to.astype(np.float64)[:, None, :]
    feats = [_shrunk_corr_np(zj, np.broadcast_to(zt, zj.shape), oj * ot, pair_shrinkage)]
    for l in lags:
        feats.append(_shrunk_corr_np(zj[..., :lp - l], np.broadcast_to(zt[..., l:], (b, nc, lp - l)),
                                     oj[..., :lp - l] * ot[..., l:], pair_shrinkage))
    feats.append(_shrunk_corr_np(zj[..., 1:], np.broadcast_to(zt[..., :lp - 1], (b, nc, lp - 1)),
                                 oj[..., 1:] * ot[..., :lp - 1], pair_shrinkage))
    feats.append((oj * ot).sum(-1) / float(lp))
    feats.append(np.asarray(ctx_dt, np.float64))
    feats.append(np.asarray(ctx_bar, np.float64))
    return np.stack(feats, axis=-1)


# ----------------------------------------------------------------------------------------------------------------------
# feature construction
# ----------------------------------------------------------------------------------------------------------------------
def a_feature_names(cfg: Any = None, *, self_only: bool = False) -> list[str]:
    c = _acfg(cfg)
    names = [f"t_f{i}" for i in range(9)] + ["t_has_bar"]
    names += [f"t_ret_lag{i}" for i in range(c.a_lags)] + [f"t_ret_lag{i}_obs" for i in range(c.a_lags)]
    if self_only:
        return names
    for l in c.lead_lags:
        names += [f"c_mean_l{l}", f"c_median_l{l}", f"c_std_l{l}", f"c_count_l{l}", f"c_has_l{l}"]
    for l in c.lead_lags:
        names += [f"t_minus_mean_l{l}", f"t_minus_mean_l{l}_obs"]
    names += ["c_top_rho_ret", "c_top_rho_ret_obs", "c_leadlag_signal", "c_leadlag_signal_obs"]
    return names


def _masked_median(vals: np.ndarray, obs: np.ndarray) -> np.ndarray:
    if vals.shape[1] == 0:
        return np.zeros(vals.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(np.where(obs, vals, np.nan), axis=1)
    return np.where(obs.any(1), med, 0.0)


def a_features(batch: Mapping[str, Any], cfg: Any = None, *, self_only: bool = False) -> np.ndarray:
    """Per-sample feature matrix [B, D_A] (see module docstring for the fixed field order)."""
    c = _acfg(cfg)
    tx = np.asarray(batch["tgt_x"], np.float64)
    tm = np.asarray(batch["tgt_mask"], bool)
    b = tx.shape[0]
    cs = tm.cumsum(1)
    rank = cs[:, -1:] - cs + 1                                     # 1 = last valid position, 2 = the one before ...
    cols: list[np.ndarray] = []
    last = tm & (rank == 1)
    xl = np.where(last[..., None], tx, 0.0).sum(1)                 # [B, F]
    for i in range(9):
        cols.append(xl[:, i])
    cols.append(last.any(1).astype(np.float64))
    lag_vals, lag_obs = [], []
    for i in range(c.a_lags):
        sel = tm & (rank == i + 1)
        lag_vals.append(np.where(sel, tx[..., 0], 0.0).sum(1))
        lag_obs.append(sel.any(1).astype(np.float64))
    cols += lag_vals + lag_obs
    if not self_only:
        cols += _context_columns(batch, c, b)
    out = np.stack(cols, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("a_features produced non-finite values (check batch inputs)")
    return out


def _context_columns(batch: Mapping[str, Any], c: ACfg, b: int) -> list[np.ndarray]:
    ctx_valid = np.asarray(batch["ctx_valid"], bool)
    nc = ctx_valid.shape[1]
    valid = ctx_valid & ~np.asarray(batch["econ_excl"], bool) & np.asarray(batch["ctx_mask"], bool).any(-1)
    pz = np.asarray(batch["pair_z"], np.float64)
    po = np.asarray(batch["pair_obs"], bool) & valid[..., None]
    tz = np.asarray(batch["tgt_pair_z"], np.float64)
    to = np.asarray(batch["tgt_pair_obs"], bool)
    lp = pz.shape[-1]
    lags = list(c.lead_lags)
    e = pair_features_np(pz, po, tz, to, np.zeros((b, nc)), np.zeros((b, nc)), lags, c.pair_shrinkage)
    rho0 = np.where(valid, e[..., 0], 0.0)
    rho_lead = np.where(valid[..., None], e[..., 1:1 + len(lags)], 0.0)
    cols_stats, cols_tm = [], []
    for l in lags:
        ob = po[..., lp - l]
        v = np.where(ob, pz[..., lp - l], 0.0)
        cnt = ob.sum(1).astype(np.float64)
        mean = v.sum(1) / np.maximum(cnt, 1.0)
        var = (np.where(ob, v - mean[:, None], 0.0) ** 2).sum(1) / np.maximum(cnt, 1.0)
        cols_stats += [mean, _masked_median(v, ob), np.sqrt(var), cnt, (cnt > 0).astype(np.float64)]
        tobs = to[:, lp - l] & (cnt > 0)
        cols_tm += [np.where(tobs, np.where(to[:, lp - l], tz[:, lp - l], 0.0) - mean, 0.0), tobs.astype(np.float64)]
    cols = cols_stats + cols_tm
    # top-|rho0| peers' rho-weighted last return
    k = min(c.a_top_pairs, nc)
    if k > 0:
        score = np.where(valid, np.abs(rho0), -1.0)
        order = np.argsort(-score, axis=1, kind="stable")[:, :k]
        r_k = np.take_along_axis(rho0, order, 1)
        ok = np.take_along_axis(po[..., lp - 1] & valid, order, 1)
        z_k = np.take_along_axis(np.where(po[..., lp - 1], pz[..., lp - 1], 0.0), order, 1)
        den = (np.abs(r_k) * ok).sum(1)
        top = np.where(den > 0, (r_k * z_k * ok).sum(1) / np.maximum(den, 1e-300), 0.0)
        top_obs = (den > 0).astype(np.float64)
    else:
        top, top_obs = np.zeros(b), np.zeros(b)
    cols += [top, top_obs]
    # lead-lag weighted signal
    num = np.zeros(b)
    den = np.zeros(b)
    for li, l in enumerate(lags):
        ob = po[..., lp - l]
        zl = np.where(ob, pz[..., lp - l], 0.0)
        num += (rho_lead[..., li] * zl * ob).sum(1)
        den += (np.abs(rho_lead[..., li]) * ob).sum(1)
    cols += [np.where(den > 0, num / np.maximum(den, 1e-300), 0.0), (den > 0).astype(np.float64)]
    return cols


# ----------------------------------------------------------------------------------------------------------------------
# rows (sample x query) and cells
# ----------------------------------------------------------------------------------------------------------------------
def expand_queries(X: np.ndarray, batch: Mapping[str, Any], *, add_query_cols: bool = True) -> dict[str, np.ndarray]:
    """Expand sample features ``X [B, D]`` to one row per (sample, query).

    Returns ``X`` [B*Q, D (+2: log1p(d), log(h))], ``queries`` [B*Q, 2], ``z`` (= y / scale, NaN where invalid),
    ``valid`` (y_valid & finite z), ``sample_index``, ``query_index``.
    """
    q = np.asarray(batch["queries"], np.float64)
    bsz, nq = q.shape[:2]
    rows = np.repeat(X, nq, axis=0)
    qr = q.reshape(bsz * nq, 2)
    if add_query_cols:
        rows = np.concatenate([rows, np.log1p(np.maximum(qr[:, :1], 0.0)), np.log(np.maximum(qr[:, 1:], 1e-3))], axis=1)
    out: dict[str, np.ndarray] = {"X": rows, "queries": qr,
                                  "sample_index": np.repeat(np.arange(bsz), nq), "query_index": np.tile(np.arange(nq), bsz)}
    if "y" in batch and "scale" in batch:
        y = np.asarray(batch["y"], np.float64).reshape(-1)
        sc = np.asarray(batch["scale"], np.float64).reshape(-1)
        yv = np.asarray(batch["y_valid"], bool).reshape(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = y / sc
        out["z"] = np.where(yv & np.isfinite(z) & (sc > 0), z, np.nan)
        out["valid"] = np.isfinite(out["z"])
    return out


def dh_cell_ids(queries: np.ndarray, dh_grid: Sequence[Sequence[int]]) -> np.ndarray:
    """Index of each (d, h) row in ``dh_grid`` (exact match after rounding), -1 if off-grid."""
    qr = np.rint(np.asarray(queries, np.float64)).astype(np.int64)
    out = np.full(qr.shape[0], -1, dtype=np.int64)
    for i, (d, h) in enumerate(dh_grid):
        out[(qr[:, 0] == int(d)) & (qr[:, 1] == int(h))] = i
    return out


def as_gmm(mu: np.ndarray, sigma: np.ndarray):
    """K = 1 mixture triple ``(logits, mu, sigma)`` of shape [..., 1] for ``rmf.dist``."""
    mu = np.asarray(mu, np.float64)[..., None]
    return np.zeros_like(mu), mu, np.asarray(sigma, np.float64)[..., None]


# ----------------------------------------------------------------------------------------------------------------------
# ridge
# ----------------------------------------------------------------------------------------------------------------------
def _fold_ids(n: int, groups: np.ndarray | None, k: int) -> np.ndarray:
    if groups is None:
        return (np.arange(n) * k) // max(n, 1)
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    return (((np.arange(len(ug)) * k) // len(ug))[inv]).astype(np.int64)


def _solve(gram: np.ndarray, xty: np.ndarray, lam: float) -> np.ndarray:
    return np.linalg.solve(gram + lam * np.eye(gram.shape[0]), xty)


def _ridge_cv(Xs: np.ndarray, y: np.ndarray, lambdas: Sequence[float], folds: np.ndarray, n_folds: int):
    """Penalised least squares (1/n)||y - b - X beta||^2 + lam ||beta||^2 on standardised X; lam chosen by blocked CV."""
    n, dim = Xs.shape
    lams = [float(x) for x in lambdas]
    use_cv = n_folds >= 2 and len(np.unique(folds)) >= 2
    if use_cv:
        errs = np.zeros(len(lams))
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            if not tr.any() or not va.any():
                continue
            xm, ym = Xs[tr].mean(0), y[tr].mean()
            xc, yc = Xs[tr] - xm, y[tr] - ym
            gram, xty = xc.T @ xc / tr.sum(), xc.T @ yc / tr.sum()
            for li, lam in enumerate(lams):
                beta = _solve(gram, xty, lam)
                errs[li] += float(((y[va] - ym - (Xs[va] - xm) @ beta) ** 2).sum())
        lam = lams[int(np.argmin(errs))]
    else:
        lam = lams[len(lams) // 2]
    xm, ym = Xs.mean(0), y.mean()
    xc = Xs - xm
    beta = _solve(xc.T @ xc / n, xc.T @ (y - ym) / n, lam)
    return {"beta": beta, "b0": float(ym - xm @ beta), "lam": float(lam)}


class RidgeA:
    """Ridge mean + ridge log-scale, K = 1 Gaussian in z-space; optional per-cell (e.g. per (d,h)) models + pooled fallback."""

    def __init__(self, lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0), cv_folds: int = 5, eps: float = 1e-3,
                 sigma_floor: float = 0.05, sigma_cap: float = 50.0, z_clip: float | None = None):
        self.lambdas = tuple(float(x) for x in lambdas)
        self.cv_folds, self.eps = int(cv_folds), float(eps)
        self.sigma_floor, self.sigma_cap, self.z_clip = float(sigma_floor), float(sigma_cap), z_clip
        self.models_: dict[int, dict[str, dict]] = {}
        self.x_mean_ = self.x_std_ = None

    # -- fit ---------------------------------------------------------------------------------------------------------
    def fit(self, X: np.ndarray, z: np.ndarray, groups: np.ndarray | None = None, cells: np.ndarray | None = None) -> "RidgeA":
        """X [n, D]; z [n] (standardised targets); groups [n] (CV blocks, e.g. time-block ids); cells [n] (ints >= 0)."""
        X = np.asarray(X, np.float64)
        z = np.asarray(z, np.float64)
        if X.ndim != 2 or z.shape != (X.shape[0],):
            raise ValueError("X must be [n, D] and z [n]")
        if not (np.isfinite(X).all() and np.isfinite(z).all()):
            raise ValueError("RidgeA.fit: non-finite values (filter invalid rows first)")
        self.x_mean_ = X.mean(0)
        sd = X.std(0)
        self.x_std_ = np.where(sd > 1e-12, sd, 1.0)
        Xs = (X - self.x_mean_) / self.x_std_
        grp = None if groups is None else np.asarray(groups)
        zt = z if self.z_clip is None else np.clip(z, -self.z_clip, self.z_clip)
        logabs = np.log(np.abs(z) + self.eps)
        self.models_ = {}
        cell_list = [-1] + ([] if cells is None else sorted(int(c) for c in np.unique(cells)))
        for cell in cell_list:
            sel = np.ones(len(z), bool) if cell == -1 else (np.asarray(cells) == cell)
            if sel.sum() < 2:
                continue
            folds = _fold_ids(int(sel.sum()), None if grp is None else grp[sel], self.cv_folds)
            self.models_[cell] = {
                "mean": _ridge_cv(Xs[sel], zt[sel], self.lambdas, folds, self.cv_folds),
                "scale": _ridge_cv(Xs[sel], logabs[sel], self.lambdas, folds, self.cv_folds),
            }
        return self

    # -- predict -----------------------------------------------------------------------------------------------------
    def predict(self, X: np.ndarray, cells: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """-> (mu, sigma), each [n]; a K = 1 Gaussian in z-space.  Unknown/None cells use the pooled model."""
        if self.x_mean_ is None:
            raise RuntimeError("RidgeA is not fitted")
        X = np.asarray(X, np.float64)
        if not np.isfinite(X).all():
            raise ValueError("RidgeA.predict: non-finite features")
        Xs = (X - self.x_mean_) / self.x_std_
        pooled = self.models_[-1]
        mu = Xs @ pooled["mean"]["beta"] + pooled["mean"]["b0"]
        ls = Xs @ pooled["scale"]["beta"] + pooled["scale"]["b0"]
        if cells is not None:
            cells = np.asarray(cells)
            for cell, m in self.models_.items():
                if cell == -1:
                    continue
                sel = cells == cell
                if sel.any():
                    mu[sel] = Xs[sel] @ m["mean"]["beta"] + m["mean"]["b0"]
                    ls[sel] = Xs[sel] @ m["scale"]["beta"] + m["scale"]["b0"]
        sigma = np.clip(np.exp(ls - LOG_ABS_NORMAL_MEAN), self.sigma_floor, self.sigma_cap)
        return mu, sigma

    # -- (de)serialisation ---------------------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        return {"lambdas": list(self.lambdas), "cv_folds": self.cv_folds, "eps": self.eps, "sigma_floor": self.sigma_floor,
                "sigma_cap": self.sigma_cap, "z_clip": self.z_clip, "x_mean": self.x_mean_, "x_std": self.x_std_,
                "models": {int(k): {t: {"beta": v["beta"], "b0": v["b0"], "lam": v["lam"]} for t, v in m.items()}
                           for k, m in self.models_.items()}}

    @classmethod
    def from_state(cls, st: Mapping[str, Any]) -> "RidgeA":
        r = cls(st["lambdas"], st["cv_folds"], st["eps"], st["sigma_floor"], st["sigma_cap"], st["z_clip"])
        r.x_mean_, r.x_std_ = np.asarray(st["x_mean"], np.float64), np.asarray(st["x_std"], np.float64)
        r.models_ = {int(k): {t: {"beta": np.asarray(v["beta"], np.float64), "b0": float(v["b0"]), "lam": float(v["lam"])}
                              for t, v in m.items()} for k, m in st["models"].items()}
        return r
