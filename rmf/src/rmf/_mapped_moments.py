"""Checked Gaussian moments for piecewise-linear PIT recalibration.

PIT cuts are solved in coordinates relative to a local origin. This preserves
variation smaller than an ULP of the physical return. No moment uses the CRPS grid.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
import sys

import numpy as np
from scipy import special
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from . import _quantile_batch as quantile


LOG_TWO = math.log(2.)
SQRT2 = math.sqrt(2.)
LOG_NORM = .5 * math.log(2. * math.pi)
MAX_PIECES = 8192
MAX_QUAD_EVALS = 500_000
MAX_KNOT_WORK = 4_000_000
PACKET_ROWS = 128
PLAIN_MEAN_SCREEN_ROWS = 4096
MASS_TOL = 5e-9
MAX_CANCEL_CONDITION = 5e-8
LOG_MEAN_KNOT_RELATIVE_BUDGET = 1e-8
# Decision reads (``absolute_mean``): a first moment near zero needs absolute, not relative, accuracy.  The floor is
# this fraction of the law's pooled component scale sum_k w_k sigma_k (unit-free: it moves with a rescaled law).
MEAN_ABSOLUTE_SCALE_BUDGET = 1e-8
LOG_SUM_ROUNDING = math.log(64. * np.finfo(float).eps)
LOCAL_RESIDUE_RELATIVE_MAX = 1e-8
MIN_NORMAL = np.finfo(float).tiny
LOG_VARIANCE_FIELDS = frozenset({"log_variance", "log_log_variance"})
ARITHMETIC_VARIANCE_FIELDS = frozenset({"arithmetic_variance", "log_arithmetic_variance", "arithmetic_std"})
MOMENT_FIELDS = LOG_VARIANCE_FIELDS | ARITHMETIC_VARIANCE_FIELDS | {"log_mean", "arithmetic_mean"}


class UnresolvedMoment(ValueError):
    def __init__(self, reason, *, row=None):
        super().__init__(reason)
        self.reason, self.row = reason, row


@dataclass(frozen=True)
class Moments:
    log_mean: float | None
    log_variance: float | None
    log_log_variance: float | None
    arithmetic_mean: float | None
    arithmetic_variance: float | None
    log_arithmetic_variance: float | None
    arithmetic_std: float | None
    pieces: int
    knot_roots: int
    quadrature_evaluations: int


@dataclass(frozen=True)
class _Piece:
    log_weight: float
    mu: float
    centered_mu: float
    scale: float
    lo: float
    hi: float
    log_mass: float


@dataclass(frozen=True)
class _PieceSet:
    log_weight: np.ndarray
    mu: np.ndarray
    centered_mu: np.ndarray
    scale: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    log_mass: np.ndarray

    def __len__(self) -> int:
        return int(self.log_weight.size)

    def piece(self, index: int) -> _Piece:
        return _Piece(
            float(self.log_weight[index]), float(self.mu[index]), float(self.centered_mu[index]),
            float(self.scale[index]), float(self.lo[index]), float(self.hi[index]), float(self.log_mass[index]),
        )


def _as_piece_set(pieces) -> _PieceSet:
    if isinstance(pieces, _PieceSet):
        return pieces
    if not pieces:
        empty = np.empty(0, dtype=np.float64)
        return _PieceSet(empty, empty, empty, empty, empty, empty, empty)
    return _PieceSet(
        np.fromiter((p.log_weight for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.mu for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.centered_mu for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.scale for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.lo for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.hi for p in pieces), dtype=np.float64, count=len(pieces)),
        np.fromiter((p.log_mass for p in pieces), dtype=np.float64, count=len(pieces)),
    )


def _concat_pieces(groups) -> _PieceSet:
    sets = [_as_piece_set(g) for g in groups]
    if len(sets) == 1:
        return sets[0]
    return _PieceSet(
        np.concatenate([g.log_weight for g in sets]),
        np.concatenate([g.mu for g in sets]),
        np.concatenate([g.centered_mu for g in sets]),
        np.concatenate([g.scale for g in sets]),
        np.concatenate([g.lo for g in sets]),
        np.concatenate([g.hi for g in sets]),
        np.concatenate([g.log_mass for g in sets]),
    )


def _lse1d(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return -math.inf
    a_max = float(arr.max())
    if not math.isfinite(a_max):
        return float(logsumexp(arr))
    if n == 1:
        return a_max
    is_max = arr == a_max
    m_cnt = float(is_max.sum())
    s = float(np.where(is_max, 0., np.exp(arr - a_max)).sum())
    if s != 0.:
        s /= m_cnt
    return (math.log1p(s) + math.log(m_cnt)) + a_max


def _sum_signed_arrays(signs: np.ndarray, logs: np.ndarray):
    mask = (signs != 0) & (logs != -np.inf)
    if not mask.any():
        return 0, -math.inf, 1.
    s = signs[mask]
    v = logs[mask]
    ell = float(v.max())
    scaled = s * np.exp(v - ell)
    signed = math.fsum(scaled.tolist())
    total_abs = math.fsum(np.abs(scaled).tolist())
    condition = abs(signed) / total_abs
    if signed == 0:
        return 0, -math.inf, condition
    return (1 if signed > 0 else -1), ell + math.log(abs(signed)), condition


def _diff_log_vec(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """log(exp(hi) - exp(lo)) for hi >= lo, returning -inf when hi == lo or hi == -inf."""
    out = np.full(hi.shape, -np.inf, dtype=np.float64)
    gt = hi > lo
    if gt.any():
        h_g = hi[gt]
        out[gt] = h_g + np.log(-np.expm1(lo[gt] - h_g))
    return out


def _log_p_array(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized exact twin of _log_p(a, b) for arbitrary float64 arrays."""
    out = np.full(a.shape, -np.inf, dtype=np.float64)
    valid = a < b
    if not valid.any():
        return out
    pos = valid & (a >= 0.)
    if pos.any():
        out[pos] = _diff_log_vec(log_ndtr(-a[pos]), log_ndtr(-b[pos]))
    neg = valid & (b <= 0.)
    if neg.any():
        out[neg] = _diff_log_vec(log_ndtr(b[neg]), log_ndtr(a[neg]))
    cross = valid & (a < 0.) & (b > 0.)
    if cross.any():
        small = cross & (np.maximum(-a, b) < 1.)
        if small.any():
            for idx in np.argwhere(small):
                t = tuple(idx)
                val = .5 * (math.erf(-float(a[t]) / SQRT2) + math.erf(float(b[t]) / SQRT2))
                out[t] = math.log(val) if val else -math.inf
        wide = cross & ~small
        if wide.any():
            lost = np.logaddexp(log_ndtr(a[wide]), log_ndtr(-b[wide]))
            res = np.full(lost.shape, -np.inf, dtype=np.float64)
            ok = lost < 0.
            if ok.any():
                res[ok] = np.log(-np.expm1(lost[ok]))
            out[wide] = res
    return out


@dataclass(frozen=True)
class _Mean:
    value: float | None
    sign: int
    log_abs: float
    residue: float = 0.

    @classmethod
    def from_value(cls, value, residue=0.):
        return cls(value, *_signed_number(value), residue)

    @classmethod
    def from_signed(cls, sign, log_abs):
        value = _projection(log_abs)
        return cls(None if value is None else sign * value, sign, log_abs)


def _difference(a, b):
    if a == b:
        return 0, -math.inf
    if a < b:
        sign, a, b = -1, b, a
    else:
        sign = 1
    return sign, a + math.log(-math.expm1(b - a))


def _sum_signed(terms):
    finite = [(s, ell) for s, ell in terms if s and ell != -math.inf]
    if not finite:
        return 0, -math.inf, 1.
    ell = max(v for _, v in finite)
    scaled = [s * math.exp(v - ell) for s, v in finite]
    signed = math.fsum(scaled)
    condition = abs(signed) / math.fsum(map(abs, scaled))
    if signed == 0:
        return 0, -math.inf, condition
    return (1 if signed > 0 else -1), ell + math.log(abs(signed)), condition


def _signed_number(value):
    if not value:
        return 0, -math.inf
    return (1 if value > 0 else -1), math.log(abs(value))


def _projection(log_value):
    try:
        value = math.exp(log_value)
    except OverflowError:
        return None
    return value if value or log_value == -math.inf else None


def _finite_value(sign, log_value, label):
    value = _projection(log_value)
    if value is None:
        raise UnresolvedMoment(label)
    return sign * value


def _log_p(a, b):
    if not a < b:
        return -math.inf
    if a < 0 < b:
        if max(-a, b) < 1.:
            value = .5 * (math.erf(-a / math.sqrt(2.)) + math.erf(b / math.sqrt(2.)))
            return math.log(value) if value else -math.inf
        lost = float(np.logaddexp(log_ndtr(a), log_ndtr(-b)))
        if lost < 0:
            return math.log(-math.expm1(lost))
        return -math.inf
    if a >= 0:
        return _difference(float(log_ndtr(-a)), float(log_ndtr(-b)))[1]
    return _difference(float(log_ndtr(b)), float(log_ndtr(a)))[1]


def _can_use_native_log_ndtr() -> bool:
    """True when log_ndtr is SciPy's native ufunc under the default warning state."""
    native = sys.modules.get("scipy.special._ufuncs")
    config = sys.modules.get("numpy._core._ufunc_config")
    if (native is None or config is None or type(log_ndtr) is not np.ufunc or log_ndtr.__name__ != "log_ndtr"
            or log_ndtr is not vars(special).get("log_ndtr") or log_ndtr is not vars(native).get("log_ndtr")
            or "d->d" not in log_ndtr.types):
        return False
    np_geterr, special_geterr = vars(np).get("geterr"), vars(special).get("geterr")
    if (np_geterr is None or np_geterr is not vars(config).get("geterr")
            or special_geterr is None or special_geterr is not vars(native).get("geterr")):
        return False
    if np_geterr() != {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}:
        return False
    return not any(mode != ("raise" if kind == "memory" else "ignore") for kind, mode in special_geterr().items())


def _component_endpoint_cache(size):
    return [(None, 0.)] * size if _can_use_native_log_ndtr() else None


def _component_log_p(a, b, endpoints, index):
    previous, tail = endpoints[index]
    if -32. <= a < b <= -2.**-20:
        right_tail = float(log_ndtr(b))
        left_tail = tail if a == previous else float(log_ndtr(a))
        lp = _difference(right_tail, left_tail)[1]
    elif 2.**-20 <= a < b <= 32.:
        a, b = -a, -b
        left_tail = tail if a == previous else float(log_ndtr(a))
        right_tail = float(log_ndtr(b))
        lp = _difference(left_tail, right_tail)[1]
    else:
        # All other intervals use the original warning and exception sites.
        endpoints[index] = (None, 0.)
        return _log_p(a, b)
    endpoints[index] = (b, right_tail)
    return lp


_DEFAULT_LOG_P = _log_p
_DEFAULT_COMPONENT_LOG_P = _component_log_p
_DEFAULT_ENDPOINT_CACHE = _component_endpoint_cache

# Standard QUADPACK 21-point Gauss-Kronrod nodes & weights (dqk21.f) mapped from [-1, 1] to [0, 1].
_XGK_HALF = np.array([
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.148874338981631210884826001129720,
    0.0,
], dtype=np.float64)
_WGK_HALF = np.array([
    0.011694638867371874278064396062192,
    0.032558162307964727478818972459390,
    0.054755896574351996031381300244580,
    0.075039674810919952767043140916190,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077958109831074,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
], dtype=np.float64)
_WG_HALF = np.array([
    0.066671344308688137593568809893332,
    0.149451349150580593145776339657697,
    0.219086362515982043995534934228163,
    0.269266719309996355091226921569469,
    0.295524224714752870173892994651338,
], dtype=np.float64)
_GK21_U = np.concatenate([0.5 * (1.0 - _XGK_HALF[:-1]), [0.5], 0.5 * (1.0 + _XGK_HALF[:-1][::-1])])
_GK21_W = 0.5 * np.concatenate([_WGK_HALF[:-1], [_WGK_HALF[-1]], _WGK_HALF[:-1][::-1]])
_GK10_IDX = np.array([1, 3, 5, 7, 9, 11, 13, 15, 17, 19], dtype=np.intp)
_GK10_W = 0.5 * np.concatenate([_WG_HALF, _WG_HALF[::-1]])
_GK21_LOG_U = np.log(_GK21_U)
_GK21_LOG_1MU = np.log1p(-_GK21_U)
_GK21_U_L = 0.5 * _GK21_U
_GK21_U_R = 0.5 + 0.5 * _GK21_U
_GK21_LOG_U_L = np.log(_GK21_U_L)
_GK21_LOG_1MU_L = np.log1p(-_GK21_U_L)
_GK21_LOG_U_R = np.log(_GK21_U_R)
_GK21_LOG_1MU_R = np.log1p(-_GK21_U_R)


def _gk21_panel_exp_var(lo, hi, lp, lfa, lsfb, cmu, sc, l1, log_u, log_1mu, panel_scale):
    """Evaluate one vectorized 21-point Gauss-Kronrod panel for log(exp(x) - exp(l1))^2 on the normal chart."""
    lower = np.logaddexp(lfa, log_u[None, :] + lp)
    upper = np.logaddexp(lsfb, log_1mu[None, :] + lp)
    use_lo = lower <= upper
    # One inverse per node: the same elementwise values as evaluating both sides and selecting.
    z = ndtri_exp(np.where(use_lo, lower, upper))
    np.negative(z, out=z, where=~use_lo)
    x = cmu + sc * z
    hi_x = np.maximum(x, l1)
    lo_x = np.minimum(x, l1)
    log_f = 2. * _diff_log_vec(hi_x, lo_x)
    peak = log_f.max(axis=1, keepdims=True)
    ok_nodes = (np.isfinite(z).all(axis=1) & (z > lo).all(axis=1) & (z < hi).all(axis=1)
                & np.isfinite(peak[:, 0]))
    safe_peak = np.where(ok_nodes[:, None], peak, 0.)
    # peak = max(log_f) on accepted rows, so delta <= 0 there; no separate exponent screen is needed.
    delta = log_f - safe_peak
    f_scaled = np.where(ok_nodes[:, None], np.exp(np.where(ok_nodes[:, None], delta, -np.inf)), 0.)
    i21 = (f_scaled @ _GK21_W) * panel_scale
    i10 = (f_scaled[:, _GK10_IDX] @ _GK10_W) * panel_scale
    diff = np.abs(i21 - i10)
    resasc = (np.abs(f_scaled - (i21 / panel_scale)[:, None]) @ _GK21_W) * panel_scale
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(resasc > 0., 200. * diff / np.where(resasc > 0., resasc, 1.), 0.)
        err_qk = np.where((resasc > 0.) & (diff > 0.), resasc * np.minimum(1., ratio * np.sqrt(ratio)), diff)
    # QUADPACK dqk21 also floors its estimate by 50*eps*resabs. Here the
    # scaled integrand is nonnegative, so resabs == i21. Agreement between
    # the two rules cannot certify zero floating-point integration error.
    eps50 = 50. * np.finfo(np.float64).eps
    roundoff = np.where(i21 > np.finfo(np.float64).tiny / eps50, eps50 * i21, 0.)
    err_est = np.maximum(np.maximum(diff, err_qk), roundoff)
    return ok_nodes, peak[:, 0], i21, err_est


def _gk21_exp_variance_pieces(ps: _PieceSet, l1: float, counters):
    """Vectorized error-estimated Gauss-Kronrod integration of (exp(x) - exp(l1))^2.

    Uses a QUADPACK dqk21-style error estimate (2e-10 relative threshold) on
    panel [0, 1] and one binary split [0, 0.5] + [0.5, 1.0]. This estimator is
    not a rigorous interval bound. Pieces that fail its check fall back to
    adaptive scipy.integrate.quad in the caller.
    """
    p_n = len(ps)
    ok = np.zeros(p_n, dtype=bool)
    log_vals = np.full(p_n, -np.inf, dtype=np.float64)
    if p_n == 0:
        return ok, log_vals
    valid_lp = ps.log_mass != -np.inf
    if not valid_lp.any():
        return ok, log_vals
    idx0 = np.flatnonzero(valid_lp)
    counters.integration_call(21 * int(idx0.size))
    lo = ps.lo[idx0, None]
    hi = ps.hi[idx0, None]
    lp = ps.log_mass[idx0, None]
    lfa = log_ndtr(lo)
    lsfb = log_ndtr(-hi)
    cmu = ps.centered_mu[idx0, None]
    sc = ps.scale[idx0, None]
    ok1, peak1, i21_1, err1 = _gk21_panel_exp_var(lo, hi, lp, lfa, lsfb, cmu, sc, l1, _GK21_LOG_U, _GK21_LOG_1MU, 1.0)
    pass1 = ok1 & (i21_1 > 0.) & (err1 <= 2e-10 * i21_1)
    if pass1.any():
        g1 = idx0[pass1]
        ok[g1] = True
        log_vals[g1] = ps.log_mass[g1] + peak1[pass1] + np.log(i21_1[pass1])
    rem = np.flatnonzero(~pass1)
    if rem.size:
        counters.integration_call(42 * int(rem.size))
        lo_r, hi_r, lp_r = lo[rem], hi[rem], lp[rem]
        lfa_r, lsfb_r = lfa[rem], lsfb[rem]
        cmu_r, sc_r = cmu[rem], sc[rem]
        okL, pkL, iL, errL = _gk21_panel_exp_var(lo_r, hi_r, lp_r, lfa_r, lsfb_r, cmu_r, sc_r, l1,
                                                 _GK21_LOG_U_L, _GK21_LOG_1MU_L, 0.5)
        okR, pkR, iR, errR = _gk21_panel_exp_var(lo_r, hi_r, lp_r, lfa_r, lsfb_r, cmu_r, sc_r, l1,
                                                 _GK21_LOG_U_R, _GK21_LOG_1MU_R, 0.5)
        # Rejected halves can carry peak -inf; combining only accepted pairs avoids -inf - -inf.
        both = np.flatnonzero(okL & okR)
        if both.size:
            pkL_b, pkR_b = pkL[both], pkR[both]
            pk = np.maximum(pkL_b, pkR_b)
            sL, sR = np.exp(pkL_b - pk), np.exp(pkR_b - pk)
            val_tot = iL[both] * sL + iR[both] * sR
            err_tot = errL[both] * sL + errR[both] * sR
            pass2 = (val_tot > 0.) & (err_tot <= 2e-10 * val_tot)
            if pass2.any():
                g2 = idx0[rem[both[pass2]]]
                ok[g2] = True
                log_vals[g2] = ps.log_mass[g2] + pk[pass2] + np.log(val_tot[pass2])
    return ok, log_vals


def _standardize(x, loc, scale):
    delta = x - loc
    if math.isfinite(delta) or not math.isfinite(x):
        return delta / scale
    return x / scale - loc / scale


def _logpdf(x):
    return -.5 * x * x - LOG_NORM


def _linear_bound(p, mu):
    log_mag = _signed_number(mu)[1]
    if p.lo < 0 < p.hi:
        z_bound = math.log(2.) - LOG_NORM
    else:
        z_bound = float(np.logaddexp(_logpdf(p.lo), _logpdf(p.hi)))
    return float(np.logaddexp(log_mag + p.log_mass, math.log(p.scale) + z_bound))


def _log_absolute_floor(ps) -> float:
    """log(MEAN_ABSOLUTE_SCALE_BUDGET * sum_k w_k m_k sigma_k) over the pieces of one row."""
    ps = _as_piece_set(ps)
    if not len(ps):
        return -math.inf
    return _lse1d(ps.log_weight + ps.log_mass + np.log(ps.scale)) + math.log(MEAN_ABSOLUTE_SCALE_BUDGET)


def _check_mean_bounds(errors, ell, rounding, condition, absolute_floor, cancel_reason, tail_reason):
    """Relative checks of a signed first moment; with ``absolute_floor`` the error may instead stay below the floor."""
    if absolute_floor is None:
        if condition < MAX_CANCEL_CONDITION:
            raise UnresolvedMoment(cancel_reason)
        _check_unresolved_bound(errors, ell, tail_reason)
        return
    total = float(logsumexp(errors + [rounding])) if errors else rounding
    relative_ok = condition >= MAX_CANCEL_CONDITION and (
        not errors or float(logsumexp(errors)) <= ell + math.log(2e-10))
    # Written as a negated <= so a NaN refuses.
    if not relative_ok and not total <= absolute_floor:
        raise UnresolvedMoment(cancel_reason if condition < MAX_CANCEL_CONDITION else tail_reason)


def _check_unresolved_bound(errors, log_value, reason):
    # Written as a negated <= so a NaN error or value refuses instead of passing.
    if errors and not float(logsumexp(errors)) <= log_value + math.log(2e-10):
        raise UnresolvedMoment(reason)


def _retain_limit(exc):
    if "WORK_LIMIT" in exc.reason:
        raise exc


class _Counters:
    def __init__(self):
        self.pieces = self.knot_roots = self.quad = 0

    def integration_call(self, count=1):
        if self.quad + count > MAX_QUAD_EVALS:
            raise UnresolvedMoment("QUADRATURE_WORK_LIMIT")
        self.quad += count

    def reserve_pieces(self, count):
        if self.pieces + count > MAX_PIECES:
            raise UnresolvedMoment("PIECE_WORK_LIMIT")
        self.pieces += count


def _positive_local(log_integrand, a, b, counters):
    """Integrate the positive functional over a conditional-normal probability chart."""
    lp = _log_p(a, b)
    if lp == -math.inf:
        raise UnresolvedMoment("NONEMPTY_LOCAL_TAIL_NOT_REPRESENTED")
    lfa, lsfb = float(log_ndtr(a)), float(log_ndtr(-b))

    def deviation(u):
        lower = float(np.logaddexp(lfa, math.log(u) + lp))
        upper = float(np.logaddexp(lsfb, math.log1p(-u) + lp))
        z = float(ndtri_exp(lower)) if lower <= upper else -float(ndtri_exp(upper))
        if not math.isfinite(z) or not a < z < b:
            raise UnresolvedMoment("UNRESOLVED_CONDITIONAL_NORMAL_CHART")
        return log_integrand(z)

    counters.integration_call(4)
    peak = max(deviation(.125), deviation(.375), deviation(.625), deviation(.875))
    if not math.isfinite(peak):
        raise UnresolvedMoment("UNRESOLVED_LOCAL_MAGNITUDE")

    def scaled(u):
        counters.integration_call()
        delta = deviation(u) - peak
        if delta > 680:
            raise UnresolvedMoment("UNRESOLVED_LOCAL_TILT")
        return math.exp(delta)

    checked = quad(scaled, 0., 1., epsabs=1e-13, epsrel=2e-10, limit=96, full_output=1)
    value, abs_error = checked[:2]
    if len(checked) != 3 or not math.isfinite(value) or value <= 0 or abs_error > 2e-9 * value:
        raise UnresolvedMoment("LOCAL_QUADRATURE_ERROR")
    return lp + peak + math.log(value)


def _local_signed(piece, mu, magnitude, counters):
    z0 = -mu / piece.scale
    a, b = piece.lo, piece.hi
    result = []
    if a < min(b, z0):
        result.append((-1, _positive_local(magnitude, a, min(b, z0), counters)))
    if max(a, z0) < b:
        result.append((1, _positive_local(magnitude, max(a, z0), b, counters)))
    return _sum_signed(result)


def _near_log_absolute(x):
    if x == 0:
        return -math.inf
    if x > 1.:
        return x + math.log1p(-math.exp(-x))
    return math.log(abs(math.expm1(x)))


def _exact_reflection(members, row, pool_weights, origin=0.):
    """Certify a sufficient set of exact reflection identities about the given point."""
    center = Fraction(origin) if origin else None

    def complement(knots):
        n = len(knots)
        for j in range((n + 1) // 2):
            a, b = float(knots[j]), float(knots[n - 1 - j])
            if abs((a + b) - 1.) > 1e-12 or Fraction(a) + Fraction(b) != 1:
                return False
        return True

    def reflection(weights):
        return all(weight == weights.get((-mu, sig), 0) for (mu, sig), weight in weights.items())

    aggregate = {}
    for outer, member in zip(pool_weights, members, strict=True):
        mapped = _mapped(member, row)
        if mapped and not (complement(member.g[row]) and complement(member.u)):
            return False
        inner = [Fraction(float(w)) for w in member.weights[row]]
        total = sum(inner)
        components = {} if mapped else aggregate
        for w, mu, sig in zip(inner, member.locations[row], member.scales[row], strict=True):
            location = float(mu)
            if center is not None:
                location = Fraction(location) - center
            key = (location, float(sig))
            components[key] = components.get(key, 0) + Fraction(float(outer)) * w / total
        if mapped and not reflection(components):
            return False
    return reflection(aggregate)


def _mapped(member, row):
    return (member.u is not None and (member.active is None or member.active[row])
            and not np.array_equal(member.u, member.g[row]))


def _mapped_mask(member) -> np.ndarray:
    """Vector twin of _mapped over all rows of a checked packet."""
    n = member.weights.shape[0]
    if member.u is None:
        return np.zeros(n, dtype=bool)
    differs = (member.g != member.u[None, :]).any(axis=1)
    return differs if member.active is None else (np.asarray(member.active, dtype=bool) & differs)


def _knot_enclosures(members, origins, row_offset):
    result = []
    for member, origin in zip(members, origins, strict=True):
        rows = np.flatnonzero(_mapped_mask(member)).astype(np.intp)
        if rows.size == 0:
            result.append({})
            continue
        counts = np.count_nonzero(member.weights[rows] > 0., axis=1) * (member.u.size - 1)
        invalid = (counts > MAX_PIECES).nonzero()[0]
        if invalid.size:
            raise UnresolvedMoment("PIECE_WORK_LIMIT", row=row_offset + int(rows[invalid[0]]))
        with np.errstate(over="ignore"):
            shifted = np.where(member.weights[rows] > 0., member.locations[rows] - origin[rows, None], 0.)
        bad = np.flatnonzero(~np.isfinite(shifted).all(axis=1))
        if bad.size:
            raise UnresolvedMoment("LOCAL_COORDINATES_OVERFLOW", row=row_offset + int(rows[bad[0]]))
        levels = np.broadcast_to(member.u[None, 1:-1], (len(rows), member.u.size - 2))
        try:
            traced = quantile.quantile_enclosures((quantile.Member(member.weights[rows], shifted, member.scales[rows]),), levels,
                                                  work_limit=MAX_KNOT_WORK)
        except quantile.UnresolvedQuantile as exc:
            i = None if exc.row is None else row_offset + int(rows[exc.row])
            raise UnresolvedMoment(f"PIT_KNOT_{exc.reason}", row=i) from exc
        result.append({int(row): (traced.value[j], traced.lower[j], traced.upper[j]) for j, row in enumerate(rows)})
    return result


def _lse_axis1(terms) -> np.ndarray:
    arr = np.asarray(terms, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return logsumexp(arr, axis=1)
    a_max = arr.max(axis=1)
    if not np.isfinite(a_max).all():
        return logsumexp(arr, axis=1)
    if arr.shape[1] == 1:
        return a_max
    is_max = arr == a_max[:, None]
    m_cnt = is_max.sum(axis=1, dtype=np.float64)
    s = np.where(is_max, 0., np.exp(arr - a_max[:, None])).sum(axis=1)
    s = np.where(s == 0., s, s / m_cnt)
    return (np.log1p(s) + np.log(m_cnt)) + a_max


def _check_segment_masses(terms, expected_logs):
    """Check all intervals of one row together; the component axis is unchanged.

    At most MAX_PIECES scalar terms are buffered. This avoids a separate SciPy
    dispatch for every PIT interval without approximating any mass check.
    """
    if len(terms):
        known = _lse_axis1(terms)
        if (np.abs(known - expected_logs) > MASS_TOL).any():
            raise UnresolvedMoment("PIT_SEGMENT_MASS_MISMATCH")


def _component_pieces(member, i, origin, outer, counters, traced=None):
    active = member.weights[i] > 0
    w, mu, sig = (np.asarray(a[i, active], dtype=np.float64) for a in (member.weights, member.locations, member.scales))
    log_w = np.log(w)
    log_w -= _lse1d(log_w)
    shifted = mu - origin
    if not np.isfinite(shifted).all():
        raise UnresolvedMoment("LOCAL_COORDINATES_OVERFLOW")
    is_plain = not _mapped(member, i)
    counters.reserve_pieces(len(w) * (1 if is_plain else member.u.size - 1))
    bounds = [-math.inf, math.inf]
    slopes = np.array([0.], dtype=np.float64)
    expected_mass = np.array([1.], dtype=np.float64)
    log_mean_knot_error = -math.inf
    value = None
    if not is_plain:
        value, lower, upper = traced
        counters.knot_roots += value.size
        bounds[1:1] = value.tolist()
        if any(a >= b for a, b in zip(bounds[:-1], bounds[1:], strict=True)):
            raise UnresolvedMoment("PIT_KNOT_INTERVAL_COLLAPSE_LOCAL")
        expected_mass = np.diff(member.g[i])
        slopes = np.full_like(expected_mass, -math.inf)
        np.log(expected_mass, out=slopes, where=expected_mass > 0.)
        slopes -= np.log(np.diff(member.u))
        if len(w) > 1:
            # Moving one cut changes the density multiplier only between the computed and true cut.
            # Bound that strip by its checked bracket, maximum |x|, and the sum of Gaussian peak densities.
            density_upper = _lse1d(log_w - np.log(sig)) - LOG_NORM
            widths = upper - lower
            abs_x_bounds = abs(origin) + np.maximum(np.abs(lower), np.abs(upper))
            left_s = slopes[:-1]
            right_s = slopes[1:]
            valid_k = (widths > 0.) & (abs_x_bounds > 0.) & ~((left_s == -np.inf) & (right_s == -np.inf))
            if valid_k.any():
                ls = left_s[valid_k]
                rs = right_s[valid_k]
                hi_s = np.maximum(ls, rs)
                lo_s = np.minimum(ls, rs)
                jump = _diff_log_vec(hi_s, lo_s)
                jump = np.logaddexp(jump, hi_s + math.log(4 * np.finfo(float).eps))
                prob = np.minimum(0., density_upper + np.log(widths[valid_k]))
                log_mean_knot_error = _lse1d(jump + np.log(abs_x_bounds[valid_k]) + prob + outer)
    use_vector = (_log_p is _DEFAULT_LOG_P and _component_log_p is _DEFAULT_COMPONENT_LOG_P
                  and _component_endpoint_cache is _DEFAULT_ENDPOINT_CACHE
                  and (is_plain or _can_use_native_log_ndtr()))
    if use_vector:
        k_n = len(w)
        if is_plain:
            lp_mat = np.zeros((1, k_n), dtype=np.float64)
            lw_seg = log_w[None, :]
            _check_segment_masses(lw_seg + lp_mat, np.zeros(1, dtype=np.float64))
            piece_set = _PieceSet(
                log_w + outer, mu, shifted, sig,
                np.full(k_n, -np.inf, dtype=np.float64),
                np.full(k_n, np.inf, dtype=np.float64),
                np.zeros(k_n, dtype=np.float64),
            )
            return piece_set, True, log_mean_knot_error
        act_idx = np.flatnonzero(expected_mass > 0.)
        n_act = int(act_idx.size)
        if n_act == 0:
            empty = np.empty(0, dtype=np.float64)
            return _PieceSet(empty, empty, empty, empty, empty, empty, empty), False, log_mean_knot_error
        m_len = value.size + 2
        z_grid = np.empty((m_len, k_n), dtype=np.float64)
        z_grid[0, :] = -np.inf
        z_grid[-1, :] = np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            delta = value[:, None] - shifted[None, :]
            z_int = delta / sig[None, :]
        if not np.isfinite(delta).all():
            for bi, bj in np.argwhere(~np.isfinite(delta)):
                z_int[bi, bj] = _standardize(float(value[bi]), float(shifted[bj]), float(sig[bj]))
        z_grid[1:-1, :] = z_int
        t_grid = log_ndtr(-np.abs(z_grid))
        a_mat = z_grid[act_idx]
        b_mat = z_grid[act_idx + 1]
        ta_mat = t_grid[act_idx]
        tb_mat = t_grid[act_idx + 1]
        lp_mat = np.full((n_act, k_n), -np.inf, dtype=np.float64)
        valid = a_mat < b_mat
        pos = valid & (a_mat >= 0.)
        if pos.any():
            lp_mat[pos] = _diff_log_vec(ta_mat[pos], tb_mat[pos])
        neg = valid & (b_mat <= 0.)
        if neg.any():
            lp_mat[neg] = _diff_log_vec(tb_mat[neg], ta_mat[neg])
        cross = valid & (a_mat < 0.) & (b_mat > 0.)
        if cross.any():
            small = cross & (np.maximum(-a_mat, b_mat) < 1.)
            if small.any():
                for si, ki in np.argwhere(small):
                    val_erf = .5 * (math.erf(-float(a_mat[si, ki]) / SQRT2) + math.erf(float(b_mat[si, ki]) / SQRT2))
                    lp_mat[si, ki] = math.log(val_erf) if val_erf else -math.inf
            wide = cross & ~small
            if wide.any():
                lost = np.logaddexp(ta_mat[wide], tb_mat[wide])
                res = np.full(lost.shape, -np.inf, dtype=np.float64)
                ok = lost < 0.
                if ok.any():
                    res[ok] = np.log(-np.expm1(lost[ok]))
                lp_mat[wide] = res
        act_slopes = slopes[act_idx]
        act_expected = expected_mass[act_idx]
        lw_seg = log_w[None, :] + act_slopes[:, None]
        collapsed = lp_mat == -np.inf
        if collapsed.any():
            first_bad = int(np.flatnonzero(collapsed.any(axis=1))[0])
            if first_bad > 0:
                _check_segment_masses(lw_seg[:first_bad] + lp_mat[:first_bad], np.log(act_expected[:first_bad]))
            raise UnresolvedMoment("TRUNCATED_COMPONENT_INTERVAL_COLLAPSE")
        _check_segment_masses(lw_seg + lp_mat, np.log(act_expected))
        piece_set = _PieceSet(
            (lw_seg + outer).ravel(),
            np.broadcast_to(mu[None, :], (n_act, k_n)).ravel(),
            np.broadcast_to(shifted[None, :], (n_act, k_n)).ravel(),
            np.broadcast_to(sig[None, :], (n_act, k_n)).ravel(),
            a_mat.ravel(),
            b_mat.ravel(),
            lp_mat.ravel(),
        )
        return piece_set, False, log_mean_knot_error

    endpoints = _component_endpoint_cache(len(w)) if len(bounds) > 3 else None
    pieces, mass_terms, expected_logs = [], [], []
    for lo, hi, log_slope, expected in zip(bounds[:-1], bounds[1:], slopes, expected_mass, strict=True):
        if expected == 0.:
            if endpoints is not None:
                endpoints[:] = [(None, 0.)] * len(endpoints)
            continue
        section = []
        for weight, original_mu, m, s in zip(log_w, mu, shifted, sig, strict=True):
            m, s = float(m), float(s)
            a, b = _standardize(lo, m, s), _standardize(hi, m, s)
            lp = _log_p(a, b) if endpoints is None else _component_log_p(a, b, endpoints, len(section))
            if lp == -math.inf:
                # A vanished base interval can matter after tilt; carry an explicit refusal rather than dropping it.
                # Earlier intervals must retain priority over this later failure.
                _check_segment_masses(mass_terms, expected_logs)
                raise UnresolvedMoment("TRUNCATED_COMPONENT_INTERVAL_COLLAPSE")
            section.append((float(weight + log_slope), float(original_mu), m, s, a, b, lp))
        mass_terms.append([log_weight + log_mass for log_weight, _, _, _, _, _, log_mass in section])
        expected_logs.append(math.log(float(expected)))
        pieces.extend(_Piece(log_weight + outer, loc, center, scale, a, b, log_mass)
                      for log_weight, loc, center, scale, a, b, log_mass in section)
    _check_segment_masses(mass_terms, expected_logs)
    return _as_piece_set(pieces), is_plain, log_mean_knot_error


def _log_mean(pieces, coordinate, counters, absolute_floor=None):
    ps = _as_piece_set(pieces)
    p_n = len(ps)
    if p_n == 0:
        return 0.
    mu_arr = ps.mu if coordinate == "mu" else ps.centered_mu
    with np.errstate(divide="ignore", invalid="ignore"):
        s_mu = np.sign(mu_arr)
        ell_mu = np.where(mu_arr != 0., np.log(np.abs(mu_arr)), -np.inf)
        v1 = ell_mu + ps.log_mass
        lp_lo = -.5 * ps.lo * ps.lo - LOG_NORM
        lp_hi = -.5 * ps.hi * ps.hi - LOG_NORM
        hi_gt = lp_lo < lp_hi
        s_a = np.where(lp_lo == lp_hi, 0., np.where(hi_gt, -1., 1.))
        a_max = np.maximum(lp_lo, lp_hi)
        b_min = np.minimum(lp_lo, lp_hi)
        ell_a = _diff_log_vec(a_max, b_min)
        v2 = np.log(ps.scale) + ell_a
        f1 = (s_mu != 0.) & (v1 != -np.inf)
        f2 = (s_a != 0.) & (v2 != -np.inf)
        both = f1 & f2
        s_out = np.zeros(p_n, dtype=np.float64)
        ell_out = np.full(p_n, -np.inf, dtype=np.float64)
        cond = np.ones(p_n, dtype=np.float64)
        # |x1| + |x2| per piece: the size against which its float64 rounding is read
        mag = np.where(both, np.logaddexp(v1, v2), np.where(f1, v1, np.where(f2, v2, -np.inf)))
        only1 = f1 & ~f2
        if only1.any():
            s_out[only1] = s_mu[only1]
            ell_out[only1] = v1[only1]
        only2 = f2 & ~f1
        if only2.any():
            s_out[only2] = s_a[only2]
            ell_out[only2] = v2[only2]
        if both.any():
            v1b, v2b = v1[both], v2[both]
            ell_m = np.maximum(v1b, v2b)
            x1 = s_mu[both] * np.exp(v1b - ell_m)
            x2 = s_a[both] * np.exp(v2b - ell_m)
            signed = x1 + x2
            c_b = np.abs(signed) / (np.abs(x1) + np.abs(x2))
            sb = np.where(signed > 0., 1., np.where(signed < 0., -1., 0.))
            eb = np.where(signed != 0., ell_m + np.log(np.abs(signed)), -np.inf)
            s_out[both] = sb
            ell_out[both] = eb
            cond[both] = c_b

    errors = []
    bad = np.flatnonzero(cond < MAX_CANCEL_CONDITION)
    keep = np.ones(p_n, dtype=bool)
    for idx in bad:
        idx_i = int(idx)
        p = ps.piece(idx_i)
        m_val = float(mu_arr[idx_i])
        try:
            s_r, ell_r, c_r = _local_signed(p, m_val, lambda z, mv=m_val, sc=p.scale: _signed_number(mv + sc * z)[1], counters)
        except UnresolvedMoment as exc:
            _retain_limit(exc)
            c_r = 0.
        if c_r < MAX_CANCEL_CONDITION:
            errors.append(p.log_weight + _linear_bound(p, m_val))
            keep[idx_i] = False
        else:
            s_out[idx_i] = float(s_r)
            ell_out[idx_i] = float(ell_r)
            mag[idx_i] = float(ell_r) - math.log(max(float(c_r), MAX_CANCEL_CONDITION))

    sign, ell, condition = _sum_signed_arrays(s_out[keep], ps.log_weight[keep] + ell_out[keep])
    rounding = (_lse1d(ps.log_weight[keep] + mag[keep]) + LOG_SUM_ROUNDING) if keep.any() else -math.inf
    _check_mean_bounds(errors, ell, rounding, condition, absolute_floor,
                       "UNRESOLVED_LOG_MEAN_CANCELLATION", "UNRESOLVED_LOG_MEAN_TAIL")
    return _finite_value(sign, ell, "LOG_MEAN_NOT_REPRESENTED")


def _log_variance(pieces, mean, counters):
    ps = _as_piece_set(pieces)
    p_n = len(ps)
    with np.errstate(over="ignore", invalid="ignore"):
        mu_arr = ps.centered_mu - mean
    if not np.isfinite(mu_arr).all():
        raise UnresolvedMoment("LOG_VARIANCE_CENTER_NOT_REPRESENTED")
    with np.errstate(divide="ignore", invalid="ignore"):
        s_mu = np.sign(mu_arr)
        ell_mu = np.where(mu_arr != 0., np.log(np.abs(mu_arr)), -np.inf)
        lsig = np.log(ps.scale)
        lp_lo = -.5 * ps.lo * ps.lo - LOG_NORM
        lp_hi = -.5 * ps.hi * ps.hi - LOG_NORM
        hi_gt = lp_lo < lp_hi
        s_a = np.where(lp_lo == lp_hi, 0., np.where(hi_gt, -1., 1.))
        ell_a = _diff_log_vec(np.maximum(lp_lo, lp_hi), np.minimum(lp_lo, lp_hi))
        ok_lo = np.isfinite(ps.lo) & (ps.lo != 0.)
        sz0 = np.where(ok_lo, np.sign(ps.lo), 0.)
        lz0 = np.where(ok_lo, np.log(np.abs(ps.lo)) + lp_lo, -np.inf)
        ok_hi = np.isfinite(ps.hi) & (ps.hi != 0.)
        sz1 = np.where(ok_hi, np.sign(ps.hi), 0.)
        lz1 = np.where(ok_hi, np.log(np.abs(ps.hi)) + lp_hi, -np.inf)

        s_mat = np.empty((p_n, 5), dtype=np.float64)
        l_mat = np.empty((p_n, 5), dtype=np.float64)
        s_mat[:, 0] = 1.
        l_mat[:, 0] = 2. * ell_mu + ps.log_mass
        s_mat[:, 1] = s_mu * s_a
        l_mat[:, 1] = LOG_TWO + ell_mu + lsig + ell_a
        s_mat[:, 2] = 1.
        l_mat[:, 2] = 2. * lsig + ps.log_mass
        s_mat[:, 3] = sz0
        l_mat[:, 3] = 2. * lsig + lz0
        s_mat[:, 4] = -sz1
        l_mat[:, 4] = 2. * lsig + lz1

        active = (s_mat != 0.) & (l_mat != -np.inf)
        l_masked = np.where(active, l_mat, -np.inf)
        ell_max = l_masked.max(axis=1)
        has_any = active.any(axis=1)
        scaled = np.where(active, s_mat * np.exp(l_masked - np.where(has_any, ell_max, 0.)[:, None]), 0.)
        # Exact math.fsum per row preserves bit-equality with _sum_signed on the 5 terms.
        signed = np.fromiter((math.fsum(r) for r in scaled.tolist()), dtype=np.float64, count=p_n)
        # Five terms in [0, 1]: a plain sum decides the screen except near it, where fsum is kept.
        abs_scaled = np.abs(scaled)
        abs_sum = abs_scaled.sum(axis=1)
        near = has_any & (np.abs(signed) < 1e-4 * abs_sum)
        if near.any():
            abs_sum[near] = [math.fsum(r) for r in abs_scaled[near].tolist()]
        cond = np.where(has_any, np.abs(signed) / abs_sum, 1.)
        sign = np.where(has_any & (signed > 0.), 1, np.where(has_any & (signed < 0.), -1, 0))
        log_val = np.where(sign > 0, ell_max + np.log(np.where(signed > 0., signed, 1.)), -np.inf)

    errors = []
    bad = np.flatnonzero((sign <= 0) | (cond < MAX_CANCEL_CONDITION))
    keep = np.ones(p_n, dtype=bool)
    for idx in bad:
        idx_i = int(idx)
        p = ps.piece(idx_i)
        m_val = float(mu_arr[idx_i])
        try:
            log_val[idx_i] = _positive_local(
                lambda z, mv=m_val, sc=p.scale: 2 * _signed_number(mv + sc * z)[1], p.lo, p.hi, counters)
        except UnresolvedMoment as exc:
            _retain_limit(exc)
            row_terms = l_mat[idx_i, s_mat[idx_i] != 0.]
            errors.append(p.log_weight + _lse1d(row_terms))
            keep[idx_i] = False
    log_value = _lse1d(ps.log_weight[keep] + log_val[keep])
    _check_unresolved_bound(errors, log_value, "UNRESOLVED_LOG_VARIANCE_TAIL")
    return log_value


def _tilted_array(ps: _PieceSet, mu_arr: np.ndarray, t: float) -> np.ndarray:
    tilt = t * ps.scale
    exponent = t * mu_arr + .5 * tilt * tilt
    if not np.isfinite(exponent).all():
        raise UnresolvedMoment("TILT_EXPONENT_NOT_REPRESENTED")
    return exponent + _log_p_array(ps.lo - tilt, ps.hi - tilt)


def _arithmetic_mean_near_zero(pieces, coordinate, counters, absolute_floor=None):
    ps = _as_piece_set(pieces)
    p_n = len(ps)
    mu_arr = ps.mu if coordinate == "mu" else ps.centered_mu
    tilts = _tilted_array(ps, mu_arr, 1.)
    near = np.abs(tilts - ps.log_mass) <= MAX_CANCEL_CONDITION
    s_out = np.zeros(p_n, dtype=np.float64)
    ell_out = np.full(p_n, -np.inf, dtype=np.float64)
    far = ~near
    if far.any():
        tf, mf = tilts[far], ps.log_mass[far]
        lt = tf < mf
        s_out[far] = np.where(tf == mf, 0., np.where(lt, -1., 1.))
        ell_out[far] = _diff_log_vec(np.maximum(tf, mf), np.minimum(tf, mf))
    errors = []
    keep = np.ones(p_n, dtype=bool)
    for idx in np.flatnonzero(near):
        idx_i = int(idx)
        p = ps.piece(idx_i)
        m_val = float(mu_arr[idx_i])
        try:
            s_r, ell_r, c_r = _local_signed(
                p, m_val, lambda z, mv=m_val, sc=p.scale: _near_log_absolute(mv + sc * z), counters)
        except UnresolvedMoment as exc:
            _retain_limit(exc)
            c_r = 0.
        if c_r < MAX_CANCEL_CONDITION:
            errors.append(p.log_weight + float(np.logaddexp(float(tilts[idx_i]), p.log_mass)))
            keep[idx_i] = False
        else:
            s_out[idx_i] = float(s_r)
            ell_out[idx_i] = float(ell_r)
    s, ell, condition = _sum_signed_arrays(s_out[keep], ps.log_weight[keep] + ell_out[keep])
    # Each kept term is a difference of exp(tilt) and the mass, so both bound its rounding.
    rounding = (_lse1d(ps.log_weight[keep] + np.logaddexp(tilts[keep], ps.log_mass[keep])) + LOG_SUM_ROUNDING
                if keep.any() else -math.inf)
    _check_mean_bounds(errors, ell, rounding, condition, absolute_floor,
                       "UNRESOLVED_ARITHMETIC_MEAN_CANCELLATION", "UNRESOLVED_ARITHMETIC_MEAN_TAIL")
    return _Mean.from_signed(s, ell)


def _signed_expm1(log_mean):
    try:
        return _Mean.from_value(math.expm1(log_mean))
    except OverflowError:
        return _Mean.from_signed(1, _near_log_absolute(log_mean))


def _exp_moments(pieces, origin, plain, counters, want_mean, want_variance, keep_residue=False, absolute_floor=None):
    ps = _as_piece_set(pieces)
    l1_parts = _tilted_array(ps, ps.centered_mu, 1.)
    l1 = _lse1d(ps.log_weight + l1_parts)
    mean = None
    relative_mean = None
    if want_mean:
        log_raw_mean = origin + l1
        if plain and len(ps) == 1 and abs(log_raw_mean) <= MAX_CANCEL_CONDITION:
            # Distinguish an algebraic zero from a positive underflow and from cancellation after rounding sigma².
            p0 = ps.piece(0)
            exact = Fraction(p0.mu) + Fraction(p0.scale) ** 2 / 2
            log_raw_mean = float(exact)
            if log_raw_mean == 0. and exact:
                logarithm = math.log(abs(exact.numerator)) - math.log(exact.denominator)
                mean = _Mean.from_signed(1 if exact > 0 else -1, logarithm)
        if mean is None:
            if abs(log_raw_mean) > MAX_CANCEL_CONDITION or (plain and len(ps) == 1):
                mean = _signed_expm1(log_raw_mean)
            else:
                mean = _arithmetic_mean_near_zero(ps, "mu", counters, absolute_floor)

        if keep_residue and mean.value is not None and origin and abs(l1) <= MAX_CANCEL_CONDITION:
            if plain and len(ps) == 1:
                sig = float(ps.scale[0])
                relative_mean = (_signed_expm1(.5 * sig * sig) if .5 * sig * sig > 0.
                                 else _Mean.from_signed(1, 2 * math.log(sig) - math.log(2.)))
            else:
                relative_mean = _arithmetic_mean_near_zero(ps, "centered_mu", counters, absolute_floor)
            base = _signed_expm1(origin).value
            shift = _projection(origin + relative_mean.log_abs)
            if base is None or shift is None:
                raise UnresolvedMoment("ARITHMETIC_MEAN_RESIDUE_NOT_REPRESENTED")
            value = math.fsum([base, relative_mean.sign * shift])
            residue = math.fsum([base, relative_mean.sign * shift, -value])
            mean = _Mean.from_value(value, residue)
    if not want_variance:
        return mean, None

    if plain:
        # Per component: within-component lognormal variance plus the squared mean offset.
        sig2 = ps.scale * ps.scale
        if not np.isfinite(sig2).all():
            raise UnresolvedMoment("PLAIN_VARIANCE_EXPONENT_NOT_REPRESENTED")
        tiny = sig2 < MIN_NORMAL
        scale_log = np.empty_like(sig2)
        scale_log[tiny] = 2. * np.log(ps.scale[tiny])
        scale_log[~tiny] = np.log(-np.expm1(-sig2[~tiny]))
        within = 2. * ps.centered_mu + 2. * sig2 + scale_log
        between = 2. * _diff_log_vec(np.maximum(l1_parts, l1), np.minimum(l1_parts, l1))
        return mean, 2 * origin + _lse1d(ps.log_weight + np.logaddexp(within, between))

    l2_parts = _tilted_array(ps, ps.centered_mu, 2.)
    l2 = _lse1d(ps.log_weight + l2_parts)
    delta = 2 * l1 - l2
    if delta < -10 * MAX_CANCEL_CONDITION * max(1., abs(l1), abs(l2)):
        return mean, 2 * origin + l2 + math.log(-math.expm1(delta))

    if abs(l1) <= MAX_CANCEL_CONDITION:
        if relative_mean is None:
            relative_mean = mean if mean is not None and origin == 0 else _arithmetic_mean_near_zero(ps, "centered_mu", counters)
        if relative_mean.value is None:
            raise UnresolvedMoment("CENTERED_ARITHMETIC_MEAN_NOT_REPRESENTED")
        l1 = math.log1p(relative_mean.value)

    def log_diff_square(x):
        return 2 * _difference(x, l1)[1]

    gk_ok, gk_vals = _gk21_exp_variance_pieces(ps, l1, counters)
    parts_arr = ps.log_weight + gk_vals
    keep = gk_ok.copy()
    errors = []
    for idx in np.flatnonzero(~gk_ok):
        idx_i = int(idx)
        p = ps.piece(idx_i)
        try:
            log_value = _positive_local(lambda z, cm=p.centered_mu, sc=p.scale: log_diff_square(cm + sc * z), p.lo, p.hi, counters)
        except UnresolvedMoment as exc:
            _retain_limit(exc)
            twice = float(np.logaddexp(float(l2_parts[idx_i]), 2 * l1 + p.log_mass))
            errors.append(p.log_weight + math.log(2.) + twice)
        else:
            parts_arr[idx_i] = p.log_weight + log_value
            keep[idx_i] = True
    log_value = _lse1d(parts_arr[keep])
    _check_unresolved_bound(errors, log_value, "UNRESOLVED_ARITHMETIC_VARIANCE_TAIL")
    return mean, 2 * origin + log_value


def _local_log_density_upper(log_w, shifted, sig, lo, hi):
    """Gaussian PDF envelope on a root bracket, in local coordinates.

    Each component peaks at its mean or the nearest endpoint. Round its
    distance down before squaring; cap at 32 sigmas to retain a conservative
    finite log envelope even for remote or overflowing distances.
    """
    terms = []
    for weight, mu, scale in zip(log_w, shifted, sig, strict=True):
        mu, scale = float(mu), float(scale)
        distance = max(0., float(lo) - mu, mu - float(hi))
        lower = math.nextafter(distance, 0.)
        z = min(32., math.nextafter(lower / scale, 0.))
        exponent = math.nextafter(.5 * z * z, 0.)
        terms.append(float(weight) - math.log(scale) - exponent)
    # This fallback evaluates many very short component vectors. A stable
    # scalar reduction avoids a SciPy dispatch at every knot; fsum retains
    # the small positive terms without changing the envelope or its headroom.
    peak = max(terms)
    value = peak + math.log(math.fsum(math.exp(t - peak) for t in terms)) - LOG_NORM
    # Leave headroom for the floating log/reduction operations. As with the
    # original comparator, this is not an end-to-end interval-arithmetic claim.
    return value + 32 * np.finfo(float).eps * (1 + abs(value))


def _cut_error_radius(value, lower, upper):
    """Outward bound on movement from the used cut to any enclosed true root."""
    if not all(math.isfinite(x) for x in (value, lower, upper)) or not lower <= value <= upper:
        return math.inf
    if lower == upper:
        return 0.
    return math.nextafter(max(value - lower, upper - value), math.inf)


def _refined_knot_bound(member, i, origin, outer, traced):
    """Tighten only the density envelope; keep the same roots and error budget."""
    active = member.weights[i] > 0.
    if not _mapped(member, i) or np.count_nonzero(active) <= 1:
        return -math.inf
    w, mu, sig = (np.asarray(a[i, active], dtype=np.float64)
                  for a in (member.weights, member.locations, member.scales))
    log_w = np.log(w)
    log_w -= logsumexp(log_w)
    shifted = np.array([float(x) - origin for x in mu])
    mass = np.diff(member.g[i])
    slopes = np.full_like(mass, -math.inf)
    np.log(mass, out=slopes, where=mass > 0.)
    slopes -= np.log(np.diff(member.u))
    global_density = float(logsumexp(log_w - np.log(sig))) - LOG_NORM
    value, lower, upper = traced
    errors = []
    for j, (used, lo, hi) in enumerate(zip(value, lower, upper, strict=True)):
        # Only the strip from the actual cut to the true root changes the
        # moment. The entire root enclosure is a needlessly loose width.
        width = _cut_error_radius(float(used), float(lo), float(hi))
        if not math.isfinite(width):
            return math.inf
        abs_x = abs(origin) + max(abs(float(lo)), abs(float(hi)))
        if width <= 0. or abs_x <= 0.:
            continue
        left, right = map(float, slopes[j:j + 2])
        if left == right == -math.inf:
            continue
        jump = _difference(left, right)[1]
        jump = float(np.logaddexp(jump, max(left, right) + math.log(4 * np.finfo(float).eps)))
        density = _local_log_density_upper(log_w, shifted, sig, lo, hi)
        density = min(global_density, density) if math.isfinite(density) else global_density
        errors.append(jump + math.log(abs_x) + min(0., density + math.log(width)) + outer)
    # Every root may be exact (zero width); an empty bound is log(0).
    return float(logsumexp(errors)) if errors else -math.inf


def _statistics(pieces, origin, plain, counters, symmetric, requested, knot_bound, certify_origin, *,
                keep_residue=False, refine_knot_bound=None, absolute_mean=False):
    log_variance = bool(requested & LOG_VARIANCE_FIELDS)
    arith_variance = bool(requested & ARITHMETIC_VARIANCE_FIELDS)
    want_log = "log_mean" in requested
    want_arithmetic = "arithmetic_mean" in requested
    single = plain and len(pieces) == 1
    log_mean = log_log_var = arith_mean = arith_log_var = None
    reflection_center = 0. if symmetric else None
    # Only first moments read the absolute floor; a variance keeps its relative checks.
    floor = _log_absolute_floor(pieces) if absolute_mean else None

    def resolved_mean(coordinate):
        nonlocal reflection_center
        if symmetric:
            return 0. if coordinate == "mu" else -origin
        if reflection_center is None:
            if single:
                return float((pieces.mu if coordinate == "mu" else pieces.centered_mu)[0]) if isinstance(pieces, _PieceSet) else getattr(pieces[0], coordinate)
            try:
                return _log_mean(pieces, coordinate, counters, floor if coordinate == "mu" else None)
            except UnresolvedMoment as exc:
                # Ordinary estimates, knot-bound errors and work limits retain their old behavior.
                if exc.reason != "UNRESOLVED_LOG_MEAN_CANCELLATION" or not origin or not certify_origin(origin):
                    raise
                reflection_center = origin
        return reflection_center if coordinate == "mu" else 0.

    if want_log:
        physical = resolved_mean("mu")
        if reflection_center is None:
            allowed = _signed_number(physical)[1] + math.log(LOG_MEAN_KNOT_RELATIVE_BUDGET)
            if floor is not None:
                allowed = max(allowed, floor)
            if knot_bound > allowed and refine_knot_bound is not None:
                knot_bound = refine_knot_bound()
            if knot_bound > allowed:
                raise UnresolvedMoment("UNRESOLVED_LOG_MEAN_KNOT_BOUNDS")
        log_mean = _Mean.from_value(physical)
    if log_variance:
        center = resolved_mean("centered_mu")
        log_log_var = _log_variance(pieces, center, counters)
        if want_log and reflection_center is not None:
            log_mean = _Mean.from_value(reflection_center)
        elif keep_residue and want_log and origin and abs(center) <= LOCAL_RESIDUE_RELATIVE_MAX * abs(origin):
            rounded = math.fsum([origin, center])
            if abs(rounded - log_mean.value) > 32 * math.ulp(rounded):
                raise UnresolvedMoment("LOG_MEAN_RESIDUE_UNRESOLVED")
            log_mean = _Mean.from_value(rounded, math.fsum([origin, center, -rounded]))
    if want_arithmetic or arith_variance:
        arith_mean, arith_log_var = _exp_moments(pieces, origin, plain, counters, want_arithmetic, arith_variance, keep_residue,
                                                 floor)
    return {"log_mean": log_mean, "log_log_variance": log_log_var,
            "arithmetic_mean": arith_mean, "log_arithmetic_variance": arith_log_var}


def _pool_mean_gamma(n):
    if n + 12 >= 2**53:
        return math.inf
    ku = math.ldexp(n + 12, -53)
    denominator = math.nextafter(1. - ku, 0.)
    return math.nextafter(ku / denominator, math.inf)


def _stored_pool_mean_is_safe(value, means, coarse_products, residue_products):
    """Bound arithmetic on the stored binary64 means; upstream moment errors are outside this bound."""
    if value == 0.:
        return all(m.value == 0. and m.residue == 0. for m in means)

    products = coarse_products + residue_products
    magnitude = max(abs(value), *(abs(x) for x in products))
    if not math.isfinite(magnitude):
        return False
    exponent = math.frexp(magnitude)[1]
    # Scale by an exact power of two. Round each bound outward, including at subnormal projections.
    try:
        target = math.nextafter(math.ldexp(abs(value), -exponent - 28), 0.)
        if target == 0.:
            return False
        total = 0.
        for item in products:
            if item:
                term = math.nextafter(math.ldexp(abs(item), -exponent), math.inf)
                total = math.nextafter(total + term, math.inf)
        n = len(means)
        gamma = _pool_mean_gamma(n)
        if not math.isfinite(gamma):
            return False
        tick = math.nextafter(math.ldexp(math.ulp(0.), -exponent), math.inf)
        relative = math.nextafter(gamma * total, math.inf)
        underflow = math.nextafter((4*n + 16) * tick, math.inf)
        upper = math.nextafter(relative + underflow, math.inf)
    except OverflowError:
        return False
    return math.isfinite(upper) and upper <= target


def _exact_stored_pool_mean(means, weights):
    exact = sum(Fraction(float(w)) * (Fraction(float(m.value)) + Fraction(float(m.residue)))
                for w, m in zip(weights, means, strict=True))
    if not exact:
        return _Mean.from_value(0.)
    try:
        rounded = float(exact)
    except OverflowError:
        rounded = None
    if rounded and math.isfinite(rounded):
        return _Mean.from_value(rounded, float(exact - Fraction(rounded)))
    log_abs = math.log(abs(exact.numerator)) - math.log(exact.denominator)
    return _Mean(None, 1 if exact > 0 else -1, log_abs)


def _plain_pool_mean_screen(value, member_means, weights):
    """Sufficient vector screen using A <= n * max(abs(rounded product)), with no residue."""
    n = len(weights)
    gamma = _pool_mean_gamma(n)
    if not math.isfinite(gamma):
        return np.zeros(value.shape, dtype=bool)
    source_zero = np.ones(value.shape, dtype=bool)
    largest_product = np.zeros_like(value)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for w, means in zip(weights, member_means, strict=True):
            np.logical_and(source_zero, means == 0., out=source_zero)
            np.maximum(largest_product, np.abs(float(w) * means), out=largest_product)
        absolute = np.abs(value)
        magnitude = np.maximum(absolute, largest_product)
        exponent = np.frexp(magnitude)[1]
        target = np.nextafter(np.ldexp(absolute, -exponent - 28), 0.)
        largest_up = np.nextafter(np.ldexp(largest_product, -exponent), np.inf)
        total = np.nextafter(n * largest_up, np.inf)
        tick = np.nextafter(np.ldexp(math.ulp(0.), -exponent), np.inf)
        relative = np.nextafter(gamma * total, np.inf)
        underflow = np.nextafter((4*n + 16) * tick, np.inf)
        upper = np.nextafter(relative + underflow, np.inf)
    certified = np.isfinite(magnitude) & np.isfinite(upper) & (target > 0.) & (upper <= target)
    return certified | ((value == 0.) & source_zero)


def _repair_plain_pool_mean(value, member_means, weights, rows, eligible, field):
    """Correct only emitted means. Keep the caller's already-computed variance center."""
    zeros = [0.] * len(weights)
    for start in range(0, len(value), PLAIN_MEAN_SCREEN_ROWS):
        sl = slice(start, start + PLAIN_MEAN_SCREEN_ROWS)
        screened = _plain_pool_mean_screen(value[sl], (m[sl] for m in member_means), weights)
        need_check = eligible[sl] & ~screened
        for i in start + np.flatnonzero(need_check):
            means = [_Mean.from_value(float(column[i])) for column in member_means]
            products = [float(w) * m.value for w, m in zip(weights, means, strict=True)]
            if _stored_pool_mean_is_safe(float(value[i]), means, products, zeros):
                continue
            exact = _exact_stored_pool_mean(means, weights)
            if exact.value is None:
                raise UnresolvedMoment(f"{field.upper()}_NOT_REPRESENTED", row=int(rows[i]))
            value[i] = exact.value


def _raw_pool_field(parts, weights, mean_key, var_key):
    """Combine stored weights using the legacy rounded coarse center plus hidden local residues.

    The coarse center follows the existing ordered float64 weighted sum, so a
    sub-ULP drift in total wire mass does not add a variance floor by itself.
    Keep local residues separately when projected means hide their variation.
    Certification and exact rescue change only the emitted mean projection.
    """
    means = [s[mean_key] for s in parts]
    if means[0] is None:
        return None, None
    physical = all(m.value is not None for m in means)
    if physical:
        coarse = 0.
        coarse_products = []
        for w, x in zip(weights, means, strict=True):
            product = float(w) * x.value
            coarse_products.append(product)
            coarse += product
        if math.isfinite(coarse):
            residue_products = [float(w) * x.residue for w, x in zip(weights, means, strict=True)]
            residue = math.fsum(residue_products)
            try:
                value = math.fsum([coarse, residue])
                result = _Mean.from_value(value, math.fsum([coarse, residue, -value]))
            except OverflowError:
                physical = False
            else:
                if not _stored_pool_mean_is_safe(value, means, coarse_products, residue_products):
                    result = _exact_stored_pool_mean(means, weights)
        else:
            physical = False
    if not physical:
        if any(m.residue for m in means):
            raise UnresolvedMoment("RAW_POOL_MEAN_RESIDUE_RANGE")
        sign, ell, condition = _sum_signed((m.sign, math.log(w) + m.log_abs) for w, m in zip(weights, means, strict=True))
        if condition < MAX_CANCEL_CONDITION:
            raise UnresolvedMoment("RAW_POOL_MEAN_CANCELLATION")
        result = _Mean.from_signed(sign, ell)
    if parts[0][var_key] is None:
        return result, None
    terms = []
    # Preserve any explicitly transmitted, non-unit wire mass.
    identical = (physical and math.fsum(weights) == 1. and
                 all(m.value == means[0].value and m.residue == means[0].residue for m in means))
    for w, mean, part in zip(weights, means, parts, strict=True):
        if identical:
            distance = -math.inf  # exactly zero between-member variance
        elif physical:
            try:
                distance = _signed_number(math.fsum([mean.value, -coarse, mean.residue, -residue]))[1]
            except OverflowError:
                distance = _sum_signed(((mean.sign, mean.log_abs), _signed_number(-coarse)))[1]
        else:
            distance = _sum_signed(((mean.sign, mean.log_abs), (-result.sign, result.log_abs)))[1]
        terms.append(math.log(w) + float(np.logaddexp(part[var_key], 2 * distance)))
    return result, float(logsumexp(terms))


def _project_fields(stats, requested, strict_range):
    values = {key: None for key in MOMENT_FIELDS}
    for key in ("log_mean", "arithmetic_mean"):
        if key in requested:
            values[key] = stats[key].value
    for key, source, factor in (("log_variance", "log_log_variance", 1.), ("log_log_variance", "log_log_variance", None),
                                 ("arithmetic_variance", "log_arithmetic_variance", 1.),
                                 ("log_arithmetic_variance", "log_arithmetic_variance", None),
                                 ("arithmetic_std", "log_arithmetic_variance", .5)):
        if key in requested:
            val = stats[source]
            if not math.isfinite(val):
                raise UnresolvedMoment(f"{source.upper()}_UNRESOLVED")
            values[key] = val if factor is None else _projection(val * factor)
    for key in sorted(requested):
        if values[key] is None and (strict_range or key in {"log_mean", "arithmetic_mean"}):
            raise UnresolvedMoment(f"{key.upper()}_NOT_REPRESENTED")
    return values


def _member_packet(member, rows):
    return quantile.Member(member.weights[rows], member.locations[rows], member.scales[rows], member.u,
                           None if member.g is None else member.g[rows], None if member.active is None else member.active[rows])


def _check_moment_member(member, n):
    """Moments of internal monotone PIT maps also exist when a segment has zero slope."""
    base = quantile.reference._check_member(quantile.Member(member.weights, member.locations, member.scales), n)
    if member.u is None and member.g is None:
        return base
    if member.u is None or member.g is None:
        raise ValueError("member needs both PIT knot arrays")
    u, g = (np.asarray(knots, dtype=np.float64) for knots in (member.u, member.g))
    active = np.ones(n, dtype=bool) if member.active is None else np.asarray(member.active, dtype=bool)
    if u.ndim != 1 or u.size < 2 or g.shape != (n, u.size) or active.shape != (n,):
        raise ValueError("invalid PIT knot arrays")
    if not active.any():
        return base
    active_g = g[active]
    if (not (np.isfinite(u).all() and np.isfinite(active_g).all())
            or u[0] != 0 or u[-1] != 1 or not ((active_g[:, 0] == 0) & (active_g[:, -1] == 1)).all()
            or not ((np.diff(u) > 0).all() and (np.diff(active_g, axis=1) >= 0).all())):
        raise ValueError("moment PIT knots need strictly increasing u and nondecreasing g from zero to one")
    return quantile.Member(base.weights, base.locations, base.scales, u, g, active)


def _packet_moments(members, weights, requested, preserve_outer, offset, strict_range, absolute_mean=False):
    n = members[0].weights.shape[0]
    rows = np.arange(n)
    nominal = np.zeros(n, dtype=np.int64)
    for m in members:
        fractions = np.where(_mapped_mask(m), 0 if m.u is None else m.u.size - 1, 1)
        nominal += np.count_nonzero(m.weights > 0., axis=1) * fractions
    oversized = np.flatnonzero(nominal > MAX_PIECES)
    if oversized.size:
        raise UnresolvedMoment("PIECE_WORK_LIMIT", row=offset + int(oversized[0]))
    logs = np.log(weights)
    logs -= logsumexp(logs)
    with np.errstate(divide="ignore"):
        inner = [np.log(m.weights) for m in members]
    peaks = [np.argmax(x, axis=1) for x in inner]
    origins = [m.locations[rows, j] for m, j in zip(members, peaks, strict=True)]
    if not preserve_outer:
        local = [outer + x[rows, j] - logsumexp(x, axis=1) for x, j, outer in zip(inner, peaks, logs, strict=True)]
        origin = np.asarray(origins)[np.argmax(local, axis=0), rows]
        origins = [origin] * len(members)
    cuts = _knot_enclosures(members, origins, offset)
    raw_fields = requested
    if preserve_outer and requested & LOG_VARIANCE_FIELDS:
        raw_fields |= {"log_mean"}
    if preserve_outer and requested & ARITHMETIC_VARIANCE_FIELDS:
        raw_fields |= {"arithmetic_mean"}
    # _statistics reads the symmetry flag only for log moments.
    need_log_sym = bool(raw_fields & (LOG_VARIANCE_FIELDS | {"log_mean"}))
    for i in rows:
        counters = _Counters()
        try:
            outer = np.zeros(len(members)) if preserve_outer else logs
            pieces = [_component_pieces(m, i, float(a[i]), w, counters, traced.get(i))
                      for m, a, w, traced in zip(members, origins, outer, cuts, strict=True)]
            if preserve_outer:
                stats = [_statistics(group, float(a[i]), plain, counters, need_log_sym and _exact_reflection((m,), i, (1.,)),
                                     raw_fields, bound,
                                     lambda origin, m=m: _exact_reflection((m,), i, (1.,), origin), keep_residue=True,
                                     absolute_mean=absolute_mean,
                                     refine_knot_bound=lambda m=m, a=a, traced=traced:
                                         _refined_knot_bound(m, i, float(a[i]), 0., traced.get(i)))
                         for (group, plain, bound), a, m, traced in zip(pieces, origins, members, cuts, strict=True)]
                lm, lv = _raw_pool_field(stats, weights, "log_mean", "log_log_variance")
                am, av = _raw_pool_field(stats, weights, "arithmetic_mean", "log_arithmetic_variance")
                stats = {"log_mean": lm, "log_log_variance": lv, "arithmetic_mean": am, "log_arithmetic_variance": av}
            else:
                groups, plain, bounds = zip(*pieces, strict=True)
                symmetric = bool(requested & (LOG_VARIANCE_FIELDS | {"log_mean"})) and _exact_reflection(members, i, weights)
                stats = _statistics(_concat_pieces(groups), float(origins[0][i]), all(plain), counters,
                                    symmetric, requested, _lse1d(bounds),
                                    lambda origin: _exact_reflection(members, i, weights, origin),
                                    absolute_mean=absolute_mean,
                                    refine_knot_bound=lambda: _lse1d([
                                        _refined_knot_bound(m, i, float(a[i]), w, traced.get(i))
                                        for m, a, w, traced in zip(members, origins, outer, cuts, strict=True)]))
            values = _project_fields(stats, requested, strict_range)
            yield Moments(**values, pieces=counters.pieces, knot_roots=counters.knot_roots, quadrature_evaluations=counters.quad)
        except UnresolvedMoment as exc:
            raise UnresolvedMoment(exc.reason, row=offset + int(i)) from exc


def _moment_rows(members, pool_weights, fields, preserve_outer, absolute_mean=False):
    requested = MOMENT_FIELDS if fields is None else frozenset(fields)
    if not requested or requested - MOMENT_FIELDS:
        raise ValueError("fields must name supported moments")
    if not members:
        raise ValueError("at least one Gaussian member is required")
    n = members[0].weights.shape[0]
    if any(m.weights.shape[0] != n for m in members):
        raise ValueError("mixture members must have the same number of rows")
    if pool_weights is None:
        # The renormalized pool is invariant to a common factor; the raw pool uses weights as given.
        weights = np.full(len(members), 1. / len(members)) if preserve_outer else np.ones(len(members))
    else:
        weights = np.asarray(pool_weights, dtype=np.float64)
    if weights.shape != (len(members),) or not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("pool weights must be positive and finite")
    if preserve_outer and abs(math.fsum(weights.tolist()) - 1.) > MASS_TOL:
        raise ValueError("preserve_outer requires pool weights summing to one")
    cols = sum(m.weights.shape[1] for m in members)
    step = min(PACKET_ROWS, max(1, quantile.MAX_COMPONENT_CELLS // max(cols, 1)))
    for offset in range(0, n, step):
        rows = slice(offset, min(n, offset + step))
        packet = tuple(_check_moment_member(_member_packet(m, rows), rows.stop - rows.start) for m in members)
        yield from _packet_moments(packet, weights, requested, preserve_outer, offset, fields is not None, absolute_mean)


def moments_rows(members, pool_weights=None, *, fields=None, preserve_outer=False):
    """Checked row diagnostics; any refusal index addresses the full request."""
    return list(_moment_rows(members, pool_weights, fields, preserve_outer))


def moment_arrays(members, fields, pool_weights=None, *, preserve_outer=False, absolute_mean=False):
    """Project only the requested columns, without retaining row packets.

    ``absolute_mean``: a log or arithmetic mean whose relative check fails (cancellation near zero, knot or tail
    bounds) is still returned when its error bound stays below ``MEAN_ABSOLUTE_SCALE_BUDGET`` times the law's
    pooled component scale.  For first-moment reads of decisions; variances keep their relative checks."""
    if not members:
        raise ValueError("at least one Gaussian member is required")
    result = tuple(np.empty(members[0].weights.shape[0]) for _ in fields)
    for i, row in enumerate(_moment_rows(members, pool_weights, fields, preserve_outer, absolute_mean)):
        for dest, field in zip(result, fields, strict=True):
            dest[i] = getattr(row, field)
    return result
