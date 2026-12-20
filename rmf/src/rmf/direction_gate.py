"""Research-only cell-specific selection of coherent directional GMMs.

The selector accepts separately archived, paired proper-score losses and
query keys, never query outcomes. A candidate is compared with the unchanged
adaptive law using strictly mature labels and issue-day balanced weights.
No automatic production activation or trading decision.
"""
from __future__ import annotations

import numpy as np

from .adaptive_pool import DAY_NS, _ints, _law
from .direction_calibration import shift_direction_probability
from . import dist as D

ARMS = ("base", "neutral", "momentum", "reversal", "climatology", "half_momentum")
METRICS = ("sCRPS", "NLL", "Brier")
MIN_ROWS = 64
MIN_DAYS = 4


def direction_laws(logits, loc, scale, momentum, climatology, *, climate_support, sign_consistent=False):
    """Fixed candidate laws with identical mixture masses and scales."""
    l, m, s = _law(logits, loc, scale)
    p = D.gmm_prob_above_np(l, m, s, np.zeros(len(l)))
    mom = np.asarray(momentum, dtype=float)
    climate = np.asarray(climatology, dtype=float)
    support = _ints(climate_support, "climate_support")
    for v in (mom, climate):
        if v.shape != p.shape or not np.isfinite(v).all() or ((v < 0.) | (v > 1.)).any():
            raise ValueError("invalid candidate probabilities")
    if support.shape != p.shape:
        raise ValueError("invalid support")
    targets = (np.full_like(p, .5), mom, 1.-mom,
               np.where(support > 0, .5*p+.5*climate, p), .5*p+.5*mom)
    return ((l,m,s), *(shift_direction_probability(l,m,s,v,sign_consistent=sign_consistent) for v in targets))


def score_direction_laws(laws, outcome):
    """Return [row, candidate, metric] losses on archived mature rows."""
    y = np.asarray(outcome, dtype=float)
    if len(laws) != len(ARMS) or y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("invalid score inputs")
    result = []
    for law in laws:
        l,m,s = _law(*law)
        if len(l) != len(y):
            raise ValueError("unaligned candidate rows")
        result.append(np.stack((D.gmm_crps_np(l,m,s,y),D.gmm_nll_np(l,m,s,y),
                                D.gmm_brier_up_np(l,m,s,y)),axis=-1))
    out = np.stack(result,axis=1)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite candidate losses")
    return out


def select_direction(query_asof, query_d, query_h, *, history_asof,
                     label_available, history_d, history_h, history_loss,
                     half_life_days, conservative=True):
    """Return candidate index per query. Cold cells keep base.

    Fixed gate: candidate improves Brier by >= 0.0001 on discounted
    mature history and its sCRPS and NLL absolute deltas do not exceed
    0.005 and 0.01. Rank eligible arms by CRPS+.25*NLL+2*Brier.
    Conservative mode adds a half-SE penalty over issue-day group means,
    so highly correlated coin rows do not masquerade as independent days.
    These are development heuristics, not formal significance guarantees.
    """
    qa,qd,qh = (_ints(v,k) for v,k in zip((query_asof,query_d,query_h),
                                           ("query_asof","query_d","query_h")))
    ha,la,hd,hh = (_ints(v,k) for v,k in zip((history_asof,label_available,history_d,history_h),
                                             ("history_asof","label_available","history_d","history_h")))
    loss = np.asarray(history_loss,dtype=float)
    if qa.shape != qd.shape or qa.shape != qh.shape or (qh<1).any():
        raise ValueError("invalid query cells")
    if (ha.shape != la.shape or ha.shape != hd.shape or ha.shape != hh.shape
            or (hh<1).any() or (la<=ha).any() or loss.shape!=(len(ha),len(ARMS),len(METRICS))
            or not np.isfinite(loss).all()):
        raise ValueError("invalid history")
    if not isinstance(conservative,(bool,np.bool_)):
        raise ValueError("invalid conservative option")
    days=float(half_life_days)
    if not np.isfinite(days) or not 1/86400<=days<=36525:
        raise ValueError("invalid half life")
    result=np.zeros(len(qa),dtype=np.int64)
    support=np.zeros(len(qa),dtype=np.int64)
    window=int(days*4*DAY_NS)
    for d,h in sorted(set(zip(qd.tolist(),qh.tolist()))):
        qi=np.flatnonzero((qd==d)&(qh==h))
        hi=np.flatnonzero((hd==d)&(hh==h))
        hi=hi[np.argsort(la[hi],kind="stable")]
        mat=la[hi]
        for t in np.unique(qa[qi]):
            q=qi[qa[qi]==t]
            a=np.searchsorted(mat,max(0,int(t)-window),side="left")
            b=np.searchsorted(mat,t,side="left")
            hist=hi[a:b]
            if len(hist)<MIN_ROWS:continue
            # Native issue-day blocks; never group by a future outcome.
            dates,inv,cnt=np.unique(ha[hist]//DAY_NS,return_inverse=True,return_counts=True)
            if len(dates)<MIN_DAYS:continue
            support[q]=len(hist)
            with np.errstate(over="ignore",invalid="ignore"):
                delta=loss[hist]-loss[hist,:1,:]
            if not np.isfinite(delta).all():
                raise ValueError("unrepresentable relative loss")
            decay=np.exp2((la[hist]-t)/(days*DAY_NS))
            dw=np.bincount(inv,weights=decay,minlength=len(dates))
            agg=np.zeros((len(dates),len(ARMS),len(METRICS)))
            np.add.at(agg,inv,decay[:,None,None]*delta)
            if np.any(dw<=0):raise ValueError("invalid mature weights")
            grouped=agg/dw[:,None,None]
            w=dw/cnt;w=w/w.sum()
            mean=np.sum(w[:,None,None]*grouped,axis=0)
            se=np.sqrt(np.sum(w[:,None,None]*(grouped-mean)**2,axis=0)*np.sum(w*w))
            adj=mean+(.5 if conservative else 0.)*se
            if not np.isfinite(adj).all():raise ValueError("nonfinite selection statistics")
            score=adj[:,0]+.25*adj[:,1]+2.*adj[:,2]
            good=(adj[:,2]<=-.0001)&(adj[:,0]<=.005)&(adj[:,1]<=.01)&(score<0.)
            good[0]=False
            if np.any(good):
                result[q]=int(np.argmin(np.where(good,score,np.inf)))
    return result,support


def apply_direction_choice(laws, choice):
    """Gather the selected law per row; no probability-only override."""
    if len(laws)!=len(ARMS):
        raise ValueError("unexpected number of candidate laws")
    parts=[_law(*law) for law in laws]
    c=_ints(choice,"choice")
    n=len(parts[0][0])
    if c.shape!=(n,) or np.any(c>=len(parts)) or any(
            p[0].shape!=parts[0][0].shape for p in parts):
        raise ValueError("invalid choice or candidate shape")
    # Every candidate is a location-only translation. Verify rather than
    # assume identical logits and widths.
    for l,m,s in parts[1:]:
        if not np.array_equal(l,parts[0][0]) or not np.array_equal(s,parts[0][2]):
            raise ValueError("candidate masses/scales differ")
    loc=np.stack([m for _,m,_ in parts],axis=1)[np.arange(n),c]
    return parts[0][0],loc,parts[0][2]
