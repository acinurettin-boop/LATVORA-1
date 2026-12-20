"""Research-only direction-preserving distribution-shape calibration.

Optimize the actual mixture's CRPS and NLL on strictly mature archived
forecasts. Never average quantiles, alter labels, or fit query outcomes.
The baseline retains at least half the probability mass.
"""
from __future__ import annotations
import numpy as np
from scipy.special import ndtri
from scipy.optimize import minimize
from .adaptive_pool import DAY_NS, _ints, _law
from . import dist as D

WIDTHS = (.35, .65, 1., 1.6, 2.5)
N = 1 + len(WIDTHS)
MIN_ROWS = 64
MIN_DAYS = 4
BASE_FLOOR = .5
RIDGE = .02


def shape_laws(logits, loc, scale):
    """Base and five Normal laws with the same P(Y>0).

    If the base p_up is saturated or too close to a numerical endpoint,
    callers must retain the base (the Normal inverse is not representable).
    Endpoint rows receive base-only weights to preserve the exact law.
    """
    l,m,s = _law(logits,loc,scale)
    p = D.gmm_prob_above_np(l,m,s,np.zeros(len(l)))
    if not np.isfinite(p).all() or ((p<0.)|(p>1.)).any():
        raise ValueError("invalid baseline direction")
    valid = (p>1e-10)&(p<1.-1e-10)
    z = ndtri(np.where(valid,p,.5))
    laws=[(l,m,s)]
    # Equal width padding for endpoint fallback is deliberately avoided.
    # Endpoints receive baseline-only pool weights, not a clipped direction.
    for width in WIDTHS:
        laws.append((np.zeros((len(p),1)),(width*z)[:,None],np.full((len(p),1),width)))
    return tuple(laws),valid


def archive_statistics(laws, outcome, valid):
    """Observation terms, pair terms and component log-densities.

    Statistics refer to whole candidate distributions, not to their
    standalone scores. Each row is a matched forecast/outcome pair.
    """
    if len(laws)!=N:
        raise ValueError("wrong shape candidate dictionary")
    parts=[_law(*v) for v in laws]
    y=np.asarray(outcome,dtype=float)
    ok=np.asarray(valid)
    if y.ndim!=1 or not np.isfinite(y).all() or ok.shape!=y.shape or ok.dtype!=bool or any(len(v[0])!=len(y) for v in parts):
        raise ValueError("unaligned archive")
    n=len(y);A=np.zeros((n,N));B=np.zeros((n,N,N));L=np.zeros((n,N))
    for i,(l,m,s) in enumerate(parts):
        w=D._np_softmax(l)
        # Chunk to bound the temporary cross-component tensor.
        for k in range(0,n,256):
            ix=slice(k,k+256)
            A[ix,i]=(w[ix]*D._A_np(y[ix,None]-m[ix],s[ix])).sum(-1)
            L[ix,i]=D.gmm_logpdf_np(l[ix],m[ix],s[ix],y[ix])
            for j in range(i+1):
                lj,mj,sj=parts[j];wj=D._np_softmax(lj[ix])
                pair=D._A_np(m[ix,:,None]-mj[ix,None,:],np.hypot(s[ix,:,None],sj[ix,None,:]))
                v=(w[ix,:,None]*wj[:,None,:]*pair).sum((1,2))
                B[ix,i,j]=B[ix,j,i]=v
    if not np.isfinite(A).all() or not np.isfinite(B).all() or not np.isfinite(L).all():
        raise ValueError("nonfinite shape archive statistic")
    return A,B,L,ok.copy()


def causal_shape_weights(query_asof,query_d,query_h,query_valid,*,history_asof,
                         label_available,history_d,history_h,statistics,
                         half_life_days):
    """At UTC day start, fit only earlier matured, matched history.

    UTC-day updates avoid fitting a new model for every high-frequency row.
    Equalize issuance-day contributions; decay by maturity. A neutral
    prior of eight effective issue days shrinks weights towards the base.
    Fit failures, insufficient support and extreme likelihood ratios
    return base-only weights. Return support as an audit field.
    """
    qa,qd,qh=(_ints(v,k) for v,k in zip((query_asof,query_d,query_h),("query_asof","query_d","query_h")))
    ha,la,hd,hh=(_ints(v,k) for v,k in zip((history_asof,label_available,history_d,history_h),
                                          ("history_asof","label_available","history_d","history_h")))
    qv=np.asarray(query_valid)
    A,B,L,hv=statistics
    A,B,L=(np.asarray(x,dtype=float) for x in (A,B,L))
    hv=np.asarray(hv)
    if (qa.shape!=qd.shape or qa.shape!=qh.shape or qv.shape!=qa.shape or qv.dtype!=bool or (qh<1).any()):
        raise ValueError("invalid query")
    if (not(ha.shape==la.shape==hd.shape==hh.shape==hv.shape) or hv.dtype!=bool
        or (la<=ha).any() or (hh<1).any() or A.shape!=(len(ha),N)
        or B.shape!=(len(ha),N,N) or L.shape!=(len(ha),N)
        or not all(np.isfinite(v).all() for v in (A,B,L))):
        raise ValueError("invalid shape archive")
    days=float(half_life_days)
    if not np.isfinite(days) or not 1/86400<=days<=36525:
        raise ValueError("invalid half life")
    prior=np.zeros(N);prior[0]=1.
    out=np.tile(prior,(len(qa),1));support=np.zeros(len(qa),np.int64)
    boundary=qa//DAY_NS*DAY_NS
    window=int(4*days*DAY_NS)
    for d,h in sorted(set(zip(qd.tolist(),qh.tolist()))):
        qi=np.flatnonzero((qd==d)&(qh==h)&qv)
        hi=np.flatnonzero((hd==d)&(hh==h)&hv)
        hi=hi[np.argsort(la[hi],kind="stable")];mt=la[hi]
        for t in np.unique(boundary[qi]):
            q=qi[boundary[qi]==t]
            j=np.searchsorted(mt,max(0,int(t)-window),side="left")
            k=np.searchsorted(mt,t,side="left");hist=hi[j:k]
            if len(hist)<MIN_ROWS:continue
            dates,inv,count=np.unique(ha[hist]//DAY_NS,return_inverse=True,return_counts=True)
            if len(dates)<MIN_DAYS:continue
            ww=np.exp2((la[hist]-t)/(days*DAY_NS))/count[inv]
            den=ww.sum();ww=ww/den
            a=ww@A[hist];b=np.einsum("i,ijk->jk",ww,B[hist])
            l=L[hist];density=np.exp(l-l.max(1,keepdims=True))
            if (density[:,0]<1e-250).any():
                # The fixed base lower bound makes the normal operating
                # objective safe. Refuse an unrepresentable extreme ratio.
                continue
            penalty=RIDGE+ .02*8./den
            def f(w):
                pdf=density@w
                if np.any(pdf<=0.):return np.inf,np.zeros(N)
                val=a@w-.5*w@b@w-.25*ww@np.log(pdf)+penalty*np.sum((w-prior)**2)
                grad=a-b@w-.25*((ww/pdf)@density)+2*penalty*(w-prior)
                return float(val),grad
            opt=minimize(f,prior,jac=True,method="SLSQP",bounds=[(BASE_FLOOR,1.)]+[(0.,1.-BASE_FLOOR)]*(N-1),
                         constraints={"type":"eq","fun":lambda w:w.sum()-1.,"jac":lambda w:np.ones(N)},
                         options={"ftol":1e-10,"maxiter":80})
            if not opt.success or not np.isfinite(opt.x).all():continue
            w=np.clip(opt.x,0.,1.);w/=w.sum()
            if w[0]<BASE_FLOOR-1e-10 or f(w)[0]>f(prior)[0]+1e-10:continue
            out[q]=w;support[q]=len(hist)
    return out,support


def pool_shape(laws,weights,valid):
    """Exact coherent mixture. Base-only fallback at invalid endpoints."""
    if len(laws)!=N:raise ValueError("wrong shape candidate dictionary")
    parts=[_law(*v) for v in laws]
    n=len(parts[0][0]);w=np.asarray(weights,dtype=float);ok=np.asarray(valid)
    if (w.shape!=(n,N) or ok.shape!=(n,) or ok.dtype!=bool or any(len(v[0])!=n for v in parts)
            or not np.isfinite(w).all() or (w<0.).any() or (w[:,0]<BASE_FLOOR-1e-10).any()
            or not np.allclose(w.sum(1),1.,rtol=0.,atol=1e-10)):
        raise ValueError("invalid shape weights")
    w=w.copy();w[~ok]=0.;w[~ok,0]=1.
    lg=[]
    for j,(l,_,_) in enumerate(parts):
        mass=np.full(n,-np.inf);np.log(w[:,j],out=mass,where=w[:,j]>0.)
        lg.append(D._np_log_softmax(l)+mass[:,None])
    return (np.concatenate(lg,axis=1),np.concatenate([v[1] for v in parts],axis=1),
            np.concatenate([v[2] for v in parts],axis=1))


def calibrate_intraday_shape(query_law, query_asof, query_d, query_h, *,
                             bar_seconds, history_law, history_asof,
                             label_available, history_d, history_h,
                             history_outcome):
    """Explicit opt-in replay entry point, restricted to intraday candidates.

    The caller supplies independently archived forecast vintages and their
    realized outcomes. Query outcomes are not accepted. Daily deployment
    is refused: daily regime-shift checks regressed. This helper is not
    called by serving or training defaults and is not a promotion decision.
    """
    if isinstance(bar_seconds, (bool, np.bool_)) or bar_seconds not in (60,300,900,3600):
        raise ValueError("shape calibration is an intraday research candidate only")
    laws, valid = shape_laws(*query_law)
    past, known = shape_laws(*history_law)
    if len(valid) != len(query_asof):
        raise ValueError("query law does not match query rows")
    weights, support = causal_shape_weights(
        query_asof, query_d, query_h, valid,
        history_asof=history_asof, label_available=label_available,
        history_d=history_d, history_h=history_h,
        statistics=archive_statistics(past, history_outcome, known),
        half_life_days=2.)
    return pool_shape(laws, weights, valid), weights, support
