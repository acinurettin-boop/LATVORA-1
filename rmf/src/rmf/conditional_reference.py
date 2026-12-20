"""Causal conditional scale-mixture reference; research only."""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize
from . import dist as D
from .reference_shape import WIDTHS

def state_at_rows(prepared,sids,asof,horizons):
    """Read only the visible prefix of each target at decision time."""
    sids=np.asarray(sids,dtype=str);asof=np.asarray(asof,dtype=np.int64);h=np.asarray(horizons,dtype=np.float64)
    if sids.ndim!=1 or asof.shape!=sids.shape or h.shape!=sids.shape or not np.isfinite(h).all() or (h<1).any():
        raise ValueError("invalid reference query rows")
    quiet=np.empty(len(sids));ratio=np.empty(len(sids))
    for sid in np.unique(sids):
        ix=np.flatnonzero(sids==sid);ps=prepared.streams[sid];k=np.searchsorted(ps.available,asof[ix],side='right')-1
        if (k<1).any():raise ValueError("reference requires a visible return")
        rv=ps.vol if ps.vol_ref is None else ps.vol_ref
        v=rv[k].astype(np.float64)
        if not np.isfinite(v).all() or (v<=0).any():raise ValueError("invalid reference volatility")
        # At most 64 and 8 causal close differences. Missing earlier history
        # is not treated as a zero return. Repeated closes are real observations.
        offsets=np.arange(64)
        j=k[:,None]-offsets[None,:];live=j>=1;j=np.maximum(j,1)
        r=ps.logc[j]-ps.logc[j-1]
        quiet[ix]=((r==0.)&live).sum(1)/live.sum(1)
        rr=np.where(live[:,:8],r[:,:8]/v[:,None],0.)
        ratio[ix]=(rr**2).sum(1)/live[:,:8].sum(1)
    # A short-memory, positive volatility forecast with fixed 8-bar
    # exponential reversion and shrinkage towards the causal reference.
    # No fitted outcomes, no altered labels. Bound only the *reference model*
    # scale ratio (not the target or neural forecast).
    lam=math.log(2)/8
    influence=-np.expm1(-h*lam)/(h*(-math.expm1(-lam)))
    u=np.sqrt(1.+.5*influence*(np.clip(ratio,0.,16.)-1.))
    regime=np.where(quiet>=.5,2,np.where(quiet<=.05,0,1)).astype(np.int64)
    return regime,u

def fit_conditional_weights(y,scale,prior=None,prior_count=0.,widths=WIDTHS):
    """Proper-score fit for the actual row-specific reference distribution."""
    y=np.asarray(y,dtype=np.float64);u=np.asarray(scale,dtype=np.float64);s=np.asarray(widths,dtype=np.float64)
    if y.ndim!=1 or not y.size or u.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(u).all() or (u<=0).any():
        raise ValueError("invalid mature conditional reference inputs")
    if s.ndim!=1 or len(s)<2 or not np.isfinite(s).all() or (s<=0).any():
        raise ValueError("invalid widths")
    prior=np.full(len(s),1./len(s)) if prior is None else np.asarray(prior,dtype=np.float64)
    if prior.shape!=s.shape or not np.isfinite(prior).all() or (prior<=0).any() or not np.isclose(prior.sum(),1.) or not math.isfinite(prior_count) or prior_count<0:
        raise ValueError("invalid reference prior")
    a=D._A_np(y[:,None],u[:,None]*s).mean(0)
    pair=u.mean()*D._A_np(np.zeros((len(s),len(s))),np.hypot(s[:,None],s[None,:]))
    sg=u[:,None]*s
    ll=-.5*(y[:,None]/sg)**2-np.log(sg)-.5*math.log(2*math.pi)
    peak=ll.max(1);dens=np.exp(ll-peak[:,None])
    shrink=.001+.05*float(prior_count)/len(y)
    def f(w):
        pdf=dens@w
        if (pdf<=0.).any():return np.inf,np.zeros_like(w)
        val=a@w-.5*w@pair@w+.25*np.mean(-peak-np.log(pdf))+shrink*np.sum((w-prior)**2)
        grad=a-pair@w-.25*np.mean(dens/pdf[:,None],axis=0)+2*shrink*(w-prior)
        return float(val),grad
    opt=minimize(f,prior,jac=True,method='SLSQP',bounds=[(1e-8,1.)]*len(s),
                 constraints={'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones_like(w)},
                 options={'ftol':1e-12,'maxiter':200})
    if not opt.success or not np.isfinite(opt.x).all() or (opt.x<=0).any() or abs(opt.x.sum()-1)>1e-7:
        raise ValueError("conditional reference fit failed")
    return opt.x/opt.x.sum()

def fit_regimes(y,regime,scale):
    y=np.asarray(y,dtype=np.float64);regime=np.asarray(regime);scale=np.asarray(scale,dtype=np.float64)
    if regime.shape!=y.shape or regime.dtype.kind not in "iu" or (regime<0).any() or (regime>2).any():
        raise ValueError("invalid reference regimes")
    pooled=fit_conditional_weights(y,scale)
    result=np.tile(pooled,(3,1))
    for g in range(3):
        ix=regime==g
        if ix.sum()>=128:
            result[g]=fit_conditional_weights(y[ix],scale[ix],pooled,prior_count=128.)
    return result

def blend_conditional(neural,weights,regime,scale,alpha):
    if not math.isfinite(alpha) or not 0.<=alpha<=.5:
        raise ValueError("reference mass must be in [0,.5]")
    lg,mu,sg=map(np.asarray,neural);regime=np.asarray(regime);scale=np.asarray(scale)
    weights=np.asarray(weights,dtype=np.float64)
    if weights.shape!=(3,len(WIDTHS)) or not np.isfinite(weights).all() or (weights<=0).any() or not np.allclose(weights.sum(1),1.,atol=1e-10):
        raise ValueError("invalid reference weights")
    if regime.shape!=lg.shape[:-1] or scale.shape!=regime.shape or regime.dtype.kind not in "iu" or (regime<0).any() or (regime>2).any() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("invalid conditional state")
    if alpha==0.:return lg.copy(),mu.copy(),sg.copy()
    ref=(np.log(weights[regime]),np.zeros((*regime.shape,len(WIDTHS))),scale[...,None]*np.array(WIDTHS))
    return D.union([(lg,mu,sg),ref],weights=[1.-alpha,alpha])
