"""Research-only past-fitted scale mixture for a convex neural forecast blend."""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize
from . import dist as D

WIDTHS = (.05,.15,.35,.7,1.,1.6,2.8,5.,10.)

def fit_reference_shape(y, widths=WIDTHS):
    """Fit normalized zero-location GMM weights with a proper-score objective.

    The component dictionary and the NLL/CRPS balance are fixed in advance.
    Widths describe protocol-standardized returns, not prices or extra samples.
    No random noise, target clipping, or holdout labels enter this optimizer.
    """
    y=np.asarray(y,dtype=np.float64)
    s=np.asarray(widths,dtype=np.float64)
    if y.ndim!=1 or not y.size or not np.isfinite(y).all():
        raise ValueError("reference fit requires finite one-dimensional mature targets")
    if s.ndim!=1 or len(s)<2 or not np.isfinite(s).all() or (s<=0).any():
        raise ValueError("reference widths must be finite and positive")
    # CRPS is a convex quadratic in the component masses.
    a=D._A_np(y[:,None],s[None,:]).mean(0)
    pair=D._A_np(np.zeros((len(s),len(s))),np.hypot(s[:,None],s[None,:]))
    ll=-.5*(y[:,None]/s[None,:])**2-np.log(s)-.5*math.log(2*math.pi)
    peak=ll.max(1)
    dens=np.exp(ll-peak[:,None])
    if not np.isfinite(dens).all():raise ValueError("reference density unresolved")
    prior=np.full(len(s),1./len(s))
    # Small deterministic L2 penalty on simplex weights only; reported
    # out-of-sample metrics use the unmodified proper scores.
    def f(w):
        pdf=dens@w
        if (pdf<=0.).any():return np.inf,np.zeros_like(w)
        value=a@w-.5*w@pair@w + .25*np.mean(-peak-np.log(pdf)) + .001*np.sum((w-prior)**2)
        grad=a-pair@w-.25*np.mean(dens/pdf[:,None],axis=0)+.002*(w-prior)
        return float(value),grad
    opt=minimize(f,prior,jac=True,method="SLSQP",bounds=[(1e-8,1.)]*len(s),
                 constraints={"type":"eq","fun":lambda w:w.sum()-1.,"jac":lambda w:np.ones_like(w)},
                 options={"ftol":1e-12,"maxiter":200})
    if not opt.success or not np.isfinite(opt.x).all() or (opt.x<=0).any() or abs(opt.x.sum()-1)>1e-7:
        raise ValueError("reference shape optimizer failed")
    w=opt.x/opt.x.sum()
    return w,s.copy()

def blend_reference(neural, reference, weight):
    """Keep every neural component; add the past-fitted reference as a law.

    Reference masses may be zero, as may structural neural weights. Use the
    same mixture union as seed ensembles. No moment or quantile averaging.
    """
    if not math.isfinite(weight) or not 0.<=weight<=.5:
        raise ValueError("reference weight must be in [0,.5]")
    lg,mu,sig=map(lambda a:np.asarray(a,dtype=np.float64),neural)
    w,s=map(lambda a:np.asarray(a,dtype=np.float64),reference)
    if lg.shape!=mu.shape or lg.shape!=sig.shape or lg.ndim<1:
        raise ValueError("neural mixture shape")
    if w.shape!=s.shape or w.ndim!=1 or (w<0).any() or not (w>0).any() or not np.isfinite(w).all() or (s<=0).any() or not np.isfinite(s).all():
        raise ValueError("invalid reference")
    if weight==0.:return lg.copy(),mu.copy(),sig.copy()
    sh=(*lg.shape[:-1],len(w))
    ref=(np.broadcast_to(D._np_log_weights(w),sh),np.zeros(sh),np.broadcast_to(s,sh))
    return D.union([(lg,mu,sig),ref],weights=[1.-weight,weight])
