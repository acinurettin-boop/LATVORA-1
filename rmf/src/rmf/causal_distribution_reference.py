"""Low-capacity conditional distribution regression, research only.

Fixed zero-location Gaussian dictionary and causal volatility-state gates.
Learn simplex masses using an exact CRPS + log score objective, day-balanced
across the mature training archive. No neural inference is required.
"""
from __future__ import annotations
from operator import index
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from . import dist as D
from .adaptive_pool import DAY_NS
WIDTHS=np.array([.15,.35,.6,1.,1.6,2.8,5.],dtype=np.float64)
RIDGE=.004
STATES=3
FLOOR=1e-6

def gates(u):
    u=np.asarray(u,dtype=np.float64)
    if u.ndim!=1 or not np.isfinite(u).all() or (u<=0).any():raise ValueError("invalid causal scale")
    low=np.clip((1.-u)/.4,0,1)
    high=np.clip((u-1.)/.6,0,1)
    return np.column_stack((low,1-low-high,high))

def _arrays(y,u,asof,maturity,cutoff):
    y,u=np.asarray(y,float),np.asarray(u,float)
    a,b=np.asarray(asof),np.asarray(maturity)
    if y.ndim!=1 or not(y.shape==u.shape==a.shape==b.shape) or a.dtype.kind!="i" or b.dtype.kind!="i":raise ValueError("unaligned history")
    if np.any(a>=cutoff) or np.any(b<=a):raise ValueError("invalid chronological fit boundary")
    ix=b<cutoff
    if not np.isfinite(y[ix]).all():raise ValueError("invalid mature target")
    return y[ix],u[ix],a[ix]

def objective(y,u,asof):
    g=gates(u);k=len(WIDTHS)
    days,inv,counts=np.unique(asof//DAY_NS,return_inverse=True,return_counts=True)
    q=1./(len(days)*counts[inv])
    widths=u[:,None]*WIDTHS
    a=D._A_np(y[:,None],widths)
    b=D._A_np(np.zeros((k,k)),np.hypot(WIDTHS[:,None],WIDTHS[None,:]))
    lp=-.5*(y[:,None]/widths)**2-np.log(widths)-.5*np.log(2*np.pi)
    m=lp.max(1);dens=np.exp(lp-m[:,None])
    if not all(np.isfinite(x).all() for x in (a,b,m,dens)):raise ValueError("unrepresentable score")
    prior=np.full((STATES,k),1./k)
    def f(x):
        w=x.reshape(STATES,k);p=g@w
        density=(p*dens).sum(1)
        if (density<=0).any():return 1e100,np.zeros_like(x)
        bp=(p@b)*u[:,None]
        row=(p*a).sum(1)-.5*(p*bp).sum(1)+.25*(-m-np.log(density))
        diff=w-prior;center=w.mean(0);contrast=w-center
        val=q@row+RIDGE*(np.sum(diff**2)+np.sum(contrast**2))
        grad=g.T@((a-bp-.25*dens/density[:,None])*q[:,None])+2*RIDGE*(diff+contrast)
        return float(val),grad.ravel()
    return f

def fit(y,u,asof,maturity,cutoff):
    if isinstance(cutoff, (bool, np.bool_)):
        raise ValueError("invalid chronological fit boundary")
    try:
        cutoff = index(cutoff)
    except TypeError as exc:
        raise ValueError("invalid chronological fit boundary") from exc
    y,u,t=_arrays(y,u,asof,maturity,cutoff)
    days=len(np.unique(t//DAY_NS))
    if len(y)<128 or days<40:raise ValueError("insufficient mature history")
    k=len(WIDTHS);f=objective(y,u,t)
    init=np.full((STATES,k),1./k);j=np.zeros((STATES,STATES*k))
    for i in range(STATES):j[i,i*k:(i+1)*k]=1
    opt=minimize(f,init.ravel(),jac=True,method="SLSQP",bounds=[(FLOOR,1.)]*(STATES*k),constraints={"type":"eq","fun":lambda x:j@x-1,"jac":lambda x:j},options={"ftol":1e-12,"maxiter":160})
    w=opt.x.reshape(STATES,k)
    if not np.isfinite(w).all() or (w<FLOOR-1e-10).any() or not np.allclose(w.sum(1),1.,atol=1e-9,rtol=0):raise ValueError("infeasible fit")
    # Reproject on the floor-constrained simplex, then certify the actual solution.
    w=np.maximum(w-FLOOR,0);w=w/w.sum(1,keepdims=True)*(1-k*FLOOR)+FLOOR
    val,grad=f(w.ravel());grad=grad.reshape(w.shape)
    vertex=np.full_like(w,FLOOR);vertex[np.arange(STATES),np.argmin(grad,axis=1)]+=1-k*FLOOR
    gap=float(np.sum(grad*(w-vertex)))
    if not np.isfinite(val) or not -1e-10<=gap<=2e-5:raise ValueError("optimizer certificate failed")
    return w,{"rows":len(y),"days":days,"objective":val,"gap":max(gap,0.),"optimizer_success":bool(opt.success),"fit_end_ns":cutoff}

def predict(w,u,*,p_up=None):
    w=np.asarray(w,float);u=np.asarray(u,float)
    if w.shape!=(STATES,len(WIDTHS)) or not np.isfinite(w).all() or (w<FLOOR-1e-12).any() or not np.allclose(w.sum(1),1.,rtol=0,atol=1e-12):raise ValueError("invalid fitted simplex")
    mass=gates(u)@w;sig=u[:,None]*WIDTHS
    if p_up is None:loc=np.zeros_like(sig)
    else:
        p=np.asarray(p_up,float)
        if p.shape!=u.shape or not np.isfinite(p).all() or (p<=0).any() or (p>=1).any():raise ValueError("unrepresentable direction probability")
        # Each reference component has exactly the same positive probability.
        loc=sig*ndtri(p)[:,None]
    return np.log(mass),loc,sig
