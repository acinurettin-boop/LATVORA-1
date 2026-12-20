"""Causal positive slot-variance contracts, all native horizons."""
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest
from rmf import features as F
from rmf.config import load_config
from rmf.features import FeatureConfig
from rmf.state import _Stream

GRIDS=[(60,60),(300,72),(900,96),(3600,24),(86400,21)]

@pytest.mark.parametrize("sec", [60, 300, 900, 3600, 86400])
def test_seasonal_queries_keep_calendar_phase_past_int64_timestamp_end(sec):
    layout = "hour_of_week" if sec >= 3600 else "time_of_day"
    period = (7 if sec >= 3600 else 1) * 86_400_000_000_000
    bar = sec * 10**9
    anchor = int(np.iinfo(np.int64).max) - bar // 2
    # A stored observation one calendar cycle before the nominal future
    # close has the correct slot, even when that future close exceeds int64.
    times = np.array([anchor + bar - period, anchor], dtype=np.int64)
    state = np.array([[2., 1.], [3., 1.]])
    d, h = np.array([0]), np.array([1])
    vector = F.slot_season_log_g(state, times, sec, np.array([1]), d, h, layout=layout)[0]
    scalar = F.slot_season_log_g_at_bar(state, times, sec, 1, d, h, layout=layout)
    np.testing.assert_allclose(vector, [math.log(2.)], rtol=0., atol=1e-15)
    np.testing.assert_array_equal(scalar, vector)


def test_long_seasonal_grid_matches_arbitrary_precision_calendar():
    period = 7 * 86_400_000_000_000
    hour = 3_600_000_000_000
    close = np.array([-period + 1, np.iinfo(np.int64).max], dtype=np.int64)
    steps = np.array([period - 1, period - 2], dtype=np.int64)
    delay, horizon = np.array([0]), np.array([16_000])
    expected = [[((int(t) + i * int(s)) // hour + F.SLOT_WEEK_SHIFT_HOURS) % 168
                 for i in range(1, 16_001)] for t, s in zip(close, steps, strict=True)]
    np.testing.assert_array_equal(F.future_slots(close, delay, horizon, 3600, step_ns=steps), expected)


@pytest.mark.parametrize("sec,hmax",GRIDS)
def test_delayed_slot_windows_retain_positive_quiet_variance(sec,hmax):
    # A strong slot at t+1 followed by very quiet, but nonzero, slots.
    # Every slot is an already-known historical level, not a future return.
    d=np.repeat([0,1],hmax);h=np.tile(np.arange(1,hmax+1),2)
    W=int((d+h).max())
    lv=np.full(W,1e-12);lv[0]=1.
    m2=.5
    expected=np.array([.5*math.log(np.mean(lv[a:a+b]**2/m2)) for a,b in zip(d,h)])
    layout="hour_of_week" if sec==86400 else "auto"
    nslots=F.slot_layout(sec,layout)[1]
    ct=(np.arange(nslots+1,dtype=np.int64)+1)*sec*10**9+1700000000000000000
    k=nslots
    # Use a lookup of the levels known at the anchor. For a repeating slot,
    # ensure both the stored history and future query use the same value.
    slots=F.slot_of(ct[k]+np.arange(1,W+1,dtype=np.int64)*sec*10**9,sec,layout)
    levels=np.full(nslots,1e-12);levels[slots[0]]=1.
    lv=levels[slots]
    expected=np.array([.5*math.log(np.mean(lv[a:a+b]**2/m2)) for a,b in zip(d,h)])
    state=np.column_stack([levels[F.slot_of(ct,sec,layout)],np.full(len(ct),m2)])
    got=F.slot_season_log_g(state,ct,sec,np.array([k]),d,h,layout=layout)[0]
    single=F.slot_season_log_g_at_bar(state,ct,sec,k,d,h,layout=layout)
    np.testing.assert_allclose(got,expected,rtol=0,atol=2e-11)
    np.testing.assert_array_equal(got,single)
    assert got[hmax]>-30  # the delayed single quiet slot is not an exact zero
    if sec==86400:
        np.testing.assert_array_equal(F.slot_season_log_g(state,ct,sec,np.array([k]),d,h),0.)

def test_slot_state_after_shock_retains_small_positive_levels():
    sec=43200
    t=np.arange(204,dtype=np.int64)*sec*10**9
    f=np.zeros(len(t));f[1]=1.;f[2::2]=1e-12
    obs=np.ones(len(t),bool)
    out=F.slot_state_series(f,obs,t,sec,1.,"time_of_day")
    # Independent causal reduction from the latest per-slot levels.
    latest={}
    for k,(s,e) in enumerate(zip(F.slot_of(t,sec,"time_of_day"),out[:,0])):
        if np.isfinite(e):latest[int(s)]=float(e)
        if latest:
            expected=math.fsum(x*x for x in latest.values())/len(latest)
            assert out[k,1]==pytest.approx(expected,rel=2e-15,abs=0.)
    # An old, now-decayed shock must not swamp the surviving quiet level.
    assert out[-1,1]==pytest.approx(.5e-24,rel=1e-12)

def test_slot_state_is_identical_across_batch_chunking_and_future_changes():
    sec=43200
    t=np.arange(204,dtype=np.int64)*sec*10**9
    f=np.zeros(len(t));f[1]=1.;f[2::2]=1e-12
    obs=np.ones(len(t),bool)
    cfg=replace(FeatureConfig.from_config(load_config()),slot_season=True,slot_layout="time_of_day",slot_halflife_days=1.)
    full=F.slot_state_series(f,obs,t,sec,1.,"time_of_day")
    s=_Stream("S","S",sec,cfg,tail=256)
    pieces=[]
    for a,b in zip([0,11,52,151],[11,52,151,len(t)]):
        off=int(a>0)
        out,_=s._slot_rows(cfg,f[a:b],obs[a:b],t[a:b],t[a-off:b],off)
        pieces.append(out)
        s.n=b
    np.testing.assert_array_equal(np.concatenate(pieces),full)
    f2=f.copy();f2[152:]=10.
    np.testing.assert_array_equal(F.slot_state_series(f2,obs,t,sec,1.,"time_of_day")[:152],full[:152])

@pytest.mark.parametrize("nslots",[4096,4097,86400])
def test_vectorized_slot_tree_matches_independent_online_tree(nslots):
    rng=np.random.default_rng(123)
    n=4096
    slot=rng.integers(0,nslots,n,dtype=np.int64)
    levels=np.exp(rng.uniform(-300.,300.,n))
    contrib=rng.random(n)>.2
    initial=np.exp(rng.uniform(-300.,300.,nslots))
    initial[rng.random(nslots)>.05]=np.nan
    width=1<<(nslots-1).bit_length()
    tree=[0.]*(2*width)
    for i,x in enumerate(initial):
        if np.isfinite(x):tree[width+i]=float(x*x)
    for i in range(width-1,0,-1):tree[i]=tree[2*i]+tree[2*i+1]
    expected=np.empty(n)
    for i in range(n):
        if contrib[i]:
            j=width+int(slot[i])
            tree[j]=float(levels[i]*levels[i])
            while j>1:
                j//=2
                tree[j]=tree[2*j]+tree[2*j+1]
        expected[i]=tree[1]
    got=F.slot_square_series(slot,levels,contrib,nslots,initial)
    np.testing.assert_array_equal(got,expected)
    # Restarting at any boundary must retain exactly the same state.
    cut=1777
    init2=initial.copy()
    for i in range(cut):
        if contrib[i]:init2[slot[i]]=levels[i]
    np.testing.assert_array_equal(F.slot_square_series(slot[cut:],levels[cut:],contrib[cut:],nslots,init2),expected[cut:])
