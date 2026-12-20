"""The statistical prefix budget is not the serving readiness threshold."""
import copy
import math
import numpy as np
import pytest
from rmf.bars_contract import recommended_training_context_bars, minimum_history_for_config
from rmf.config import load_defaults
from rmf.features import _vol_series

@pytest.mark.parametrize("bar,expected", [(60,1440),(300,480),(900,480),(3600,480),(86400,480)])
def test_prefix_budget_across_resolutions(bar,expected):
    cfg=load_defaults()
    cfg["feature"].update(vol_halflife_bars=20,vol_fast_halflife=5,vol_slow_halflife=60)
    cfg["data"].update(lookback=64,context_lookback=64,pair_window=128)
    assert recommended_training_context_bars(cfg,bar)==expected
    assert minimum_history_for_config(cfg)["predict_bars"]<expected

def test_longer_windows_and_half_lives_are_honored():
    cfg=load_defaults()
    cfg["feature"]["vol_slow_halflife"]=250.
    assert recommended_training_context_bars(cfg,60)==2000
    cfg["data"]["pair_window"]=3000
    assert recommended_training_context_bars(cfg,60)==3000
    for b in (0.,float("nan"),float("inf"),-60.):
        with pytest.raises(ValueError):recommended_training_context_bars(cfg,b)

def test_truncated_quiet_prefix_creates_artificial_extreme_standardization():
    # A genuine price move before a long quiet interval is known at issue time,
    # but deleting that history makes the same later return look 1,000x larger.
    r=np.zeros(1440+10,dtype=float)
    r[0]=np.nan
    r[1400]=.01
    anchor=1439
    full=_vol_series(r[:anchor+1],20.,1e-6)[-1]
    short_r=r[anchor-31:anchor+1].copy();short_r[0]=np.nan
    short=_vol_series(short_r,20.,1e-6)[-1]
    assert short==1e-6 and full>100*short
    # Future changes cannot alter the scale available at the anchor.
    r[anchor+1:]=100.
    assert _vol_series(r,20.,1e-6)[anchor]==full
    assert .01/short>100*.01/full
