import math
import numpy as np
import pytest
from rmf import calibration as C
from rmf.chronological_spread import forward_spread_per_dh


def example():
    times = np.repeat(np.arange(30,dtype=np.int64),2)
    labels = np.where(times<10,4.,np.where(times<20,.4,2.))
    n=len(labels)
    return dict(asof=times,d=np.zeros(n,int),h=np.ones(n,int),w=np.ones((n,1)),mu=np.zeros((n,1)),
                sigma=np.ones((n,1)),z=labels,label_avail=times+1)


def test_each_fit_uses_only_strictly_matured_labels(monkeypatch):
    rows=example()
    # Outcomes with an early issue time but a late revision, including a boundary tie.
    rows["label_avail"][:4]=[10,10,20,np.iinfo(np.int64).max]
    rows["z"]+=np.arange(len(rows["z"]))*1e-5
    fits=[]
    def observe(w,mu,sigma,z,lo,hi,loss):
        fits.append(z.copy())
        return 1.4,0.,0.
    monkeypatch.setattr(C,"_fit_scale",observe)
    raw=C._mean_crps(rows["w"],rows["mu"],rows["sigma"],rows["z"],1.)
    score=forward_spread_per_dh(rows,{(0,1):raw.mean()},None,(0,30))
    assert len(fits)==2
    for i,boundary in enumerate((10,20)):
        idx=(rows["asof"]<boundary)&(rows["label_avail"]<boundary)
        np.testing.assert_array_equal(fits[i],rows["z"][idx])
    scale=np.where(rows["asof"]<10,1.,1.4)[:,None]
    expected=C._mean_crps(rows["w"],rows["mu"],rows["sigma"]*scale,rows["z"],1.).mean()
    assert score[0,1]==pytest.approx(expected,abs=1e-12)


def test_unavailable_outcomes_and_invalid_raw_stay_explicit():
    rows=example()
    rows["label_avail"][:]=np.iinfo(np.int64).max
    before={(0,1):.7654,(0,21):float("nan")}
    after=forward_spread_per_dh(rows,before,None,(0,30))
    assert after[0,1]==before[0,1] and math.isnan(after[0,21])
    assert forward_spread_per_dh({}, {(0,1):.5}, None,(0,30))=={(0,1):.5}


def test_raw_selection_keeps_legacy_training_artifact_identity():
    from rmf.config import config_hash, load_config
    from rmf.trainer import artifact_train_section
    cfg = load_config()
    identity = config_hash(cfg)
    legacy = artifact_train_section(cfg["train"])
    assert "selection_spread" not in legacy
    del cfg["train"]["selection_spread"]
    assert config_hash(cfg) == identity and artifact_train_section(cfg["train"]) == legacy
