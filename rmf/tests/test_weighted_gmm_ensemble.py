"""Opt-in weighted native GMM members; default equal-weight predictions unchanged."""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import pytest

from rmf import dist as D
from rmf import evaluate as E
from test_evaluate import arts, world, _write  # noqa: F401 (pytest fixtures)


def _cdf(table, row, y):
    w=np.asarray(table.column("weights")[row].as_py(),dtype=np.float64)
    mu=np.asarray(table.column("loc")[row].as_py(),dtype=np.float64)
    sig=np.asarray(table.column("scale")[row].as_py(),dtype=np.float64)
    return float(D.gmm_cdf_np(np.log(w),mu,sig,np.array(y)))


def test_weighted_mixture_retains_all_native_components_and_proper_cdf(arts,world,tmp_path):
    _write(arts,world,["rel11"],tmp_path,name="member1")
    _write(arts,world,["rel23"],tmp_path,name="member2")
    default=_write(arts,world,["rel11","rel23"],tmp_path,name="default",
                   variant="ens",seed=-1)
    weighted=_write(arts,world,["rel11","rel23"],tmp_path,name="weighted",
                    variant="ens",seed=-1,member_weights=[9.,1.])
    swapped=_write(arts,world,["rel23","rel11"],tmp_path,name="swapped",
                    variant="ens",seed=-1,member_weights=[1.,9.])
    assert "member_weights" not in default
    assert weighted["model_id"]!=default["model_id"]
    assert weighted["model_id"].startswith("ensw:")
    assert weighted["model_id"]==swapped["model_id"]
    singles=[pq.read_table(tmp_path/f"member{x}.parquet") for x in (1,2)]
    t=pq.read_table(tmp_path/"weighted.parquet")
    td=pq.read_table(tmp_path/"default.parquet")
    ts=pq.read_table(tmp_path/"swapped.parquet")
    for field in ("weights","loc","scale","model_id","forecast_id"):
        assert t.column(field).to_pylist()==ts.column(field).to_pylist()
    pairs=sorted(zip(singles,(.9,.1)),key=lambda pair: pair[0].column("model_id")[0].as_py())
    singles=[p[0] for p in pairs]
    a,b=[p[1] for p in pairs]
    assert weighted["member_weights"]==pytest.approx([a,b])
    assert weighted["member_model_ids"]==[x.column("model_id")[0].as_py() for x in singles]
    assert t.num_rows==singles[0].num_rows
    for row in (0,7,t.num_rows-1):
        w0,w1=[np.asarray(s.column("weights")[row].as_py(),dtype=np.float64) for s in singles]
        w=np.asarray(t.column("weights")[row].as_py(),dtype=np.float64)
        wu=np.asarray(td.column("weights")[row].as_py(),dtype=np.float64)
        np.testing.assert_allclose(w,np.concatenate((w0*a,w1*b)),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(wu,np.concatenate((w0*.5,w1*.5)),rtol=1e-12,atol=1e-12)
        for field in ("loc","scale"):
            expected=singles[0].column(field)[row].as_py()+singles[1].column(field)[row].as_py()
            assert t.column(field)[row].as_py()==pytest.approx(expected,rel=1e-12)
        for y in (-.02,0.,.01,.15):
            c1,c2=(_cdf(tab,row,y) for tab in singles)
            assert _cdf(t,row,y)==pytest.approx(a*c1+b*c2,rel=1e-10)
        assert t.column("model_id")[row].as_py()==weighted["model_id"]


@pytest.mark.parametrize("bad",[[0,1],[-1,2],[float("nan"),1],[float("inf"),1],[],[1],[1,2,3]])
def test_invalid_weight_vectors_refused_before_data_read(arts,world,tmp_path,bad):
    with pytest.raises(E.EvaluationError,match="member_weights"):
        _write(arts,world,["rel11","rel23"],tmp_path,name="bad",member_weights=bad)
    assert not (tmp_path/"bad.parquet").exists()


def test_legacy_ensemble_identity_bitwise_same_if_weights_unset(arts,world,tmp_path):
    first=_write(arts,world,["rel11","rel23"],tmp_path,name="d0")
    second=_write(arts,world,["rel23","rel11"],tmp_path,name="d1")
    assert first["model_id"]==second["model_id"]
    for x in (pq.read_table(tmp_path/"d0.parquet"),pq.read_table(tmp_path/"d1.parquet")):
        assert x.column("model_id")[0].as_py().startswith("ens:")
    a=pq.read_table(tmp_path/"d0.parquet");b=pq.read_table(tmp_path/"d1.parquet")
    for col in ("weights","loc","scale","model_id","forecast_id"):
        assert a.column(col).to_pylist()==b.column(col).to_pylist()


def test_huge_finite_weights_normalise_without_overflow():
    # Two weights of 1e308 overflow their sum; they are scaled by the largest weight first (equal weights).
    np.testing.assert_array_equal(E._normalize_member_weights([1e308,1e308],[0,1],2),[.5,.5])
    np.testing.assert_array_equal(E._normalize_member_weights([1.,3.],[1,0],2),np.array([3.,1.])/4.)
