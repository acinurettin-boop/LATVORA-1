"""Production-shaped daily SELF + previously fitted HAR counterpart forecast tests."""
from __future__ import annotations

import copy
from dataclasses import replace
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.special import logsumexp

from rmf import api
from rmf.artifact import load_artifact
from rmf.config import iso_to_ns
from rmf.har_reference import FEATURES, SCHEMA, checked_record, feature_matrix, record_digest
from rmf.har_ensemble_api import blended_model_id, predict_blended
from test_api import ASOF, world  # reuse the API's real synthetic daily SELF artifact


def _reference(artifact):
    mask = [False] * len(FEATURES)
    mask[0] = True
    rec = dict(
        schema=SCHEMA, parent_model_id=artifact.model_id,
        bar_seconds=86400, train_start_ns=iso_to_ns("2014-01-01T00:00:00+00:00"),
        train_end_ns=iso_to_ns(artifact.configs["split"]["train_end"]),
        feature_names=list(FEATURES),
        feature_mean=[0.] * len(FEATURES),
        feature_std=[1.] * len(FEATURES),
        feature_keep=mask,
        cells={"1":dict(weights=[0.6,0.4],sigmas=[.8,1.2],
                        intercept=0.,coef=[0.],n_train=200)})
    rec["digest"]=record_digest(rec)
    return checked_record(rec, parent_model_id=artifact.model_id)


def test_real_api_blend_and_derived_probabilities_and_stable_identity(world):
    root, store, truth, arts = world
    base_art = arts["self"]
    art=load_artifact(base_art)
    ref=_reference(art)
    sid=truth["sids"][:2]
    queries=[api.Query(1,1,threshold_bps=50),api.Query(1,1,confidence=.5)]
    original=api.predict(base_art,store,sid,None,asof=ASOF,queries=queries,device="cpu")
    blended=predict_blended(base_art,ref,store,sid,None,asof=ASOF,queries=queries,device="cpu")
    assert len(blended)==len(original)==4
    eid=blended_model_id(art.model_id,ref,.5)
    for index,(old,new) in enumerate(zip(original,blended)):
        assert old.status=="OK" and new.status=="OK"
        assert new.forecast.model_id==eid and new.forecast.model_id!=old.forecast.model_id
        assert new.forecast.forecast_id!=old.forecast.forecast_id
        assert new.forecast.forecast_key!=old.forecast.forecast_key
        assert new.forecast.selection_method=="self+har"
        assert len(new.forecast.weights)==len(old.forecast.weights)+2
        np.testing.assert_allclose(sum(new.forecast.weights),1.,atol=1e-14)
        np.testing.assert_allclose(new.forecast.weights[:len(old.forecast.weights)],
                                   .5*np.asarray(old.forecast.weights),atol=1e-14)
        new.forecast.validate()
        q=queries[index%2]
        assert new.numbers["interval"]["confidence"]==q.confidence
        assert new.numbers["threshold_bps"]==q.threshold_bps
        assert 0 < new.numbers["p_up"] < 1
        assert new.numbers["interval"]["lower_bps"]<new.numbers["interval"]["upper_bps"]
    # Same distribution with a changed confidence view retains forecast id/key.
    assert blended[0].forecast.forecast_id==blended[1].forecast.forecast_id
    assert blended[0].forecast.forecast_key==blended[1].forecast.forecast_key
    newagain=predict_blended(base_art,ref,store,sid,None,asof=ASOF,queries=queries,device="cpu")
    assert [p.forecast.weights for p in blended]==[p.forecast.weights for p in newagain]


def test_har_blend_retains_zero_probability_components(world, monkeypatch):
    _, store, truth, arts = world
    model = arts["self"]
    reference = _reference(load_artifact(model))
    qs = [api.Query(1, 1)]
    sids = truth["sids"][:1]
    original = api.predict(model, store, sids, None, asof=ASOF, queries=qs, device="cpu")[0]
    forecast = original.forecast
    assert forecast.pit_pool is None and forecast.status == "OK"
    masked = replace(forecast, weights=[0., 1., *([0.] * (len(forecast.weights) - 2))])
    monkeypatch.setattr(api, "predict", lambda *a, **kw: [replace(original, forecast=masked)])

    blended = predict_blended(model, reference, store, sids, None, asof=ASOF, queries=qs, device="cpu")[0]
    np.testing.assert_array_equal(blended.forecast.weights[:len(masked.weights)], .5 * np.asarray(masked.weights))


def test_reference_binding_time_and_supported_query_safety(world):
    root,store,truth,arts=world
    model=arts["self"]
    art=load_artifact(model)
    rec=_reference(art)
    sid=truth["sids"][:1]
    with pytest.raises(ValueError,match="another neural model"):
        changed=dict(rec,parent_model_id="different")
        changed["digest"]=record_digest(changed)
        predict_blended(model,changed,store,sid,None,asof=ASOF,queries=[api.Query(1,1)],device="cpu")
    with pytest.raises(ValueError,match="digest mismatch"):
        changed=dict(rec)
        changed["cells"]=copy.deepcopy(rec["cells"])
        changed["cells"]["1"]["sigmas"]=[.9,1.1]
        predict_blended(model,changed,store,sid,None,asof=ASOF,queries=[api.Query(1,1)],device="cpu")
    with pytest.raises(ValueError,match="training cut"):
        changed=dict(rec,train_end_ns=iso_to_ns("2020-01-01T00:00:00+00:00"))
        changed["digest"]=record_digest(changed)
        predict_blended(model,changed,store,sid,None,asof=ASOF,queries=[api.Query(1,1)],device="cpu")
    with pytest.raises(ValueError,match="not fitted"):
        predict_blended(model,rec,store,sid,None,asof=ASOF,queries=[api.Query(1,3)],device="cpu")
    with pytest.raises(ValueError,match="not fitted"):
        predict_blended(model,rec,store,sid,None,asof=ASOF,queries=[api.Query(0,1)],device="cpu")


def test_reference_feature_vector_identical_to_har_research_and_causal(world):
    root,store,truth,arts=world
    from rmf.features import FeatureConfig,prepare
    from rmf.sampler import PanelSpec,anchors
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from dense_diagnostic import ref_feature_matrix
    cfg=load_artifact(arts["self"]).configs
    prep=prepare(store,FeatureConfig(**cfg["feature"]))
    panel=PanelSpec("feat",truth["sids"][:2],[],86400.)
    items=anchors(prep,panel,iso_to_ns("2015-01-01T00:00:00+00:00"),
                  iso_to_ns(ASOF),stride=9,mode="target_close")
    assert items
    np.testing.assert_array_equal(feature_matrix(prep,items),ref_feature_matrix(prep,items,False))
    future=[(s,k,int(prep.streams[s].available[k])-1) for s,k,a in items[:1]]
    with pytest.raises(ValueError,match="unavailable"):
        feature_matrix(prep,future)

def test_horizon_mix_identity_is_canonical_and_scalar_legacy_unchanged(world):
    import hashlib
    import json
    _, _, _, arts = world
    art = load_artifact(arts["self"])
    rec = _reference(art)
    expected = hashlib.sha256(json.dumps(
        [art.model_id, rec["digest"], .5, "latvora-har-ensemble/v1"],
        separators=(",", ":")).encode("utf-8")).hexdigest()
    assert blended_model_id(art.model_id, rec, .5) == expected
    a = blended_model_id(art.model_id, rec, {5: .8, 1: .2})
    b = blended_model_id(art.model_id, rec, {"1": .2, "5": .8})
    assert a == b and a != expected
    assert a != blended_model_id(art.model_id, rec, {1: .3, 5: .8})
    for bad in ({}, {1: 0}, {1: 1}, {1: float("nan")},
                {True: .5}, {"01": .5}, {1: .2, "1": .5},
                {0: .2}, {1: False}, {1: "0.5"}):
        with pytest.raises(ValueError):
            blended_model_id(art.model_id, rec, bad)


def test_real_api_per_horizon_mixture_weights_and_identity(world):
    _, store, truth, arts = world
    model = arts["self"]
    art = load_artifact(model)
    rec = _reference(art)
    rec["cells"]["5"] = copy.deepcopy(rec["cells"]["1"])
    rec["digest"] = record_digest(rec)
    qs = [api.Query(1, 1), api.Query(1, 5)]
    targets = truth["sids"][:2]
    scalar = predict_blended(model, rec, store, targets, None,
                             asof=ASOF, queries=qs, device="cpu", har_weight=.5)
    per_h = predict_blended(model, rec, store, targets, None,
                            asof=ASOF, queries=qs, device="cpu",
                            har_weight={"5": .8, "1": .2})
    reversed_policy = predict_blended(model, rec, store, targets, None,
                                      asof=ASOF, queries=qs, device="cpu",
                                      har_weight={1: .2, 5: .8})
    original = api.predict(model, store, targets, None,
                           asof=ASOF, queries=qs, device="cpu")
    assert len(scalar) == len(per_h) == len(reversed_policy) == len(original) == 4
    for baseline, result, repeat, old in zip(scalar, per_h, reversed_policy, original):
        assert old.status == result.status
        assert result.forecast.model_id != baseline.forecast.model_id
        assert result.forecast.forecast_id != baseline.forecast.forecast_id
        assert result.forecast.forecast_id == repeat.forecast.forecast_id
        assert result.forecast.forecast_key == repeat.forecast.forecast_key
        if result.status != "OK":
            # The shared synthetic fixture supports h1 only; preserve h5 status.
            assert result.status == "UNSUPPORTED_SCOPE" and result.forecast.h == 5
            continue
        horizon = result.forecast.h
        har_w = {1: .2, 5: .8}[horizon]
        size = len(old.forecast.weights)
        np.testing.assert_allclose(
            result.forecast.weights[:size],
            (1 - har_w) * np.asarray(old.forecast.weights), atol=1e-14)
        np.testing.assert_allclose(sum(result.forecast.weights), 1, atol=1e-14)
        assert result.forecast.forecast_key != baseline.forecast.forecast_key
        result.forecast.validate()
    with pytest.raises(ValueError, match="missing horizon-specific"):
        predict_blended(model, rec, store, targets[:1], None,
                        asof=ASOF, queries=qs, device="cpu",
                        har_weight={1: .2})
