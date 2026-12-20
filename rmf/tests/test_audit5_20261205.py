"""Fifth audit batch: regime head / cohort fusion / spline quantile layer / external branch wired into Net
and the trainer (w_sqf, w_mae path labels), ExternalFeed on synthetic files, HPO journal storage, config v3 view and
layer-2 helpers (fine keys, relational context frames, recalibrator flow)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)


def test_net_modules_and_external_feed_train(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.external_signals import feed_from_config
    from rmf.models import regime_head as RH
    store, _ = v2_store
    ext = tmp_path / "ext" / "perp"
    ext.mkdir(parents=True)
    for sid in store.streams:
        a = store.data(sid).available
        ts = np.linspace(int(a.min()), int(a.max()), 200).astype(np.int64)
        pd.DataFrame({"available_ts": ts, "funding": np.sin(np.arange(200) / 7) * 1e-4}).to_parquet(
            ext / (str(sid).replace("/", "_").replace(":", "_") + ".parquet"))
    calls = {"r": 0, "s": 0, "e": 0}          # cohort fusion reads peers: REL only (test_audit6_20261206)
    for cls, k in ((RH.RegimeHead, "r"), (RH.SplineQuantileLayer, "s"), (RH.ExternalBranch, "e")):
        f = cls.forward
        monkeypatch.setattr(cls, "forward", lambda self, *a, _f=f, _k=k, **kw: (calls.__setitem__(_k, calls[_k] + 1),
                                                                                 _f(self, *a, **kw))[1])
    cfg = _train_cfg(mode="self", epochs=1, net__regime_head=True, net__cohort_fusion=True, net__sqf_knots=9,
                     net__external_families=["perp"], train__external_dir=str(tmp_path / "ext"), train__w_sqf=0.5,
                     train__w_mae=0.1)
    rep = trainer.train(cfg, tmp_path / "x", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"]) and all(v > 0 for v in calls.values())
    feed = feed_from_config(cfg)
    sid = store.streams[0]
    f = feed.features([sid, sid], [int(store.data(sid).available.max())] * 2)
    assert f.shape == (2, 21) and f[0, 7] == 1.0 and f[0, 0] != 0.0 and f[0, 10] == 0.0  # funding: value + mask; basis masked


def test_hpo_journal_and_config_v3():
    from rmf import config as C
    from rmf.config_v3 import GROUPS, group_of, migrate_v1_to_v3, to_v1
    assert "journal" in C.SCHEMA["hpo.storage"].enum
    d = C.load_defaults()
    v = migrate_v1_to_v3(d, drop_inert=True)
    assert to_v1(v) == d and to_v1(migrate_v1_to_v3(d)) == d and set(GROUPS) < set(v)
    assert group_of("net.rel_hidden") == "CrossSectionSpec" and group_of("net.mixture_k") == "DistributionHeadSpec"
    v["EncoderSpec"]["net.rel"] = True
    with pytest.raises(ValueError):
        to_v1(v)


