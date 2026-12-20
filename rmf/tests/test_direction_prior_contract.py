"""Independent regression oracles for the closed-form direction terms."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import trainer
from rmf.labels import LabelConfig, label
from rmf.models.dir_extras import LAG_H, ReturnDrift, SIGN_TO_Z, fit_lag_prior, lag_features
from rmf.xs import XS_STATS, xs_reference
from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store  # noqa: F401


def _tiny(n):
    t = np.arange(n, dtype=np.int64) * 10**9
    ps = SimpleNamespace(X=np.ones((n, 1)), obs=np.ones(n, bool), vol=np.ones(n),
                         available=t.copy(), close_time=t.copy(), bar_seconds=1.,
                         logc=np.arange(n, dtype=float))
    return SimpleNamespace(streams={"s": ps})


def test_validation_length_cannot_change_ridge_fit():
    # Identical 29 training bars; only the second input has a validation bar.
    short, long = (_tiny(n) for n in (29, 30))
    np.testing.assert_array_equal(fit_lag_prior(short, ["s"], 0, 29*10**9),
                                  fit_lag_prior(long, ["s"], 0, 29*10**9))


def test_backfilled_bars_cannot_be_their_own_forecasts():
    prep = _tiny(45)
    ps = prep.streams["s"]
    ps.available[:] = ps.available[-1]
    # At this publication instant every label is known. Only the last
    # anchor is visible and it has no possible exit.
    assert not np.any(fit_lag_prior(prep, ["s"], 0, 50*10**9))


def test_every_horizon_and_delay_matches_scalar_labels_with_gaps():
    prep = _tiny(700)
    ps = prep.streams["s"]
    rng = np.random.default_rng(23)
    ps.X[:, 0] = rng.normal(size=700)
    ps.logc = np.cumsum(rng.normal(size=700))
    ps.close_time[320:] += 90 * 10**9
    ps.available[:] = ps.close_time
    ps.available[50:54] = ps.available[54]
    ps.obs[::13] = False
    end = int(ps.available[640])
    cfg = LabelConfig(1.05, 0.)
    actual = fit_lag_prior(prep, ["s"], 0, end, lookback=12, label_cfg=cfg)
    x = torch.as_tensor(ps.X[:, 0]).unfold(0, 12, 1)
    mask = torch.as_tensor(ps.obs).unfold(0, 12, 1)
    features = lag_features(x, mask).numpy()
    for d in (0, 1):
        for g, h in enumerate(LAG_H):
            rows, signs = [], []
            for k in range(23, 640):
                if not ps.obs[k] or ps.available[k] == ps.available[k+1]:
                    continue
                y, valid, _ = label(ps, k, d, h, cfg, exit_before_ns=end)
                if valid and ps.obs[k+d+h]:
                    rows.append(k-11)
                    signs.append(np.sign(y))
            f = features[rows]
            gram = f.T @ f
            ridge = 200. + .02 * np.trace(gram) / 3
            expected = SIGN_TO_Z * np.linalg.solve(gram + ridge*np.eye(3), f.T @ signs)
            np.testing.assert_allclose(actual[d, g], np.clip(expected, -.3, .3), atol=1e-12)


def _run(tmp_path, v2_store, **kw):
    cfg = _train_cfg(mode="relational", epochs=1, net__rel_stats=list(XS_STATS)+["ret"],
                     net__dir_lag_prior=True, net__dir_xs_reversal=True, **kw)
    return trainer.prepare_run(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=v2_store[0])


def _reference(r, lag):
    # Scalar labels, actual torch window features and the reference peer
    # implementation, independent from the vectorized training fit.
    items, windows, signs = [], [], []
    for sid in r.panel.target_streams:
        ps = r.prep.streams[sid]
        for k, t in enumerate(ps.available[:-1]):
            if not r.train_start <= t < r.train_end or t == ps.available[k+1]:
                continue
            if not ps.obs[k] or not ps.vol[k] > 0 or (lag and k < 23):
                continue
            y, valid, _ = label(ps, k, 0, 1, r.lcfg, exit_before_ns=r.train_end)
            if not valid or not ps.obs[k+1]:
                continue
            items.append((sid, k, int(t)))
            start = max(0, k+1-r.dcfg.lookback)
            w = np.where(ps.obs[start:k+1], ps.X[start:k+1, 0], 0.)
            windows.append(np.pad(w, (r.dcfg.lookback-len(w), 0)))
            signs.append(np.sign(y))
    x = torch.tensor(np.array(windows), dtype=torch.float64)
    if lag:
        f = lag_features(x, torch.ones_like(x, dtype=torch.bool)).numpy()
    else:
        peers = r.dcfg.xs_peer_universe if r.dcfg.xs_target_peers_only else r.panel.context_streams
        ret, _ = xs_reference(r.prep, items, stats=("ret",), context_sids=peers,
                              rel_min_peers=r.dcfg.xs_min_peers, rel_fresh_bars=r.dcfg.xs_fresh_bars)
        f = np.tanh(np.column_stack([x[:, -1], ret[:, 0]]))
    gram = f.T @ f
    dim = gram.shape[0]
    penalty = 200. + .02 * np.trace(gram) / dim
    return np.clip(SIGN_TO_Z * np.linalg.solve(gram + penalty*np.eye(dim), f.T @ signs), -.3, .3)


@pytest.mark.parametrize("minimum", [1, 10])
def test_xs_ridge_obeys_served_market_and_minimum(tmp_path, v2_store, minimum):
    r = _run(tmp_path, v2_store, net__rel_min_peers=minimum)
    trainer.prepare_fit(r)
    actual = r.net.xs_reversal.coef[0, 0].numpy()
    np.testing.assert_allclose(actual, _reference(r, False), atol=1.e-8)
    if minimum == 10:
        # Four total streams cannot provide ten peers.
        assert not torch.count_nonzero(r.net.xs_reversal.coef[..., 1])


@pytest.mark.parametrize("lookback", [8, 12, 16, 24])
def test_ridge_features_do_not_extend_before_the_model_window(tmp_path, v2_store, lookback):
    r = _run(tmp_path, v2_store, data__lookback=lookback, data__min_observed=1)
    trainer.prepare_fit(r)
    np.testing.assert_allclose(r.net.lag_prior.coef[0, 0].numpy(), _reference(r, True), atol=1.e-8)


def test_priors_do_not_fit_labels_outside_the_configured_span(tmp_path, v2_store):
    r = _run(tmp_path, v2_store, label__max_span_factor=.99)
    # Keep the regular anchors for the rest of the training infrastructure.
    trainer.prepare_fit(r)
    for prior in (r.net.lag_prior, r.net.xs_reversal):
        assert not torch.count_nonzero(prior.coef[:, 0])


def test_zero_parent_prior_is_not_a_request_to_refit(tmp_path, v2_store):
    first = _run(tmp_path/"parent", v2_store)
    trainer.prepare_fit(first)
    tensors = first.net.state_dict()
    for name in ("lag_prior.coef", "xs_reversal.coef"):
        tensors[name].zero_()
    warm = _run(tmp_path/"child", v2_store)
    trainer.prepare_fit(warm, init_tensors=tensors)
    for key in ("lag_prior.coef", "xs_reversal.coef"):
        assert torch.equal(warm.net.state_dict()[key], tensors[key])


def test_return_drift_rechecks_loaded_reference():
    drift = ReturnDrift()
    ones = torch.ones(3)
    drift(ones, ones, ones)
    assert drift.ref.item() == 1
    drift.load_state_dict(ReturnDrift().state_dict())
    drift(2 * ones, ones, ones)
    assert drift.ref.item() == 2
    drift.load_state_dict({"ref": torch.tensor(3.)}, strict=False)
    drift(4 * ones, ones, ones)
    assert drift.ref.item() == 3


def test_resume_uses_and_reports_exact_checkpoint_priors(tmp_path, v2_store, monkeypatch):
    from rmf.models import dir_extras

    cfg = _train_cfg(mode="relational", epochs=2, net__rel_stats=list(XS_STATS)+["ret"],
                     net__dir_lag_prior=True, net__dir_xs_reversal=True, net__rel_min_peers=1)
    kwargs = dict(device="cpu", weights=WEIGHTS, store=v2_store[0])
    full = trainer.train(cfg, tmp_path/"full", **kwargs)
    part = trainer.train(cfg, tmp_path/"res", hooks={"stop_after_epoch": 1}, **kwargs)
    assert part["interrupted"]

    def forbidden(*args, **kwargs):
        pytest.fail("resume must not refit any direction prior")

    monkeypatch.setattr(dir_extras, "fit_lag_prior", forbidden)
    monkeypatch.setattr(dir_extras, "fit_xs_reversal", forbidden)
    resumed = trainer.train(cfg, tmp_path/"res", resume=True, **kwargs)
    assert resumed["model_id"] == full["model_id"]
    for key in ("dir_lag_prior_coef", "dir_xs_reversal_coef"):
        assert resumed["anchors"][key] == full["anchors"][key]


def test_prior_history_all_fits_bars_before_train_start(tmp_path, v2_store, monkeypatch):
    """net.dir_lag_prior_history="all" moves only the fit start (to every causal bar); "train" keeps train_start."""
    from rmf.models import dir_extras
    seen = {}
    for name in ("fit_lag_prior", "fit_xs_reversal"):
        real = getattr(dir_extras, name)
        def spy(*a, _real=real, _name=name, **k):
            seen[_name] = a[2] if _name == "fit_lag_prior" else a[4]
            return _real(*a, **k)
        monkeypatch.setattr(dir_extras, name, spy)
    base = _run(tmp_path/"train", v2_store)
    trainer.prepare_fit(base)
    assert seen == {"fit_lag_prior": base.train_start, "fit_xs_reversal": base.train_start}
    wide = _run(tmp_path/"all", v2_store, net__dir_lag_prior_history="all")
    trainer.prepare_fit(wide)
    assert seen == {"fit_lag_prior": np.iinfo(np.int64).min, "fit_xs_reversal": np.iinfo(np.int64).min}
    from rmf.config import config_hash
    assert config_hash(base.cfg) == config_hash(_run(tmp_path/"t2", v2_store,
                                                     net__dir_lag_prior_history="train").cfg)
