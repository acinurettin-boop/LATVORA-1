"""Compare bounded scale search with exhaustive scoring and unchanged refinement."""
import numpy as np
import pytest

from rmf import calibration as C


@pytest.mark.parametrize("loss", ["nll", "crps"])
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_chord_search_preserves_first_minimum_and_refinement(loss, seed, monkeypatch):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(192, 9))
    s = np.exp(rng.normal(size=m.shape))
    w = np.exp(rng.normal(size=m.shape))
    z = rng.normal(size=len(m))
    grid = np.unique(np.r_[np.geomspace(.5, 2., 61), 1.])
    f = C._scale_loss_fn(w, m, s, z, loss)
    ref = np.array([f(c) for c in grid])
    got = C._scale_grid_losses(f, grid, w, m, s, z, loss)
    used = np.isfinite(got)
    assert used.sum() < len(grid) // 2
    assert got.argmin() == ref.argmin()
    np.testing.assert_array_equal(got[used], ref[used])
    result = C._fit_scale(w, m, s, z, .5, 2., loss=loss)
    monkeypatch.setattr(C, "_scale_grid_losses", lambda f, grid, *args: np.array([f(c) for c in grid]))
    assert result == C._fit_scale(w, m, s, z, .5, 2., loss=loss)


@pytest.mark.parametrize("loss", ["nll", "crps"])
def test_scaled_normal_neighbours_and_near_ties(loss):
    grid = np.unique(np.r_[np.geomspace(np.exp(-.6), np.exp(.6), 61), 1.])
    s = np.ones((128, 1))
    target = 1. if loss == "nll" else np.sqrt(np.log(2.))
    for y in (target, np.nextafter(target, 0.), np.nextafter(target, np.inf)):
        z = np.full(len(s), y)
        f = C._scale_loss_fn(s, s*0, s, z, loss)
        result = C._scale_grid_losses(f, grid, s, s*0, s, z, loss)
        truth = np.array([f(c) for c in grid])
        assert result.argmin() == truth.argmin()
        near = np.abs(grid - 1.) <= 1e-14
        np.testing.assert_array_equal(result[near], truth[near])


@pytest.mark.parametrize("case", ["single", "wide", "masked", "tiny", "nonfinite"])
def test_unresolved_losses_and_unusual_arrays_keep_exhaustive_search(case):
    w = np.ones((128, 2))
    s = w.copy()
    if case == "single":
        s = s.astype(np.float32)
    elif case == "wide":
        s[:, 1] = 1e6
    elif case == "masked":
        w[:, 1] = 0.
    elif case == "tiny":
        s[:, 1] = 1e-8
    grid = np.unique(np.r_[np.geomspace(.5, 2., 61), 1.])
    z = np.ones(len(s))
    score = C._scale_loss_fn(w, w*0, s, z, "nll")

    def f(c):
        return np.inf if case == "nonfinite" and c == 2. else score(c)

    result = C._scale_grid_losses(f, grid, w, w*0, s, z, "nll")
    np.testing.assert_array_equal(result, [f(c) for c in grid])
