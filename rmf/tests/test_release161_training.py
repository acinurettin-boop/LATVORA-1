"""Synthetic CPU checks of the release training path."""

import numpy as np
import pytest
import torch

from rmf import trainer
from rmf.artifact import load_artifact
from test_trainer_options import WEIGHTS, release_cfg, store  # noqa: F401 (synthetic Store fixture)


def test_joint_xs_ridge_changes_the_actual_training_gradient(store, tmp_path):
    """Check the exact ridge gradient in the optimizer step on a tiny synthetic panel."""
    initial_loading = 0.2
    coefficient = 0.25

    def fit(name, **train_options):
        cfg = release_cfg(
            epochs=1, net__head_shape="hybrid", net__mode="relational",
            net__rel="xs", net__rel_stats=["z2"], net__rel_min_peers=1,
            data__xs_stats=True, data__batch=128, train__row_stride=32, train__dedupe_bars=False,
            train__selection_max_rows=24, train__ema_decay=0.0, train__rel_stage="joint",
            train__grad_clip=1e6, **train_options,
        )
        run = None
        gradients = []

        def fit_start(training_run):
            nonlocal run
            run = training_run
            with torch.no_grad():
                run.net.xs.B[1:].fill_(initial_loading)

        def step_end(_step):
            gradients.append(run.net.xs.B.grad.detach().clone())

        output = tmp_path / name
        report = trainer.train(cfg, output, device="cpu", store=store, weights=WEIGHTS,
                               hooks={"fit_start": fit_start, "step_end": step_end})
        assert len(gradients) == 1
        return gradients[0], report["history"][0]["train_loss"], load_artifact(output / "model.rmf")

    off_grad, off_loss, off_artifact = fit("implicit")
    zero_grad, zero_loss, zero_artifact = fit("explicit-zero", train__joint_rel_l2=0.0)
    ridge_grad, ridge_loss, ridge_artifact = fit("ridge", train__joint_rel_l2=coefficient)

    assert torch.equal(off_grad, zero_grad)
    assert off_loss == zero_loss
    assert np.array_equal(off_artifact.tensors["xs.B"], zero_artifact.tensors["xs.B"])
    assert "joint_rel_l2" not in off_artifact.configs["train"]
    assert "joint_rel_l2" not in zero_artifact.configs["train"]

    assert torch.count_nonzero(ridge_grad[0]) == 0
    assert torch.count_nonzero(off_grad[0]) == 0
    assert torch.count_nonzero(off_grad[1:]) > 0
    expected_gradient = torch.full_like(ridge_grad[1:], 2.0 * coefficient * initial_loading)
    torch.testing.assert_close(ridge_grad[1:] - off_grad[1:], expected_gradient)
    assert ridge_loss - off_loss == pytest.approx(coefficient * initial_loading**2 * off_grad[1:].numel(), abs=1e-6)
    assert ridge_artifact.configs["train"]["joint_rel_l2"] == coefficient
