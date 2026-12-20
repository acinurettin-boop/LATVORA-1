"""Collected selection scores retain exact CPU arithmetic after one GPU readback."""
from types import SimpleNamespace
import gc
import numpy as np
import pytest
import torch
from rmf import trainer as T


@pytest.fixture(scope="module", autouse=True)
def verified_cuda_device():
    available = torch.cuda.is_available()
    if available:
        T.resolve_device("cuda")
    yield
    if available:
        # Release test allocations while the ROCm runtime is still alive. On
        # Windows, leaving them to interpreter shutdown can stall HIP teardown.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def output(device, dtype=torch.float32, noncontiguous=False):
    g = torch.Generator().manual_seed(47)
    def value(shape):
        v = torch.randn(shape, generator=g, dtype=dtype).to(device)
        return v.transpose(0, 1).contiguous().transpose(0, 1) if noncontiguous else v
    return {"logits": value((9, 3, 4)), "mu": value((9, 3, 4)),
            "sigma": value((9, 3, 4)).exp(), "scale_mult": value((9, 3)).exp(), "diag": {"kept": True}}


def test_cpu_and_incomplete_output_keep_original_mapping():
    out = output("cpu")
    assert T._selection_cpu_output(out) is out
    incomplete = {"logits": out["logits"]}
    assert T._selection_cpu_output(incomplete) is incomplete


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_cuda_values_and_collected_scores_are_exact(monkeypatch, dtype, noncontiguous):
    out = output("cuda", dtype, noncontiguous)
    cpu = T._selection_cpu_output(out)
    assert cpu is not out and cpu["diag"] is out["diag"]
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert cpu[key].device.type == "cpu"
        assert torch.equal(cpu[key], out[key].cpu())
        assert out[key].device.type == "cuda"
    model = SimpleNamespace(cfg=SimpleNamespace(sigma_term_clip=1.5), scale_branch=object())
    rng = np.random.default_rng(23)
    y = rng.normal(size=(9, 3)); scale = np.exp(rng.normal(size=(9, 3)))
    batch = {"y_valid": rng.random((9, 3)) > .2, "asof": np.arange(9),
             "target_sid": [f"s{i}" for i in range(9)]}
    def collect():
        sums, counts, sat = (np.zeros(3) for _ in range(3))
        cols = {k: [] for k in ("w", "mu", "sigma", "z", "d", "h", "asof", "sid")}
        T._accum_selection_batch(model, batch, out, np.array([0, 1, 1]), np.array([1, 2, 5]),
                                 y, scale, scale * 1.1, sums, counts, sat, cols, True)
        return {"sums": sums, "counts": counts, "sat": sat, **{k: np.concatenate(v) for k, v in cols.items()}}
    actual = collect()
    monkeypatch.setattr(T, "_selection_cpu_output", lambda x: x)
    expected = collect()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_mixed_dtype_preserves_original_path():
    out = output("cuda")
    out["scale_mult"] = out["scale_mult"].double()
    assert T._selection_cpu_output(out) is out
