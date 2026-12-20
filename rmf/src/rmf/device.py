"""Device policy.

* ``resolve_device(name)``: ``name`` in {"cpu", "cuda", "directml"}; there is no "auto" and no silent fallback.
  Every device is verified with a real float32 matmul against a CPU reference; any failure raises.
* ``device_report(device)``: provenance dictionary (name, torch/hip version, memory) recorded with every run.
* No AMP, no torch.compile anywhere in the package.
"""
from __future__ import annotations

import os
import platform
from typing import Any

import torch

_directml_import_error = None
try:
    # Register the PrivateUse1 (DirectML) device count before any CPU autograd backward pass initializes
    # PyTorch's C++ Engine::device_ready_queues_.
    import torch_directml as _torch_directml  # type: ignore[import-not-found]
except (ImportError, OSError, RuntimeError) as exc:
    _torch_directml = None
    _directml_import_error = exc

ALLOWED_DEVICES = ("cpu", "cuda", "directml")
_CHECK_N = 96
_CHECK_RTOL = 1e-3
_CHECK_ATOL = 1e-3


class DeviceError(RuntimeError):
    """Requested device is missing or failed its verification."""


def _reference_pair() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(20261029)
    opts = dict(device="cpu", dtype=torch.float32, generator=g)
    return torch.randn(_CHECK_N, _CHECK_N, **opts), torch.randn(_CHECK_N, _CHECK_N, **opts)


def _verify_matmul(dev) -> None:
    """Run a matmul (and its gradient) on ``dev`` and compare with the CPU result; raise DeviceError on any problem."""
    # Prediction callers routinely disable autograd or enable autocast. The
    # verification itself needs ordinary tensors, gradients and FP32 on both sides.
    with (torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False),
          torch.autocast("cuda", enabled=False)):
        _verify_float32_matmul(dev)


def _verify_float32_matmul(dev) -> None:
    a, b = _reference_pair()
    try:
        ad, bd = a.to(dev, copy=True).requires_grad_(True), b.to(dev, copy=True)
        out = ad @ bd
        out.sum().backward()
        if getattr(dev, "type", "cpu") == "cuda":
            torch.cuda.synchronize(dev)
        got, grad = out.detach().cpu(), ad.grad.detach().cpu()
    except Exception as exc:  # noqa: BLE001 - any backend failure means the device is unusable
        raise DeviceError(f"device {dev!s}: matmul check failed to run: {exc!r}") from exc
    ref = a @ b
    ref_grad = b.sum(dim=1, keepdim=True).T.expand_as(a)
    if not torch.isfinite(got).all() or not torch.allclose(got, ref, rtol=_CHECK_RTOL, atol=_CHECK_ATOL):
        raise DeviceError(f"device {dev!s}: matmul result disagrees with CPU reference "
                          f"(max abs diff {float((got - ref).abs().max()):.3g})")
    if not torch.allclose(grad, ref_grad, rtol=_CHECK_RTOL, atol=_CHECK_ATOL):
        raise DeviceError(f"device {dev!s}: matmul gradient disagrees with CPU reference")


def resolve_device(name: str) -> torch.device:
    """Return a verified ``torch.device`` for ``name``; raise (never fall back) if it is not usable."""
    if not isinstance(name, str) or name not in ALLOWED_DEVICES:
        raise ValueError(f"device must be one of {ALLOWED_DEVICES}, got {name!r} (there is no 'auto')")
    if name == "cpu":
        dev = torch.device("cpu")
    elif name == "cuda":
        try:
            index = torch.cuda.current_device() if torch.cuda.is_available() else None
        except (RuntimeError, OSError, AssertionError) as exc:
            raise DeviceError(f"device 'cuda' could not be initialized: {exc}") from exc
        if index is None:
            raise DeviceError("device 'cuda' requested but torch.cuda.is_available() is False "
                              f"(torch {torch.__version__}, hip {getattr(torch.version, 'hip', None)})")
        dev = torch.device("cuda", index)
    else:  # directml
        if _torch_directml is None:
            cause = _directml_import_error
            if isinstance(cause, ModuleNotFoundError) and cause.name == "torch_directml":
                raise DeviceError("device 'directml' requested but torch_directml is not installed") from cause
            raise DeviceError(f"device 'directml' requested but torch_directml could not be loaded: {cause}") from cause
        try:
            dev = _torch_directml.device()
        except (ImportError, OSError, RuntimeError) as exc:
            raise DeviceError(f"device 'directml' could not be initialized: {exc}") from exc
    _verify_matmul(dev)
    return dev


def device_report(device) -> dict[str, Any]:
    """Provenance of ``device`` (JSON-serialisable): name, versions and memory (bytes; peak since last reset)."""
    dev = torch.device(device) if isinstance(device, (str, torch.device)) else device
    rep: dict[str, Any] = {
        "device": str(dev),
        "type": getattr(dev, "type", str(dev)),
        "torch_version": str(torch.__version__),
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "python": platform.python_version(),
        # On Linux platform.platform()/processor() spawn uname -p with a
        # writable /dev/null descriptor. Read kernel and libc provenance in-process.
        "platform": ("-".join((platform.system(), platform.release(), platform.machine(),
                               "with", "".join(platform.libc_ver()) or "libc"))
                     if platform.system() == "Linux" else platform.platform()),
    }
    if rep["type"] == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        rep.update({
            "name": props.name,
            "gcn_arch": getattr(props, "gcnArchName", None),
            "total_memory_bytes": int(props.total_memory),
            "allocated_bytes": int(torch.cuda.memory_allocated(idx)),
            "reserved_bytes": int(torch.cuda.memory_reserved(idx)),
            "peak_memory_bytes": int(torch.cuda.max_memory_allocated(idx)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(idx)),
        })
    else:
        if rep["type"] == "privateuseone":
            import torch_directml  # type: ignore[import-not-found]

            idx = dev.index if dev.index is not None else torch_directml.device().index
            name = torch_directml.device_name(idx).rstrip("\0")
        else:
            name = (platform.machine() if platform.system() == "Linux"
                    else platform.processor() or platform.machine())
        rep.update({
            "name": name,
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "total_memory_bytes": None,
            "peak_memory_bytes": None,
        })
    return rep


def reset_peak_memory(device) -> None:
    """Reset the peak-memory counter (cuda only; no-op on cpu)."""
    dev = torch.device(device) if isinstance(device, (str, torch.device)) else device
    if getattr(dev, "type", "cpu") == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def synchronize(device) -> None:
    dev = torch.device(device) if isinstance(device, (str, torch.device)) else device
    if getattr(dev, "type", "cpu") == "cuda":
        torch.cuda.synchronize(dev)


# --- hardware-specific GEMM layouts (moved from models/encoder_tcn.py; values bit-identical) -------------------------
def _group_count(n: int, cap: int = 64) -> int:
    """Largest divisor of ``n`` not exceeding ``cap`` (1 for n = 0)."""
    for g in range(min(n, cap), 0, -1):
        if n % g == 0:
            return g
    return 1


def grouped_matmul(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                   legacy_cpu: bool = False) -> torch.Tensor:
    """``x [N, L, k] @ weight [k, o] + bias`` evaluated as a batched matmul over G groups of tokens.

    Same value as the flat matmul; grouping along the flattened token axis keeps the weight-gradient
    GEMM well parallelised on GPU even when ``N`` is odd or prime (e.g. compacted peer batches).
    """
    n, length, k = x.shape
    if x.device.type == "cpu":
        # For older conditional-head artifacts, preserve the original CPU
        # reduction, including the singleton batch dimension, for exact resume.
        # The plain matmul + bias (not addmm) keeps the other CPU outputs bit-identical to the trained artifacts.
        y = (torch.matmul(x.reshape(1, n * length, k), weight.unsqueeze(0)) if legacy_cpu
             else torch.matmul(x.reshape(n * length, k), weight))
    else:
        total = n * length
        g = _group_count(total)
        y = torch.matmul(x.reshape(g, total // g, k), weight.unsqueeze(0).expand(g, -1, -1))
    return y.reshape(n, length, weight.shape[1]) + bias


def vector_scores(seq: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``seq @ w`` for a vector ``w``; DirectML lacks addmv.out (the lowering of a tensor-vector matmul), so it gets
    the elementwise product and sum."""
    if seq.device.type == "privateuseone":
        return (seq * w).sum(dim=-1)
    return seq @ w
