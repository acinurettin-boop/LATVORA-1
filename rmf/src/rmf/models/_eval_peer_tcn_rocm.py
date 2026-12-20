"""Bounded, exact-input reuse for large ROCm TCN evaluation batches."""
from __future__ import annotations

import torch


_MIN_ROWS = 1024
_MAX_ROWS = 4096
_MAX_TEMP_BYTES = 64 * 1024 * 1024


def _supported(inputs, chunk):
    if not all(type(t) is torch.Tensor and t.device == inputs[0].device and t.layout == torch.strided
               and not t.is_nested and not t.is_conj() and not t.is_neg() and t.is_contiguous()
               for t in inputs):
        return False
    x, mask, q, cat = inputs
    if (x.ndim != 3 or mask.shape != x.shape[:2] or q.ndim != 2 or cat.ndim != 2
            or x.shape[0] != q.shape[0] or x.shape[0] != cat.shape[0]
            or x.dtype != torch.float32 or q.dtype != torch.float32
            or mask.dtype != torch.bool or cat.dtype != torch.int64
            or not all(t.numel() for t in inputs)):
        return False
    n = x.shape[0]
    step = min(n, chunk) if chunk and chunk > 0 else n
    row_bytes = sum(t.numel() * t.element_size() // n for t in inputs)
    # Preserve the caller's chunk boundaries/reduction choices. Allow for both
    # gathered copies, equality buffers and index/reduction workspace.
    return (_MIN_ROWS <= step <= _MAX_ROWS
            and step * (4 * row_bytes + 128) <= _MAX_TEMP_BYTES)


def _fingerprints(inputs):
    x, mask, q, cat = inputs
    # Cheap proposals only: a collision MUST pass full bitwise verification.
    last = x[:, -1].contiguous().view(torch.int32).sum(1)
    return last * 1000003 ^ q.view(torch.int32).sum(1) * 1000033 ^ cat.sum(1) * 1000037 ^ mask.sum(1)


def _representatives(inputs):
    n = inputs[0].shape[0]
    keys, inverse = torch.unique(_fingerprints(inputs), sorted=True, return_inverse=True)
    count = keys.numel()
    if count * 2 > n:
        return None
    keep = torch.full((count,), n, device=inputs[0].device, dtype=torch.long)
    keep.scatter_reduce_(0, inverse, torch.arange(n, device=keep.device), reduce="amin", include_self=True)
    equal = torch.ones((), device=keep.device, dtype=torch.bool)
    for value in inputs:
        bits = value.view(torch.int32) if value.dtype == torch.float32 else value
        equal = equal & (bits == bits.index_select(0, keep).index_select(0, inverse)).all()
    if not bool(equal):
        return None
    return keep, inverse


def encode_eval_peers(encoder, x, mask, q, cat, *, chunk, model_training):
    """Reuse deterministic equal rows within each chunk; never cache model states.

    Training, gradients, autocast, unsupported inputs and hash collisions use the
    original encoder. NVIDIA and CPU execution are deliberately unchanged.
    """
    inputs = x, mask, q, cat
    if (x.device.type != "cuda" or torch.version.hip is None or model_training or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled("cuda")
            or not _supported(inputs, chunk) or any(m.training for m in encoder.modules())):
        return encoder.encode(*inputs, chunk=chunk)
    n = x.shape[0]
    step = chunk if chunk and chunk > 0 else n
    outputs = []
    for start in range(0, n, step):
        part = inputs if step >= n else tuple(t[start:start + step] for t in inputs)
        unique = _representatives(part) if part[0].shape[0] >= _MIN_ROWS else None
        if unique is None:
            outputs.append(encoder.encode(*part, chunk=chunk))
        else:
            keep, inverse = unique
            states = encoder.encode(*(t.index_select(0, keep) for t in part), chunk=chunk)
            outputs.append(states.index_select(0, inverse))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, 0)
