"""Exact peer-TCN input reuse during CPU evaluation (enabled by the CPU trainer)."""
from __future__ import annotations

import torch


_MAX_KEY_ROWS = 4096
_MAX_TEMP_BYTES = 64 * 1024 * 1024
_OVERHEAD_PER_ROW = 1024


def _row_key(fields):
    # All rows in this chunk have the same four dtypes and shapes.
    # The dict checks bytes for equality even when Python hashes collide.
    return fields


def _representatives(inputs):
    arrays = tuple(t.detach().numpy() for t in inputs)
    representatives, inverse = [], []
    seen = {}
    for row, (x, mask, q, cat) in enumerate(zip(*arrays)):
        fields = (x.tobytes(), mask.tobytes(), q.tobytes(), cat.tobytes())
        key = _row_key(fields)
        entry = seen.get(key)
        if entry is None:
            rank = len(representatives)
            seen[key] = (rank, fields)
            representatives.append(row)
        else:
            rank, expected = entry
            if fields != expected:
                return None
        inverse.append(rank)
    return representatives, inverse


def _supported(inputs, step):
    if not all(type(t) is torch.Tensor and t.device.type == "cpu" and t.layout == torch.strided
               and not t.is_nested and not t.is_conj() and not t.is_neg() and t.is_contiguous()
               for t in inputs):
        return False
    x, mask, q, cat = inputs
    if (x.ndim != 3 or mask.shape != x.shape[:2] or q.ndim != 2 or cat.ndim != 2
            or x.shape[0] != q.shape[0] or x.shape[0] != cat.shape[0]
            or x.dtype not in (torch.float32, torch.float64) or x.dtype != q.dtype
            or mask.dtype != torch.bool or cat.dtype != torch.int64
            or not all(t.numel() for t in inputs)):
        return False
    n = x.shape[0]
    key_rows = min(n, step) if step and step > 0 else n
    bytes_per_row = sum(t.numel() * t.element_size() // n for t in inputs)
    # The per-row allowance covers copied keys and the Python index table.
    # Even with all-unique rows this stays within the chunk workspace.
    return (key_rows <= _MAX_KEY_ROWS
            and key_rows * (bytes_per_row + _OVERHEAD_PER_ROW) <= _MAX_TEMP_BYTES)


def encode_eval_peers(encoder, x, mask, q, cat, *, chunk, model_training):
    """Reuse only equal four-tensor rows, then gather to original peer order.

    The normal encoder remains responsible for any unsupported input, and
    for chunks with no duplicates or a digest collision.
    """
    inputs = x, mask, q, cat
    if (x.device.type != "cpu" or torch.compiler.is_compiling() or model_training or torch.is_grad_enabled()
            or not _supported(inputs, chunk) or torch.is_autocast_enabled("cpu")
            or any(module.training for module in encoder.modules())):
        return encoder.encode(*inputs, chunk=chunk)
    n = x.shape[0]
    step = chunk if chunk and chunk > 0 else n
    outputs = []
    for start in range(0, n, step):
        part = inputs if step >= n else tuple(t[start:start + step] for t in inputs)
        unique = _representatives(part)
        if unique is None or len(unique[0]) == part[0].shape[0]:
            outputs.append(encoder.encode(*part, chunk=chunk))
            continue
        keep, inverse = unique
        keep = torch.tensor(keep, dtype=torch.long, device=x.device)
        restore = torch.tensor(inverse, dtype=torch.long, device=x.device)
        states = encoder.encode(*(t.index_select(0, keep) for t in part), chunk=chunk)
        outputs.append(states.index_select(0, restore))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, 0)
