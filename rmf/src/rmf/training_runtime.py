"""Scope process-wide Torch settings changed by training and data preparation."""
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import unwrap

import torch


_EAGER_FIT = ContextVar("rmf_eager_fit", default=False)


@contextmanager
def eager_fit_scope():
    """Adapter fits use eager kernels and must not initialize the compiler's disk caches."""
    token = _EAGER_FIT.set(True)
    try:
        yield
    finally:
        _EAGER_FIT.reset(token)


def set_determinism(enabled, warn_only):
    if _EAGER_FIT.get():
        # The public debug-mode setter controls the same eager dispatch policy.
        # In newer Torch, use_deterministic_algorithms also initializes Inductor.
        if warn_only and not enabled:
            # The public debug-mode enumeration has no disabled/warn-only entry.
            torch._C._set_deterministic_algorithms(False, warn_only=True)
        else:
            torch.set_deterministic_debug_mode(("warn" if warn_only else "error") if enabled else "default")
    else:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


class _EagerOptimizer:
    # Keep Torch's parameter, state-dict and hook implementations. Its Dynamo
    # decorators import distributed/Inductor modules even on an eager-only fit.
    add_param_group = unwrap(torch.optim.Optimizer.add_param_group)
    zero_grad = unwrap(torch.optim.Optimizer.zero_grad)
    state_dict = unwrap(torch.optim.Optimizer.state_dict)
    load_state_dict = unwrap(torch.optim.Optimizer.load_state_dict)


class _EagerAdamW(_EagerOptimizer, torch.optim.AdamW):
    step = torch.no_grad()(unwrap(torch.optim.AdamW.step))


class _EagerLBFGS(_EagerOptimizer, torch.optim.LBFGS):
    pass


def fit_optimizer(cls):
    if _EAGER_FIT.get():
        if cls is torch.optim.AdamW:
            return _EagerAdamW
        if cls is torch.optim.LBFGS:
            return _EagerLBFGS
    return cls


@contextmanager
def preserve_torch_runtime():
    """Restore caller policy on success, cancellation or error, including nested fits.

    The run still uses its existing deterministic settings. This does not change
    precision, RNG, model weights or optimizer state. Like Torch's own settings,
    this scope is process-wide: concurrent fits need separate processes.
    """
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    try:
        yield
    finally:
        if (torch.are_deterministic_algorithms_enabled() != deterministic
                or torch.is_deterministic_algorithms_warn_only_enabled() != warn_only):
            set_determinism(deterministic, warn_only)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
