"""Model families.  Exports are lazy so the numpy-only reference (family A) does not import torch."""
from __future__ import annotations

import importlib

_EXPORTS = {
    "NetConfig": ("net", "NetConfig"),
    "Net": ("net", "Net"),
    "count_params": ("net", "count_params"),
    "TCNEncoder": ("encoder_tcn", "TCNEncoder"),
    "LatentSetFusion": ("latent_set", "LatentSetFusion"),
    "ContextAttention": ("context_attention", "ContextAttention"),
    "pair_features": ("context_attention", "pair_features"),
    "RidgeA": ("reference_a", "RidgeA"),
    "a_features": ("reference_a", "a_features"),
    "a_feature_names": ("reference_a", "a_feature_names"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        mod, attr = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(importlib.import_module(f".{mod}", __name__), attr)
