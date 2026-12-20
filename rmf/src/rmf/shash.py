"""Median-centred sinh-arcsinh skew (SHASH-MC) of a unit mixture (``net.dir_core_skew_mode="shash_mc"``;
Jones & Pewsey 2009, Biometrika 96(4):761-780).

The warp is Y = m + T_g(X - m) with T_g(x) = sinh(asinh(x) + g) - sinh(g) and m the base median: T_g is increasing,
T_g(0) = 0 (the median is kept) and T_0 is the identity.  New fits never score the warped law itself:
``project_mixture`` replaces every component by the first two moments of its warped image and re-anchors the median,
so training, selection, calibration and serving all read the same GMM.  Archived 1.40.0 artifacts
(``shash_projected=False``) keep their unwarped law."""
from __future__ import annotations

import torch


def _exact_at_zero(gamma: torch.Tensor, ident: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``value``, but exactly ``ident`` where gamma == 0 (sinh(asinh(y)) rounds) with the gradient of ``value`` kept --
    the zero-init warp must be able to leave 0."""
    return torch.where(gamma == 0, ident.detach() + (value - value.detach()), value)


# Eight-point Gauss-Hermite rule for a standard normal (positive half).
_NORMAL_X = (0.5390798113513752, 1.636519042435108, 2.802485861287542, 4.144547186125894)
_NORMAL_W = (0.3730122576790774, 0.117239907661759, 0.0096352201207883, 0.0001126145383754)


def _unit_hypot(x):
    if x.device.type == "privateuseone":
        scale = x.abs().clamp_min(1.).detach()
        return scale * torch.sqrt((x / scale).square() + scale.reciprocal().square())
    return torch.hypot(x, torch.ones_like(x))


def project_mixture(logits, mu, sigma, gamma):
    """Median-anchored GMM approximation to SHASH. Keep K, weights and the existing
    distribution protocol. Match each warped component's first two moments by
    quadrature, then translate the whole mixture to preserve the original median.
    The returned GMM is the law for *all* losses, selection, calibration and serving.
    """
    from .models.regime_head import gmm_quantiles
    from .models.tailguard import _active_parameters

    dtype = torch.float64 if mu.dtype == torch.float64 else torch.float32
    lg = logits.to(dtype)
    m, s = _active_parameters(lg, mu.to(dtype), sigma.to(dtype))
    g = gamma.to(dtype).unsqueeze(-1)
    tau = m.new_tensor([0.5])
    iters = 48 if dtype == torch.float64 else 28
    centre = gmm_quantiles(lg, m, s, tau, iters)
    dx = s.unsqueeze(-1) * m.new_tensor(_NORMAL_X)
    weights = m.new_tensor(_NORMAL_W)
    offset = (m - centre).unsqueeze(-1)
    # Integrate displacements rather than subtracting nearly equal raw moments.
    def displacement(x):
        return x * (2 * torch.sinh(0.5 * g).square()).unsqueeze(-1) + (
            x.square() / (_unit_hypot(x) + 1)) * torch.sinh(g).unsqueeze(-1)
    lo, hi = displacement(offset - dx), displacement(offset + dx)
    shift = ((lo + hi) * weights).sum(-1)
    dev = shift.unsqueeze(-1)
    var = (((lo - dx - dev).square() + (hi + dx - dev).square()) * weights).sum(-1)
    width = var.clamp_min(torch.finfo(dtype).tiny).sqrt()
    moved = m + shift
    correction = centre - gmm_quantiles(lg, moved, width, tau, iters)
    return (_exact_at_zero(g, mu, (moved + correction).to(mu.dtype)),
            _exact_at_zero(g, sigma, width.to(sigma.dtype)))
