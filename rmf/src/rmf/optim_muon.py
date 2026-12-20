"""Muon / AdamW hybrid optimizer (``train.optimizer="muon_hybrid"``, opt-in).

Hidden 2-D weight matrices (``group["muon"] = True``) take Muon updates: Nesterov momentum, then an approximate
orthogonalisation of the update by a quintic Newton-Schulz iteration (coefficients a, b, c = 3.4445, -4.7750, 2.0315).
The orthogonal update is rescaled by ``0.2 * sqrt(max(rows, cols))`` so that its RMS matches a typical AdamW update and
the two parameter families can share one learning rate and schedule. Decoupled weight decay applies as in AdamW.
Every other tensor (biases, gains, embeddings, small or 1-D tensors) takes the AdamW step of
``torch.optim.AdamW`` (``amsgrad=False``), with the same state keys (``step``, ``exp_avg``, ``exp_avg_sq``) so
checkpoint validation and plateau restarts treat those slots unchanged.
"""

from __future__ import annotations

import math

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MUON_RMS_MATCH = 0.2
NORMUON_BETA2 = 0.95
NORMUON_CLIP = 3.0
# zero-initialised readouts / heads and explicit (linear-term) parameters stay AdamW: the polar factor discards the
# gradient's magnitude, so a 1e-7 noise gradient on a zero-start readout would take a full-norm step at step 1
MUON_EXCLUDE = ("head.", "fusion.mlp2", "hybrid_shape", "scale_encoder.scale_w", "scale_encoder.loc_w",
                "scale_encoder.shape_w", "scale_encoder.loc_dir_w", "scale_branch.out", "regime_mod.experts",
                "regime_mod.gate", "sqf_mod.", "ext_mod.out", "skew_mod.", "crash_mod.", "xs.", "cross.loc", "loc_", "skip_w",
                "slot_w", "class_w", "path_sig_w")


@torch.no_grad()
def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate ``U V^T`` of ``g = U S V^T`` (2-D) by ``steps`` quintic Newton-Schulz iterations, in float32."""
    a, b, c = NS_COEFFS
    x = g.to(torch.float32)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(int(steps)):
        A = x @ x.t()
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    return (x.t() if tall else x).to(g.dtype)


class MuonHybrid(torch.optim.Optimizer):
    """Muon on groups flagged ``muon=True``, AdamW elsewhere (see the module docstring)."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-2,
                 momentum: float = 0.95, ns_steps: int = 5, nesterov: bool = True, variant: str = "muon"):
        if not 0.0 <= float(momentum) < 1.0 or int(ns_steps) < 1 or variant not in ("muon", "normuon"):
            raise ValueError("muon momentum must be in [0, 1), ns_steps >= 1, variant muon | normuon")
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, amsgrad=False, muon=False,
                        momentum=float(momentum), ns_steps=int(ns_steps), nesterov=bool(nesterov), variant=variant)
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict):
        # A checkpoint loaded with map_location=device can leave Adam's
        # scalar counter on the accelerator. Move it once, before stepping.
        super().load_state_dict(state_dict)
        for state in self.state.values():
            if torch.is_tensor(state.get("step")):
                state["step"] = state["step"].cpu()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, wd = float(g["lr"]), float(g["weight_decay"])
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if g["muon"] and g.get("variant", "muon") == "normuon":
                    self._normuon(p, grad, st, g, lr, wd)
                    continue
                if g["muon"]:
                    if not st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.mul_(g["momentum"]).add_(grad)
                    u = grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                    o = newton_schulz(u.reshape(u.shape[0], -1), g["ns_steps"]).reshape(p.shape)
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o, alpha=-lr * MUON_RMS_MATCH * math.sqrt(max(p.shape[0], p[0].numel())))
                    continue
                b1, b2 = g["betas"]
                if not st:
                    st["step"] = torch.tensor(0.0, device="cpu")
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = float(st["step"])
                if wd:
                    p.mul_(1.0 - lr * wd)
                st["exp_avg"].lerp_(grad, 1.0 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(g["eps"])
                p.addcdiv_(st["exp_avg"], denom, value=-lr / bc1)
        return loss

    @staticmethod
    def _normuon(p, grad, st, g, lr, wd):
        """``train.muon_variant="normuon"``: RMS pre-clip against a running RMS (heavy-tailed shocks do not enter the
        buffer at full size), normalised-EMA Nesterov momentum, Newton-Schulz polar factor, row-wise second-moment
        normalisation (bias-corrected), Frobenius rescale to 0.2 sqrt(m n)."""
        mu = g["momentum"]
        g2 = grad.reshape(grad.shape[0], -1)
        if not st:
            st["momentum_buffer"] = torch.zeros_like(p)
            st["row_v"] = torch.zeros(g2.shape[0], dtype=torch.float32, device=p.device)
            st["rms_ema"] = torch.zeros((), dtype=torch.float32, device=p.device)
            st["n"] = torch.zeros((), dtype=torch.float32, device=p.device)
        st["n"] += 1
        n = st["n"]                       # tensor: the bias corrections stay on the device (no host sync per step)
        rms = g2.float().norm() / math.sqrt(g2.numel())
        st["rms_ema"].mul_(0.98).add_(0.02 * rms)
        ref = st["rms_ema"] / (1.0 - torch.pow(0.98, n))
        g2 = g2 * torch.clamp((NORMUON_CLIP * ref + 1e-8) / (rms + 1e-8), max=1.0).to(g2.dtype)
        buf = st["momentum_buffer"].view(g2.shape)
        buf.mul_(mu).add_(g2, alpha=1.0 - mu)
        u = buf * mu + g2 * (1.0 - mu)
        P = newton_schulz(u, g["ns_steps"]).float()
        st["row_v"].mul_(NORMUON_BETA2).add_((P * P).mean(1), alpha=1.0 - NORMUON_BETA2)
        vh = st["row_v"] / (1.0 - torch.pow(NORMUON_BETA2, n))
        Ph = P / (vh.sqrt().unsqueeze(1) + 1e-8)
        delta = MUON_RMS_MATCH * math.sqrt(Ph.numel()) / (Ph.norm() + 1e-8) * Ph
        if wd:
            p.mul_(1.0 - lr * wd)
        p.add_(delta.reshape(p.shape).to(p.dtype), alpha=-lr)


def split_muon_groups(groups, net: torch.nn.Module, min_dim: int = 16, exclude=()) -> list[dict]:
    """Split optimizer param groups into Muon (hidden 2-D weights with both dims >= ``min_dim``) and AdamW parts;
    embeddings, 1-D tensors, small matrices, :data:`MUON_EXCLUDE` names (zero-init readouts, heads, explicit linear
    terms) and ``exclude`` names stay AdamW. Group options (lr, weight decay) are kept on both sides."""
    groups = list(groups)
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    emb = {id(m.weight) for m in net.modules() if isinstance(m, (torch.nn.Embedding, torch.nn.EmbeddingBag))}
    names = {id(p): n for n, p in net.named_parameters()}
    ex = tuple(MUON_EXCLUDE) + tuple(exclude)
    emb |= {i for i, n in names.items() if any(n.startswith(e) or ("." + e) in ("." + n) for e in ex)}
    for mod in net.modules():               # zero-initialised blocks declared by their module (zero_init_params /
        for meth in ("zero_init_params", "zero_init_layers"):        # zero_init_layers), whatever their name
            fn = getattr(mod, meth, None)
            if mod is not net and callable(fn):
                for p in fn():
                    emb |= {id(q) for q in (p.parameters() if isinstance(p, torch.nn.Module) else (p,))}
    # a tensor with more than 2 dims is a Muon matrix only as a convolution kernel [out, in * k]; any other N-d tensor
    # (e.g. a per-head [H, D_h, D] projection) would be folded on the wrong axes and stays AdamW
    conv = {id(m.weight) for m in net.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d))}
    out = []
    for g in groups:
        ps = list(g["params"])
        mu = [p for p in ps if (p.ndim == 2 or (p.ndim > 2 and id(p) in conv)) and id(p) not in emb
              and min(p.shape[0], p[0].numel()) >= int(min_dim)]
        mid = {id(p) for p in mu}
        rest = [p for p in ps if id(p) not in mid]
        if rest:
            out.append(dict(g, params=rest, muon=False))
        if mu:
            out.append(dict(g, params=mu, muon=True))
    return out
