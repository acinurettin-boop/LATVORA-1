"""Building blocks for regime conditioning, scalable cross-section, normalisation and incremental learning
(opt-in library; ``models.net.Net`` does not build them by default, so default model IDs and outputs are unchanged).

- ``FiLM``: gamma(r) * h + beta(r) from a causal regime vector r (zero-init: identity at start).
- ``RegimeExperts``: soft mixture of E small heads weighted by regime probabilities pi_t (no hard switching).
- ``InducingSetFusion``: Set-Transformer ISAB (Lee et al. 2019): N peers attend to M learned inducing points and back,
  O(N M) instead of O(N^2); permutation-equivariant, masked peers ignored; zero-init output projection.
- ``CausalRevIN``: instance normalisation with statistics of the past window only (expanding / trailing), reversible.
- ``LoRALinear``: frozen base Linear + low-rank update B A (rank r, B zero-init).
- ``fisher_diag`` / ``ewc_penalty``: diagonal Fisher of a loss over batches and the EWC penalty
  sum F_i (theta_i - theta*_i)^2 (Kirkpatrick et al. 2017), a Fisher-weighted ``update.anchor_l2``.
- ``RecursiveRidge``: exponentially forgotten recursive least squares for a linear readout (Kalman form), O(p^2) per
  matured row.
"""
from __future__ import annotations

import math
import weakref
from contextlib import contextmanager
from typing import Callable, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FiLM(nn.Module):
    def __init__(self, n_regime: int, width: int):
        super().__init__()
        self.lin = nn.Linear(n_regime, 2 * width)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h, r):
        g, b = self.lin(r).chunk(2, -1)
        while g.dim() < h.dim():
            g, b = g.unsqueeze(-2), b.unsqueeze(-2)
        return (1.0 + g) * h + b


class RegimeExperts(nn.Module):
    def __init__(self, width: int, out: int, n_experts: int = 3):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(width, out) for _ in range(n_experts)])

    def forward(self, h, pi):
        ys = torch.stack([e(h) for e in self.experts], -1)               # [..., out, E]
        return (ys * pi.unsqueeze(-2)).sum(-1)


def projected_weight(layer):
    """Effective weight for modules that slice weights or bypass Linear.forward."""
    for hook in layer._forward_hooks.values():
        if getattr(hook, "_lora", False):
            return hook.projected_weight(layer)
    return layer.weight


class _MAB(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, kv, key_padding_mask=None):
        # MultiheadAttention reads out_proj.weight directly, bypassing its
        # Linear hook. Use the same merged projection as the saved model.
        proj = projected_weight(self.att.out_proj)
        if proj is self.att.out_proj.weight:
            out = self.att(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)[0]
        else:
            att = self.att
            k = kv.transpose(0, 1)
            out = F.multi_head_attention_forward(
                q.transpose(0, 1), k, k, att.embed_dim, att.num_heads, att.in_proj_weight, att.in_proj_bias,
                att.bias_k, att.bias_v, att.add_zero_attn, att.dropout, proj, att.out_proj.bias,
                training=att.training, key_padding_mask=key_padding_mask, need_weights=False)[0].transpose(0, 1)
        h = self.n1(q + out)
        return self.n2(h + self.ff(h))


class InducingSetFusion(nn.Module):
    def no_decay_params(self) -> list:
        """train.param_groups="structured": the inducing points are not decayed towards 0."""
        return [self.ind]

    def __init__(self, d: int, n_inducing: int = 8, heads: int = 2):
        super().__init__()
        self.ind = nn.Parameter(torch.randn(1, n_inducing, d) / math.sqrt(d))
        self.down, self.up = _MAB(d, heads), _MAB(d, heads)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask=None):
        """x [B, N, d], mask [B, N] True = present -> x + fused [B, N, d]."""
        pad = None if mask is None else ~mask
        if pad is not None:                     # a row with no present peer attends to all (its output is masked to 0)
            pad = pad & ~pad.all(-1, keepdim=True)
        h = self.down(self.ind.expand(x.shape[0], -1, -1), x, key_padding_mask=pad)
        y = self.out(self.up(x, h))
        if mask is not None:
            y = y * mask.unsqueeze(-1).to(y.dtype)
        return x + y


class CausalRevIN(nn.Module):
    """Normalise x [B, T, F] by the mean / std of the first T - holdout steps (past only), keep them to invert."""

    def __init__(self, n_features: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(n_features)) if affine else None
        self.b = nn.Parameter(torch.zeros(n_features)) if affine else None

    def forward(self, x, holdout: int = 0, mask=None):
        """``mask`` [B, T] (True = observed): padded steps do not enter the statistics (and stay 0 in the output)."""
        T = x.shape[1] - holdout if holdout else x.shape[1]
        past = x[:, :T]
        if mask is None:
            self._m = past.mean(1, keepdim=True).detach()
            self._s = past.std(1, keepdim=True, unbiased=False).detach() + self.eps
        else:
            mk = mask[:, :T].to(x.dtype).unsqueeze(-1)
            n = mk.sum(1, keepdim=True).clamp_min(1.0)
            self._m = ((past * mk).sum(1, keepdim=True) / n).detach()
            self._s = ((((past - self._m) ** 2) * mk).sum(1, keepdim=True) / n).sqrt().detach() + self.eps
        z = (x - self._m) / self._s
        z = z * self.w + self.b if self.w is not None else z
        return z if mask is None else z * mask.to(z.dtype).unsqueeze(-1)

    def inverse(self, z):
        if self.w is not None:
            w = self.w
            w = torch.where(w.abs() < self.eps, torch.full_like(w, self.eps) * torch.where(w < 0, -1.0, 1.0), w)
            z = (z - self.b) / w
        return z * self._s + self._m


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.t()) @ self.B.t()

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def fisher_diag(model: nn.Module, batches: Iterable, loss_fn: Callable) -> dict:
    fis = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    n = 0
    for b in batches:
        model.zero_grad(set_to_none=True)
        loss_fn(model, b).backward()
        for name, p in model.named_parameters():
            if p.grad is not None and name in fis:
                fis[name] += p.grad.detach() ** 2
        n += 1
    return {k: v / max(n, 1) for k, v in fis.items()}


def ewc_penalty(model: nn.Module, fisher: dict, anchor: dict, lora: "LoRAHooks | None" = None):
    """sum F (theta - theta_parent)^2; with ``lora`` a wrapped Linear's theta is its effective weight W + s B A (the
    frozen W alone would make the penalty blind to the trained deltas)."""
    eff = lora.effective_weights() if lora is not None and lora.handles else {}
    tot = None
    for name, p in model.named_parameters():
        if name in fisher:
            t = (fisher[name] * (eff.get(name, p) - anchor[name]) ** 2).sum()
            tot = t if tot is None else tot + t
    return tot if tot is not None else torch.zeros(())


class RecursiveRidge:
    """Forgetting-factor RLS: beta_t = beta_{t-1} + K (y - x beta), P = (P - K x P) / lam."""

    def __init__(self, p: int, ridge: float = 1.0, lam: float = 0.999):
        self.beta = np.zeros(p)
        self.P = np.eye(p) / ridge
        self.lam = float(lam)
        self.n = 0

    def update(self, x, y) -> None:
        x = np.asarray(x, dtype=np.float64)
        px = self.P @ x
        k = px / (self.lam + x @ px)
        self.beta = self.beta + k * (float(y) - x @ self.beta)
        self.P = (self.P - np.outer(k, px)) / self.lam
        self.n += 1

    def predict(self, x):
        return np.asarray(x, dtype=np.float64) @ self.beta


class SAM:
    """Sharpness-aware minimisation (Foret et al. 2021) around any torch optimiser: ``first_step`` moves to
    w + rho g / |g| (after loss.backward()), ``second_step`` restores w and steps with the gradient taken there."""

    def __init__(self, params, base: torch.optim.Optimizer, rho: float = 0.05):
        self.params = [p for p in params if p.requires_grad]
        self.base, self.rho = base, float(rho)
        self._originals: list = []

    @torch.no_grad()
    def first_step(self) -> None:
        grads = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm() for g in grads])) if grads else torch.zeros(())
        self._originals = [(p, p.clone()) for p in self.params if p.grad is not None]
        for p, _ in self._originals:
            p.add_(p.grad * (self.rho / (norm + 1e-12)))

    @torch.no_grad()
    def second_step(self) -> None:
        for p, original in self._originals:
            p.copy_(original)
        self._originals.clear()
        self.base.step()


DORA_ZERO_ROW = 1e-8          # LoRAHooks(dora=True): base rows at or below this norm take the plain LoRA update


class LoRAHooks:
    """LoRA on every ``nn.Linear`` of a network WITHOUT changing its module tree or state_dict keys (artifacts stay
    loadable by the unchanged code): each wrapped Linear keeps its frozen weight W and gains a low-rank delta
    s * B A (B zero-init) added by a forward hook. ``state_dict()`` returns the MERGED weight W + s B A, and
    ``load_state_dict`` writes merged weights back into W and zeroes B, so a snapshot / restore is always the merged
    model. ``params()`` are the LoRA tensors for the optimizer; ``merge()`` folds the deltas in and removes the hooks.

    ``dora=True`` (``update.peft_mode="dora"``, weight-decomposed LoRA): the effective weight is
    ``m * (W + s B A) / ||W + s B A||_row`` with a trainable per-output magnitude ``m`` initialised to ``||W||_row``;
    the row norm is detached (DoRA's memory-saving gradient). At ``B = 0`` the factor is exactly ``m / ||W|| = 1``."""

    def __init__(self, net: nn.Module, rank: int = 4, alpha: float = 1.0, seed: int = 20261206, *, dora: bool = False):
        self.rank, self.scale = int(rank), float(alpha) / int(rank)
        self.dora = bool(dora)
        self.mag: dict[str, nn.Parameter] = {}
        # DoRA rows whose base row norm is 0 (zero-initialised read-outs): the polar split is singular there (m = 0 and
        # W = 0 lock A, B and m at zero gradient), so those rows take the plain additive update W + s B A
        self.plain: dict[str, torch.Tensor] = {}
        self._plain_of: dict[int, torch.Tensor] = {}
        self._name_of: dict[int, str] = {}
        self.mods: list[tuple[str, nn.Linear, nn.Parameter, nn.Parameter]] = []
        self.handles = []
        self.enabled = True          # False: the hooks are inert (W alone; EMA evaluation of merged shadow weights)
        g = torch.Generator().manual_seed(int(seed))
        for name, m in net.named_modules():
            if isinstance(m, nn.Linear) and m.weight.requires_grad:
                w = m.weight
                A = nn.Parameter((torch.randn(self.rank, m.in_features, generator=g) / math.sqrt(m.in_features))
                                 .to(w.device, w.dtype))
                B = nn.Parameter(torch.zeros(m.out_features, self.rank, device=w.device, dtype=w.dtype))
                self.mods.append((name, m, A, B))
                self._name_of[id(m)] = name
                if self.dora:
                    self.mag[name] = nn.Parameter(w.detach().norm(dim=1).clone())
                    self.plain[name] = (w.detach().norm(dim=1) <= DORA_ZERO_ROW)
                    self._plain_of[id(self.mag[name])] = self.plain[name]
                self.handles.append(m.register_forward_hook(self._fwd(A, B, self.mag.get(name))))
                self.handles.append(m._register_state_dict_hook(self._sd(A, B)))
                self.handles.append(m._register_load_state_dict_pre_hook(self._load(B, self.mag.get(name), m,
                                                                                     self.plain.get(name))))
        _LORA[net] = self

    def _factor(self, W, A, B, mag):
        """DoRA row factor ``m / ||W + s B A||`` (norm detached) [out]; 1 on the plain (zero base norm) rows."""
        f = mag.to(W.dtype) / (W + (self.scale * B @ A).to(W.dtype)).detach().norm(dim=1).clamp_min(1e-12)
        plain = self._plain_of.get(id(mag)) if mag is not None else None
        return f if plain is None else torch.where(plain.to(f.device), torch.ones_like(f), f)

    def _fwd(self, A, B, mag=None):
        def hook(mod, inp, out):
            if not self.enabled:
                return out
            delta = self.scale * (inp[0] @ A.t().to(inp[0].dtype)) @ B.t().to(inp[0].dtype)
            if mag is None:
                return out + delta
            bias = mod.bias.to(out.dtype) if mod.bias is not None and not getattr(mod, "separate_bias", False) else 0.0
            return (out - bias + delta) * self._factor(mod.weight, A, B, mag).to(out.dtype) + bias
        hook._lora = True
        hook.projected_weight = lambda mod: self._merged(mod.weight, A, B, mag) if self.enabled else mod.weight
        return hook

    def _merged(self, W, A, B, mag=None):
        Wd = W + (self.scale * B @ A).to(W.dtype)
        return Wd if mag is None else Wd * self._factor(W, A, B, mag).unsqueeze(-1)

    def _sd(self, A, B):
        def hook(mod, state, prefix, meta):
            k = prefix + "weight"
            if self.enabled and k in state:
                mag = self.mag.get(self._name_of.get(id(mod))) if self.dora else None     # O(1) lookup
                state[k] = self._merged(mod.weight, A, B, mag).detach().to(state[k].dtype)
        hook._lora = True
        return hook

    def _load(self, B, mag=None, mod=None, plain=None):
        def hook(state, prefix, *args):
            if self.enabled:
                with torch.no_grad():
                    B.zero_()                 # the loaded weight is already merged
                    k = prefix + "weight"
                    if mag is not None and k in state:   # DoRA: the magnitude restarts at the merged row norm
                        mag.copy_(state[k].to(mag.device, mag.dtype).norm(dim=1))
                        if plain is not None:
                            plain.copy_(mag <= DORA_ZERO_ROW)
        hook._lora = True
        return hook

    def params(self) -> list:
        return [p for n, _, A, B in self.mods for p in ((A, B, self.mag[n]) if self.dora else (A, B))]

    def named_params(self) -> list:
        """``(name, tensor)`` of the LoRA tensors (optimizer state names in checkpoints)."""
        out = []
        for n, _, A, B in self.mods:
            out += [(f"lora:{n}.A", A), (f"lora:{n}.B", B)] + ([(f"lora:{n}.m", self.mag[n])] if self.dora else [])
        return out

    def effective_weights(self) -> dict:
        """``{"<module>.weight": W + s B A}`` (DoRA: row-renormalised to ``m``; differentiable in A, B, m)."""
        return {f"{n}.weight": self._merged(m.weight, A, B, self.mag.get(n)) for n, m, A, B in self.mods}

    @torch.no_grad()
    def merged_weights(self) -> dict:
        return {k: v.detach() for k, v in self.effective_weights().items()}

    @contextmanager
    def disabled(self):
        prev, self.enabled = self.enabled, False
        try:
            yield self
        finally:
            self.enabled = prev

    def state(self) -> dict:
        """Base weights and the deltas (checkpoint ``lora_state``: a resume restores exactly this split)."""
        st = {"rank": self.rank, "scale": self.scale,
              "base": {n: m.weight.detach().cpu().clone() for n, m, _, _ in self.mods},
              "A": {n: A.detach().cpu().clone() for n, _, A, _ in self.mods},
              "B": {n: B.detach().cpu().clone() for n, _, _, B in self.mods}}
        if self.dora:
            st["m"] = {n: v.detach().cpu().clone() for n, v in self.mag.items()}
        return st

    @torch.no_grad()
    def load_state(self, st) -> None:
        if int(st["rank"]) != self.rank or {n for n, _, _, _ in self.mods} != set(st["base"]):
            raise ValueError("LoRA state does not match the wrapped Linears (rank / module names)")
        if self.dora != ("m" in st):
            raise ValueError("LoRA state and peft_mode differ (DoRA magnitudes present / absent)")
        for n, m, A, B in self.mods:
            m.weight.copy_(st["base"][n].to(m.weight.device, m.weight.dtype))
            A.copy_(st["A"][n].to(A.device, A.dtype))
            B.copy_(st["B"][n].to(B.device, B.dtype))
            if self.dora:
                self.mag[n].copy_(st["m"][n].to(self.mag[n].device, self.mag[n].dtype))
                self.plain[n].copy_(m.weight.detach().norm(dim=1).to(self.plain[n].device) <= DORA_ZERO_ROW)

    def freeze_base(self) -> None:
        for _, m, _, _ in self.mods:
            m.weight.requires_grad_(False)

    @torch.no_grad()
    def merge(self) -> None:
        for n, m, A, B in self.mods:
            m.weight.copy_(self._merged(m.weight, A, B, self.mag.get(n)))
            B.zero_()
        for h in self.handles:
            h.remove()
        self.handles = []
        for net, hooks in list(_LORA.items()):
            if hooks is self:
                del _LORA[net]


_LORA: "weakref.WeakKeyDictionary[nn.Module, LoRAHooks]" = weakref.WeakKeyDictionary()


def lora_of(net: nn.Module) -> "LoRAHooks | None":
    """The active :class:`LoRAHooks` of ``net`` (None: no LoRA, or merged)."""
    return _LORA.get(net)


def strip_lora_hooks(net: nn.Module) -> None:
    """Remove LoRA hooks from a COPY of a wrapped network (``copy.deepcopy`` shares the hook closures): the copy then
    evaluates its own weights only (the EMA network holds merged weights)."""
    for m in net.modules():
        for d in (m._forward_hooks, m._state_dict_hooks, m._load_state_dict_pre_hooks):
            for k in [k for k, f in d.items() if getattr(getattr(f, "hook", f), "_lora", False)]:
                del d[k]
