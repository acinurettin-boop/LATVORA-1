"""PatchTST-style channel-independent patch encoder for ``net.encoder = "patch"`` (Nie et al., ICLR 2023).

Same interface as ``TCNEncoder.forward_seq``: (state [N, d], seq [N, L, d]). Each feature channel is cut into
non-overlapping patches of ``cfg.patch_len`` bars aligned to the window END (the last patch holds the newest bars); every
channel's patches share one linear embedding (channel independence), are summed over channels with a learned
per-channel gain, and a CAUSAL Transformer encoder mixes the patch tokens (a patch token attends to itself and to
earlier observed patches only, so ``seq`` at a bar never reads a later patch). Masked bars enter as zero and a
partially observed patch is rescaled by patch_len / n_observed; a patch with no observed bar is masked out of attention.
The state reads the LAST OBSERVED patch (0 when none). ``seq`` repeats each patch token over its bars (window-internal
only; nothing after the as-of bar is read). The receptive field is the whole window (at most ``MAX_PATCHES``
patches: the learned positions).
"""
from __future__ import annotations

import torch
from torch import nn

from .encoder_tcn import TCNEncoder

PATCH = 8
MAX_PATCHES = 512                 # rows of the learned position table


class PatchEncoder(TCNEncoder):
    def no_decay_params(self) -> list:
        """train.param_groups="structured": the learned positions and the categorical embeddings are not decayed."""
        return [self.pos] + super().no_decay_params()

    def __init__(self, cfg):
        super().__init__(cfg, min_receptive_field=0)
        d = cfg.d_model
        del self.blocks
        self.rf = 10 ** 9
        self.configured_patch_len = self.patch_len = int(cfg.patch_len)
        self.patch_emb = nn.Linear(self.patch_len, d)
        self.channel_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.register_buffer("patch_layout", torch.tensor(1, dtype=torch.int8))
        self.normalize_channels = True
        self.chan_gain = nn.Parameter(torch.ones(cfg.n_features) / cfg.n_features ** 0.5)
        self.pos = nn.Parameter(torch.zeros(MAX_PATCHES, d))
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 2 * d, cfg.dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Original artifacts used eight bars regardless of their recorded patch_len.
        key = prefix + "patch_layout"
        version = int(state_dict.get(key, 0))
        if version not in (0, 1):
            raise ValueError(f"unsupported patch layout {version}")
        state_dict.setdefault(key, self.patch_layout.new_tensor(version))
        self.normalize_channels = bool(version)
        length = self.configured_patch_len if version else PATCH
        if length != self.patch_len:
            self.patch_len = self.patch_emb.in_features = length
            self.patch_emb.weight.data = self.patch_emb.weight.new_empty((self.patch_emb.out_features, length))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward_seq(self, x, mask, q, cat):
        n, length, f = x.shape
        if length == 0:
            return super().forward_seq(x, mask, q, cat)
        mask_b = mask.bool()
        x = torch.where(mask_b.unsqueeze(-1), x, x.new_zeros(()))
        pad = (-length) % self.patch_len
        xp = torch.nn.functional.pad(x, (0, 0, pad, 0))
        mp = torch.nn.functional.pad(mask_b, (pad, 0))
        p = xp.shape[1] // self.patch_len
        if p > self.pos.shape[0]:
            raise ValueError(f"patch encoder: {p} patches exceed the {self.pos.shape[0]} learned positions "
                             f"(window <= {self.pos.shape[0] * self.patch_len} bars)")
        count = mp.view(n, p, self.patch_len).sum(-1)                                    # observed bars per patch
        xs = xp.view(n, p, self.patch_len, f) * (self.patch_len / count.clamp_min(1).to(xp.dtype)).view(n, p, 1, 1)
        tok = self.patch_emb(xs.transpose(2, 3))                                # [N, P, F, d]
        tok = (tok * self.chan_gain.view(1, 1, f, 1)).sum(2)                    # channel-independent embed, summed
        if self.normalize_channels:
            tok = self.channel_norm(tok)
        cond = self.q_proj(q)
        if len(self.cat_emb) > 0:
            emb = sum(self.cat_emb[i](cat[:, i]) for i in range(len(self.cat_emb)))
            cond = self.cat_proj(emb) + cond
        tok = tok + cond.unsqueeze(1) + self.pos[-p:].unsqueeze(0)
        pmask = count > 0                                                       # [N, P]
        # causal + observed keys; the diagonal always allowed (no all-masked query row: no NaN)
        eye = torch.eye(p, dtype=torch.bool, device=tok.device)
        future = torch.triu(torch.ones(p, p, dtype=torch.bool, device=tok.device), diagonal=1)
        allow = ~future & (pmask.unsqueeze(1) | eye)                            # [N, P(query), P(key)]
        heads = self.tf.layers[0].self_attn.num_heads
        h = self.tf(tok, mask=(~allow).repeat_interleave(heads, 0)) * pmask.unsqueeze(-1).to(tok.dtype)
        seq = h.repeat_interleave(self.patch_len, dim=1)[:, pad:] * mask_b.unsqueeze(-1).to(h.dtype)
        w = torch.where(pmask, (h @ self.pool_w) * self.d ** -0.5, torch.finfo(h.dtype).min)
        pooled = (torch.softmax(w, -1).unsqueeze(-1) * h).sum(1)
        idx = torch.arange(p, device=h.device)
        last_i = torch.where(pmask, idx, idx.new_full((), -1)).max(-1).values        # the last observed patch
        last = h[torch.arange(n, device=h.device), last_i.clamp_min(0)] * (last_i >= 0).unsqueeze(-1).to(h.dtype)
        s = self.state_norm(self.state(torch.cat([pooled, last, q], dim=-1)))
        return s, seq
