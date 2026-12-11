"""Query-based MIL with optional context along z (phase 4: aggregator fix for findings the per-slice scoring misses).

Phase-4 error analysis (outputs/phase4/) found that, for the weakest findings, the gated-ABMIL attention is diffuse and
each slice is scored on its own. This aggregator lets every slice see its neighbours before it is scored:

    h_k   = Dropout(ReLU(Linear(x_k)))                                   per-slice projection, D -> L
    h'    = context(h)                                                   none | conv | transformer   (along z)
            conv:        two residual 1-D convolutions over the slice sequence (kernel ``kernel``), masked
            transformer: ``layers`` pre-norm self-attention blocks with a learned encoding of the relative
                         z position (0 = first slice, foot end; 1 = last), padding masked
    a_cq  = softmax_k( q_cq . K(h'_k) / sqrt(L) )                       Q learnable queries per label c
    z_c   = mean_q a_cq @ h'          (attention reported = mean_q a_cq)

So ``pooled == attention @ instances`` (instances = h'): with the linear head every logit is still an exact sum of
per-slice contributions (``linear_pooling = True``), now of the CONTEXT-AWARE slice features.

``context="none", queries_per_label=1`` is a plain dot-product per-label attention -- the control against gated ABMIL.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..registry import AGGREGATORS
from .base import Aggregator, AggregatorOutput, masked_softmax

_CONTEXT = ("none", "conv", "transformer")


class _ConvContext(nn.Module):
    def __init__(self, dim: int, kernel: int, layers: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(dim, dim, kernel, padding=kernel // 2), nn.GELU(), nn.Dropout(dropout))
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h.dtype)
        x = (h * m).transpose(1, 2)                                   # (B, L, N), padding zeroed
        for b in self.blocks:
            x = x + b(x) * m.transpose(1, 2)
        return self.norm(x.transpose(1, 2)) * m


class _TransformerContext(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.pos = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = mask.sum(1, keepdim=True).clamp_min(2).to(h.dtype)        # (B, 1) real slices per bag
        idx = torch.arange(h.shape[1], device=h.device, dtype=h.dtype)[None]
        z = (idx / (n - 1)).clamp(0, 1).unsqueeze(-1)                 # (B, N, 1) relative z position
        x = self.enc(h + self.pos(z), src_key_padding_mask=~mask)
        return self.norm(x) * mask.unsqueeze(-1).to(h.dtype)


class QueryMIL(Aggregator):
    per_label = True
    linear_pooling = True

    def __init__(self, in_dim: int, n_labels: int, hidden_dim: int = 256, dropout: float = 0.25,
                 context: str = "transformer", layers: int = 2, heads: int = 4, kernel: int = 5,
                 queries_per_label: int = 1, context_dropout: float = 0.1):
        if context not in _CONTEXT:
            raise ValueError(f"context must be one of {list(_CONTEXT)}, got {context!r}")
        super().__init__(in_dim, hidden_dim)
        self.n_labels, self.q = n_labels, queries_per_label
        self.project = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        if context == "conv":
            self.context = _ConvContext(hidden_dim, kernel, layers, context_dropout)
        elif context == "transformer":
            self.context = _TransformerContext(hidden_dim, layers, heads, context_dropout)
        else:
            self.context = None
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.queries = nn.Parameter(torch.randn(n_labels * queries_per_label, hidden_dim) / math.sqrt(hidden_dim))

    def forward(self, bags: torch.Tensor, mask: torch.Tensor) -> AggregatorOutput:
        h = self.project(bags)                                        # (B, N, L)
        if self.context is not None:
            h = self.context(h, mask)
        s = torch.einsum("ql,bnl->bqn", self.queries, self.key(h)) / math.sqrt(h.shape[-1])
        a = masked_softmax(s, mask)                                   # (B, C*Q, N)
        a = a.view(a.shape[0], self.n_labels, self.q, -1).mean(2)     # (B, C, N), still sums to 1
        return AggregatorOutput(pooled=a @ h, attention=a, instances=h)


@AGGREGATORS.register("query_mil")
def build_query_mil(in_dim: int, n_labels: int, **params) -> QueryMIL:
    return QueryMIL(in_dim, n_labels, **params)
