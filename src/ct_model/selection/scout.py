"""The slice scout (phase 3, stage 1): a tiny network that sees every slice at 64 px BEFORE the encoder and says,
per label, which slices matter -- at a small fraction of one encoder slice's cost.

    per slice   4-stage CNN (64 -> 4 px) -> 128-d
    along z     context = "conv": two residual 1-D convolutions (kernel 5) over the slice sequence
                context = "transformer": 2 pre-norm self-attention layers (V3-B: their attention matrix is the graph)
    outputs     emb (n, emb_dim)  slice embedding for the graph / coverage (L2-normalised by the user)
                rel (n, C)        per-label relevance logits (softmax over slices = predicted attention)
                proj (n, 1024)    only for training: regressed onto the v2 slice embedding (cosine)

Training targets come from the full-slice teacher (ct_model.selection.teacher):
    loss = mean_c KL(teacher_att_c || softmax_n(rel_c))  +  cos_weight * mean_n (1 - cos(proj_n, norm(v2_n)))
         + local_weight * mean_{K in strata} mean_s mean_c KL(teacher_att_c|s || softmax_{n in s}(rel_c))     (Phase 5)

The local term (off by default) splits the volume into K equal z-strata and matches the teacher's attention renormalised
INSIDE each stratum: it trains the scout to find the peak slice within a region, which the global KL -- dominated by the
smooth anatomical shape of the attention -- does not (Phase 5 step 0b: the peak is found ~40% of the time).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..utils.log import say


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _AttnLayer(nn.Module):
    """Pre-norm single-block self-attention that also returns its (heads-averaged) attention matrix."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + a
        return x + self.ff(self.norm2(x)), w


class ScoutNet(nn.Module):
    def __init__(self, n_labels: int, width: int = 16, feat_dim: int = 128, emb_dim: int = 128, target_dim: int = 1024,
                 context: str = "conv", max_len: int = 1024):
        super().__init__()
        if context not in ("conv", "transformer"):
            raise ValueError(f"context must be conv or transformer, got {context!r}")
        self.context_type = context
        w = width
        self.cnn = nn.Sequential(_block(1, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 8 * w),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, feat_dim))
        if context == "conv":
            self.ctx = nn.ModuleList([nn.Sequential(nn.Conv1d(feat_dim, feat_dim, 5, padding=2), nn.GELU()) for _ in range(2)])
        else:
            self.pos = nn.Linear(1, feat_dim)
            self.ctx = nn.ModuleList([_AttnLayer(feat_dim) for _ in range(2)])
        self.norm = nn.LayerNorm(feat_dim)
        self.rel = nn.Linear(feat_dim, n_labels)
        self.emb = nn.Linear(feat_dim, emb_dim)
        self.proj = nn.Linear(feat_dim, target_dim)

    def forward(self, slices: torch.Tensor, need_attention: bool = False) -> dict:
        """``slices`` (n, size, size) uint8 or float in [0, 1] -- ONE volume, foot -> head."""
        x = slices.float()
        if slices.dtype == torch.uint8:
            x = x / 255.0
        f = self.cnn(x[:, None])                                     # (n, feat)
        attn = None
        if self.context_type == "conv":
            h = f.T[None]                                            # (1, feat, n)
            for layer in self.ctx:
                h = h + layer(h)
            h = h[0].T
        else:
            n = f.shape[0]
            h = (f + self.pos(torch.linspace(0, 1, n, device=f.device)[:, None]))[None]
            for k, layer in enumerate(self.ctx):
                h, w = layer(h, need_weights=need_attention and k == len(self.ctx) - 1)
                attn = w[0] if w is not None else attn
            h = h[0]
        h = self.norm(h)
        return {"rel": self.rel(h), "emb": self.emb(h), "proj": self.proj(h), "attn": attn}


def local_kl(rel: torch.Tensor, teacher_att: torch.Tensor, strata: tuple[int, ...] = (16,), sharpen: float = 1.0) -> torch.Tensor:
    """Mean over K in ``strata`` and over the K equal z-strata of KL(teacher | scout), both renormalised in the stratum.
    ``rel`` (n, C) logits, ``teacher_att`` (C, n). ``sharpen`` > 1 raises the in-stratum teacher to that power before
    renormalising, so the target concentrates on the stratum's peak slice. Strata shorter than 2 slices are skipped."""
    n = rel.shape[0]
    terms = []
    for k in strata:
        edges = np.linspace(0, n, min(k, n) + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 2:
                continue
            t = teacher_att[:, a:b]
            if sharpen != 1.0:
                t = (t / t.amax(1, keepdim=True).clamp_min(1e-12)) ** sharpen
            t = (t / t.sum(1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-8)
            logq = F.log_softmax(rel[a:b].T, dim=1)
            terms.append((t * (t.log() - logq)).sum(1).mean())
    return torch.stack(terms).mean() if terms else rel.sum() * 0.0


def scout_loss(out: dict, teacher_att: torch.Tensor, target_emb: torch.Tensor | None, cos_weight: float,
               local_weight: float = 0.0, strata: tuple[int, ...] = (16,), sharpen: float = 1.0) -> tuple[torch.Tensor, dict]:
    """``teacher_att`` (C, n), rows sum to 1; ``target_emb`` (n, D) feature-normalised v2 embeddings or None."""
    logq = F.log_softmax(out["rel"].T, dim=1)                       # (C, n)
    t = teacher_att.clamp_min(1e-8)
    kl = (t * (t.log() - logq)).sum(1).mean()
    loss, parts = kl, {"kl": float(kl.detach())}
    if local_weight:
        loc = local_kl(out["rel"], teacher_att, strata, sharpen)
        loss = loss + local_weight * loc
        parts["local"] = float(loc.detach())
    if target_emb is not None and cos_weight:
        cos = 1 - F.cosine_similarity(out["proj"], target_emb, dim=1).mean()
        loss = loss + cos_weight * cos
        parts["cos"] = float(cos.detach())
    return loss, parts


def train_scout(cache_train, cache_val, teacher_train, teacher_val, train_ids: list[str], val_ids: list[str],
                emb_lookup: Callable[[str], np.ndarray] | None, feature_norm, n_labels: int, out_dir: str | Path,
                device, context: str = "conv", epochs: int = 15, lr: float = 1e-3, batch: int = 8,
                cos_weight: float = 0.5, seed: int = 0, width: int = 16, log: Callable[[str], None] = say,
                local_weight: float = 0.0, strata: tuple[int, ...] = (16,), size: int = 64, sharpen: float = 1.0,
                init: dict | None = None) -> Path:
    """Train on every train volume (all slices), keep the epoch with the lowest val KL (+ local_weight * val local KL
    when the local term is on). Writes scout.pt + log. ``init``: continue from these weights (they count as epoch 0)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "scout.pt").is_file():
        log(f"scout {out_dir} exists -- skipped")
        return out_dir / "scout.pt"
    torch.manual_seed(seed)
    model = ScoutNet(n_labels, width=width, context=context).to(device)
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * math.ceil(len(train_ids) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    mean = feature_norm.mean.to(device)
    std = feature_norm.std.to(device)

    def target(vid):
        if emb_lookup is None or not cos_weight:
            return None
        return (torch.from_numpy(np.asarray(emb_lookup(vid), np.float32)).to(device) - mean) / std

    best, history = math.inf, []

    def save(epoch, val_kl, val_local):
        torch.save({"model": model.state_dict(), "n_labels": n_labels, "context": context, "width": width,
                    "epoch": epoch, "val_kl": val_kl, "val_local": val_local, "local_weight": local_weight,
                    "strata": list(strata), "size": size, "sharpen": sharpen}, out_dir / "scout.pt.tmp")

    if init is not None:
        val_kl, val_local = evaluate_scout(model, cache_val, teacher_val, val_ids, device, strata=strata, with_local=True,
                                           sharpen=sharpen)
        best = val_kl + local_weight * val_local
        history.append({"epoch": 0, "val_kl": val_kl, "val_local": val_local})
        save(0, val_kl, val_local)
        log(f"  scout {context} epoch  0  val KL {val_kl:.4f}  local {val_local:.4f}  (start weights)")
    for ep in range(epochs):
        model.train()
        perm = np.random.default_rng((seed, ep)).permutation(len(train_ids))
        tot, cnt = {"kl": 0.0, "cos": 0.0, "local": 0.0}, 0
        for s in range(0, len(perm), batch):
            opt.zero_grad(set_to_none=True)
            for j in perm[s:s + batch]:
                vid = train_ids[j]
                out = model(torch.from_numpy(cache_train.volume(vid)).to(device))
                loss, parts = scout_loss(out, torch.from_numpy(teacher_train.attention(vid)).to(device), target(vid), cos_weight,
                                         local_weight, strata, sharpen)
                (loss / batch).backward()
                for k, v in parts.items():
                    tot[k] += v
                cnt += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val_kl, val_local = evaluate_scout(model, cache_val, teacher_val, val_ids, device, strata=strata, with_local=True,
                                           sharpen=sharpen)
        score = val_kl + local_weight * val_local
        history.append({"epoch": ep + 1, "train_kl": tot["kl"] / cnt, "train_cos": tot["cos"] / cnt,
                        "train_local": tot["local"] / cnt, "val_kl": val_kl, "val_local": val_local})
        improved = score < best
        if improved:
            best = score
            save(ep + 1, val_kl, val_local)
        log(f"  scout {context} epoch {ep + 1:2d}  train KL {tot['kl'] / cnt:.4f}  local {tot['local'] / cnt:.4f}  "
            f"cos {tot['cos'] / cnt:.4f}  val KL {val_kl:.4f}  local {val_local:.4f}{'  *best' if improved else ''}")
    (out_dir / "scout.pt.tmp").replace(out_dir / "scout.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return out_dir / "scout.pt"


@torch.no_grad()
def evaluate_scout(model: ScoutNet, cache, teacher, ids: list[str], device, strata: tuple[int, ...] = (16,),
                   with_local: bool = False, sharpen: float = 1.0):
    """Mean val KL (global); with ``with_local`` also the mean within-stratum KL, as (kl, local)."""
    model.eval()
    kls, locs = [], []
    for vid in ids:
        out = model(torch.from_numpy(cache.volume(vid)).to(device))
        raw = torch.from_numpy(teacher.attention(vid)).to(device)
        t = raw.clamp_min(1e-8)
        kls.append(float((t * (t.log() - F.log_softmax(out["rel"].T, 1))).sum(1).mean()))
        if with_local:
            locs.append(float(local_kl(out["rel"], raw, strata, sharpen)))
    return (float(np.mean(kls)), float(np.mean(locs))) if with_local else float(np.mean(kls))


def load_scout(path: str | Path, device) -> ScoutNet:
    state = torch.load(path, map_location=device, weights_only=True)
    model = ScoutNet(state["n_labels"], width=state.get("width", 16), context=state["context"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def export_scout(model: ScoutNet, cache, ids: list[str], path: str | Path, device, pagerank_alpha: float = 0.85) -> Path:
    """Per split: emb (M, emb_dim) and rel (M, C) float16, packed with offsets. A transformer scout also stores
    ``pi_attn`` (C, M): label-personalised PageRank on its own attention graph (V3-B), teleport softmax(rel_c)."""
    from .graph import attention_graph, personalized_pagerank

    embs, rels, pis = [], [], []
    for vid in ids:
        out = model(torch.from_numpy(cache.volume(vid)).to(device), need_attention=model.context_type == "transformer")
        rel = out["rel"].float().cpu().numpy()
        embs.append(out["emb"].float().cpu().numpy().astype(np.float16))
        rels.append(rel.astype(np.float16))
        if out["attn"] is not None:
            tele = np.exp(rel.T - rel.T.max(1, keepdims=True))
            pis.append(personalized_pagerank(attention_graph(out["attn"].float().cpu().numpy()), tele, pagerank_alpha).astype(np.float16))
    offsets = np.concatenate([[0], np.cumsum([e.shape[0] for e in embs])]).astype(np.int64)
    arrays = {"volume_ids": np.array(ids), "offsets": offsets, "emb": np.concatenate(embs), "rel": np.concatenate(rels)}
    if pis:
        arrays["pi_attn"] = np.concatenate(pis, axis=1)
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


class ScoutOutputs:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.volume_ids = z["volume_ids"].astype(str)
        self.offsets = z["offsets"]
        self.emb, self.rel = z["emb"], z["rel"]
        self.pi_attn = z["pi_attn"] if "pi_attn" in z else None
        self._pos = {v: i for i, v in enumerate(self.volume_ids)}

    def get(self, volume_id: str) -> dict:
        i = self._pos[volume_id]
        a, b = self.offsets[i], self.offsets[i + 1]
        out = {"emb": self.emb[a:b].astype(np.float32), "rel": self.rel[a:b].astype(np.float32)}
        if self.pi_attn is not None:
            out["pi_attn"] = self.pi_attn[:, a:b].astype(np.float32)
        return out


def scout_flops(model: ScoutNet, n_slices: int, size: int, device) -> float:
    """Measured forward FLOPs of the scout on one volume of ``n_slices`` (torch's FLOP counter)."""
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.zeros(n_slices, size, size, dtype=torch.uint8, device=device)
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model.eval()(x)
    return float(counter.get_total_flops())
