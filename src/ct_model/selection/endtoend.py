"""V5: fine-tune the scout end to end through a differentiable top-k, on stored embeddings (no encoder backprop).

    score s_n   = log sum_c w_c softmax_n(rel_c)            (the scout's label-weighted relevance, log space)
    soft k-hot  = relaxed subset sampling (Xie & Ermon 2019): k rounds of softmax((s + g) / tau) with
                  s <- s + log(1 - p_round); g = Gumbel noise in training, 0 at validation
    head        per-label gated ABMIL whose attention logits get + log(k-hot): unselected slices fade out
    loss        BCE(labels)  +  kl_weight * mean_c KL(teacher_c || softmax_n(rel_c))   (keeps rel anchored)

The head starts from a reference full-slice seed; scout and head are trained together. The result is a scout
checkpoint in the same format as train_scout, so V5 = the V3 pipeline with this scout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..training import metrics as M
from ..utils.log import say
from .scout import ScoutNet, load_scout


def relaxed_topk(scores: torch.Tensor, k: int, tau: float = 0.5, noise: bool = True) -> torch.Tensor:
    """(n,) scores -> (n,) soft k-hot in [0, 1] summing to ~k."""
    s = scores
    if noise:
        s = s - torch.log(-torch.log(torch.rand_like(s).clamp(1e-10, 1 - 1e-10)))
    khot = torch.zeros_like(s)
    onehot = torch.zeros_like(s)
    for _ in range(min(k, s.numel())):
        s = s + torch.log((1 - onehot).clamp_min(1e-20))
        onehot = F.softmax(s / tau, dim=0)
        khot = khot + onehot
    return khot.clamp(0, 1)


def masked_head_logits(model, bag: torch.Tensor, soft_mask: torch.Tensor) -> torch.Tensor:
    """Reference VolumeClassifier on one full bag (n, D) with a soft slice mask (n,) -> (C,) logits."""
    agg = model.aggregator
    h = agg.project(model.feature_norm(bag[None]))                     # (1, n, L)
    sc = agg.scores(h) + torch.log(soft_mask.clamp_min(1e-6))[None, None]
    a = torch.softmax(sc, dim=-1)                                       # (1, C, n)
    return model.head(a @ h)[0]


def finetune_scout_e2e(scout_path, ctx, cache_train, cache_val, teacher, k: int, out_dir, device,
                       epochs: int = 6, lr: float = 1e-4, batch: int = 8, tau: float = 0.5, kl_weight: float = 0.5,
                       seed: int = 0, log: Callable[[str], None] = say) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "scout.pt").is_file():
        log(f"V5 scout {out_dir} exists -- skipped")
        return out_dir / "scout.pt"
    torch.manual_seed(seed)
    scout: ScoutNet = load_scout(scout_path, device).train()
    import copy

    head = copy.deepcopy(ctx.reference[0].model).to(device).train()
    w = torch.from_numpy(ctx.train_prevalence() / ctx.train_prevalence().sum()).float().to(device)
    tr, va = ctx.split("train"), ctx.split("val")
    params = [{"params": scout.parameters(), "lr": lr}, {"params": head.parameters(), "lr": lr}]
    opt = torch.optim.AdamW(params, weight_decay=1e-2)
    y = torch.from_numpy(np.nan_to_num(tr.y, nan=0.0)).float()
    ym = torch.from_numpy(~np.isnan(tr.y))

    def score(rel):
        return torch.logsumexp(torch.log(w)[:, None] + F.log_softmax(rel.T, dim=1), dim=0)   # (n,)

    best, hist = -math.inf, []
    for ep in range(epochs):
        scout.train()
        head.train()
        perm = np.random.default_rng((seed, ep)).permutation(len(tr))
        tot, cnt = 0.0, 0
        for s0 in range(0, len(perm), batch):
            opt.zero_grad(set_to_none=True)
            for i in perm[s0:s0 + batch]:
                vid = tr.volume_ids[i]
                out = scout(torch.from_numpy(cache_train.volume(vid)).to(device))
                mask = relaxed_topk(score(out["rel"]), k, tau, noise=True)
                logits = masked_head_logits(head, torch.from_numpy(np.asarray(tr.bags[i], np.float32)).to(device), mask)
                bce = F.binary_cross_entropy_with_logits(logits[ym[i]], y[i].to(device)[ym[i]])
                t = torch.from_numpy(teacher["train"].attention(vid)).to(device).clamp_min(1e-8)
                kl = (t * (t.log() - F.log_softmax(out["rel"].T, 1))).sum(1).mean()
                ((bce + kl_weight * kl) / batch).backward()
                tot += float(bce.detach())
                cnt += 1
            torch.nn.utils.clip_grad_norm_(list(scout.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        auc = _val_auroc(scout, head, va, cache_val, k, score, device)
        hist.append({"epoch": ep + 1, "train_bce": tot / cnt, "val_macro_auroc_hard_topk": auc})
        improved = auc > best
        if improved:
            best = auc
            state = torch.load(scout_path, map_location="cpu", weights_only=True)
            state.update(model=scout.state_dict(), epoch=ep + 1, v5={"k": k, "val_macro_auroc": auc, "from": str(scout_path)})
            torch.save(state, out_dir / "scout.pt.tmp")
        log(f"  V5 epoch {ep + 1}: train BCE {tot / cnt:.4f}  val macro AUROC (hard top-{k}) {auc:.4f}{'  *best' if improved else ''}")
    (out_dir / "scout.pt.tmp").replace(out_dir / "scout.pt")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    return out_dir / "scout.pt"


@torch.no_grad()
def _val_auroc(scout, head, va, cache_val, k, score, device) -> float:
    scout.eval()
    head.eval()
    probs = []
    for i, vid in enumerate(va.volume_ids):
        out = scout(torch.from_numpy(cache_val.volume(vid)).to(device))
        s = score(out["rel"])
        mask = torch.zeros_like(s)
        mask[torch.topk(s, min(k, s.numel())).indices] = 1.0
        logits = masked_head_logits(head, torch.from_numpy(np.asarray(va.bags[i], np.float32)).to(device), mask)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return float(M.summary(va.y, np.stack(probs))["macro_auroc"])
