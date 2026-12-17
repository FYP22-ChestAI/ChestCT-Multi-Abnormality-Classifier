"""Stage 2 (phase 3): after pass 1 has encoded K1 slices, decide where the other K2 go -- or stop.

    pass-1 heads   per-label ABMIL trained on the stage-1 bags (CROSS-FITTED on train, so the train-split
                   probabilities that drive training-time stage 2 are not over-confident)
    early exit     stop after pass 1 when at most ``m`` labels are near their threshold:
                   #{c : |logit p_c - logit t_c| < delta} <= m   (t_c: pass-1 max-F1 thresholds on val).
                   (Requiring all 18 labels to be confident never fires: measured 0 % of val scans even at
                   delta = 1.) (delta, m) is chosen on VAL: the highest exit rate whose exited scans keep >= ``agree``
                   (default 0.97, what uniform heads reach at K = 48) of the full-slice teacher's decisions.
    acquisition    a 2-layer transformer over the K1 (feature-normalised) embeddings + their z positions predicts,
                   per label, the share of the full-slice teacher's attention in each pass-1 cell (the slices
                   nearest each chosen one). Trained with KL to the cross-fitted teacher.
    allocation     cell weight = sum_c p_c (1 - p_c) * q_c(cell)  (uncertain labels drive it); K2 new slices by
                   D'Hondt over the cells, spread evenly inside each (geometry.add_by_mass).

policy: learned (acquisition network) | attention (pass-1 ABMIL attention mass) | uniform (even over cells)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..training import metrics as M
from ..utils.log import say
from .context import SelectionContext, patient_folds
from .geometry import add_by_mass, cell_mass, cells
from .heads import forward_bags, train_heads


class AcquisitionNet(nn.Module):
    def __init__(self, n_labels: int, in_dim: int = 1024, hidden: int = 256, layers: int = 2, heads: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
        self.pos = nn.Linear(1, hidden)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, 0.1, batch_first=True,
                                                                    norm_first=True), layers)
        self.out = nn.Linear(hidden, n_labels)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, K, D) feature-normalised, pos (B, K, 1) in [0, 1], mask (B, K) True = real -> logits (B, K, C)."""
        return self.out(self.enc(self.inp(x) + self.pos(pos), src_key_padding_mask=~mask))


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.masked_fill(~mask[..., None], -1e9), dim=1)


@dataclass
class StageOneBags:
    """Per split: the stage-1 indices of every volume (aligned with the context split order)."""
    indices: dict[str, list[np.ndarray]] = field(default_factory=dict)


def _acq_batch(bags, idx_list, ns, norm, device):
    k = max(len(i) for i in idx_list)
    x = torch.zeros(len(idx_list), k, bags[0].shape[1])
    pos = torch.zeros(len(idx_list), k, 1)
    m = torch.zeros(len(idx_list), k, dtype=torch.bool)
    for b, (bag, idx, n) in enumerate(zip(bags, idx_list, ns)):
        x[b, : len(idx)] = torch.from_numpy(np.asarray(bag[idx], np.float32))
        pos[b, : len(idx), 0] = torch.from_numpy(idx / max(n - 1, 1)).float()
        m[b, : len(idx)] = True
    x = (x.to(device) - norm.mean.to(device)) / norm.std.to(device)
    return x, pos.to(device), m.to(device)


def _cell_targets(att_list, idx_list, ns, k, n_labels):
    t = np.zeros((len(idx_list), k, n_labels), dtype=np.float32)
    for b, (att, idx, n) in enumerate(zip(att_list, idx_list, ns)):
        lo, hi = cells(idx, n)
        t[b, : len(idx)] = cell_mass(att, lo, hi).T
    return torch.from_numpy(t)


def train_acquisition(ctx: SelectionContext, teacher, stage1: StageOneBags, device, epochs: int = 25, lr: float = 1e-3,
                      batch: int = 64, jitter: int = 1, seed: int = 0, log: Callable[[str], None] = say,
                      init: dict | None = None) -> tuple[AcquisitionNet, dict]:
    """``init``: continue from these weights (they count as epoch 0)."""
    torch.manual_seed(seed)
    C = len(ctx.label_names)
    norm = ctx.reference[0].model.feature_norm.cpu()
    tr, va = ctx.split("train"), ctx.split("val")
    tr_att = [teacher["train"].attention(v) for v in tr.volume_ids]
    va_att = [teacher["val"].attention(v) for v in va.volume_ids]
    net = AcquisitionNet(C, in_dim=tr.bags[0].shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, hist = math.inf, None, []
    if init is not None:
        net.load_state_dict(init)
        best = acquisition_kl(net, ctx, "val", va_att, stage1, device)
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        hist.append({"epoch": 0, "val_kl": best})
        log(f"  acquisition epoch  0 val KL {best:.4f}  (start weights)")
    for ep in range(epochs):
        net.train()
        rng = np.random.default_rng((seed, ep))
        perm = rng.permutation(len(tr))
        for s in range(0, len(perm), batch):
            j = perm[s:s + batch]
            idx = [np.unique(np.clip(stage1.indices["train"][i] + rng.integers(-jitter, jitter + 1, len(stage1.indices["train"][i])),
                                     0, tr.bags[i].shape[0] - 1)) for i in j]
            ns = [tr.bags[i].shape[0] for i in j]
            x, pos, m = _acq_batch([tr.bags[i] for i in j], idx, ns, norm, device)
            tgt = _cell_targets([tr_att[i] for i in j], idx, ns, x.shape[1], C).to(device)
            logq = masked_log_softmax(net(x, pos, m), m)
            loss = (tgt * (tgt.clamp_min(1e-8).log() - logq)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        kl = acquisition_kl(net, ctx, "val", va_att, stage1, device)
        hist.append({"epoch": ep + 1, "val_kl": kl})
        if kl < best:
            best, best_state = kl, {k: v.detach().clone() for k, v in net.state_dict().items()}
        log(f"  acquisition epoch {ep + 1:2d} val KL {kl:.4f}{'  *' if kl == best else ''}")
    net.load_state_dict(best_state)
    return net.eval(), {"val_kl": best, "history": hist}


@torch.no_grad()
def predict_cell_mass(net: AcquisitionNet, ctx: SelectionContext, split: str, stage1: StageOneBags, device,
                      batch: int = 256) -> list[np.ndarray]:
    """Per volume (C, K1) predicted share of teacher attention per pass-1 cell."""
    norm = ctx.reference[0].model.feature_norm.cpu()
    d = ctx.split(split)
    out = []
    for s in range(0, len(d), batch):
        rows = range(s, min(s + batch, len(d)))
        idx = [stage1.indices[split][i] for i in rows]
        x, pos, m = _acq_batch([d.bags[i] for i in rows], idx, [d.bags[i].shape[0] for i in rows], norm, device)
        q = masked_log_softmax(net.eval()(x, pos, m), m).exp().cpu().numpy()
        out += [q[b, : len(ii)].T for b, ii in enumerate(idx)]
    return out


def acquisition_kl(net, ctx, split, att_list, stage1, device) -> float:
    q = predict_cell_mass(net, ctx, split, stage1, device)
    d = ctx.split(split)
    kls = []
    for att, qi, idx, bag in zip(att_list, q, stage1.indices[split], d.bags):
        lo, hi = cells(idx, bag.shape[0])
        t = np.clip(cell_mass(att, lo, hi), 1e-8, None)
        kls.append(float((t * (np.log(t) - np.log(np.clip(qi, 1e-8, None)))).sum(1).mean()))
    return float(np.mean(kls))


@dataclass
class PassOne:
    probs: dict[str, np.ndarray]
    attention: dict[str, list[np.ndarray]]     # (C, K1) pass-1 ABMIL attention per volume
    thresholds: np.ndarray


def pass_one(ctx: SelectionContext, stage1: StageOneBags, device, n_folds: int = 5, jitter: int = 1, seed: int = 0,
             splits=("train", "val", "test")) -> PassOne:
    """Pass-1 heads on stage-1 bags: cross-fitted for train, one model on all train for val / test."""
    tr, va = ctx.split("train"), ctx.split("val")
    names, C = ctx.label_names, len(ctx.label_names)

    def bag_fn(rows):
        def f(i, ep, rng):
            r = rows[i]
            idx = stage1.indices["train"][r]
            idx = np.unique(np.clip(idx + rng.integers(-jitter, jitter + 1, len(idx)), 0, tr.bags[r].shape[0] - 1))
            return tr.bags[r][idx]
        return f

    va_bags = [b[i] for b, i in zip(va.bags, stage1.indices["val"])]
    probs = {"train": np.zeros((len(tr), C), np.float32)}
    att = {"train": [None] * len(tr)}
    folds = patient_folds(tr.patient_ids, n_folds, seed)
    for f in range(n_folds):
        keep, held = np.nonzero(folds != f)[0], np.nonzero(folds == f)[0]
        say(f"  pass-1 heads, train fold {f + 1}/{n_folds}")
        model = train_heads(ctx.cfg, C, names, bag_fn(keep), tr.y[keep], va_bags, va.y, [tr.bags[i] for i in keep],
                            seed=seed + f, device=device)
        p, a = forward_bags(model, [tr.bags[i][stage1.indices["train"][i]] for i in held], device, attention=True)
        probs["train"][held] = p
        for i, ai in zip(held, a):
            att["train"][i] = ai
    say("  pass-1 heads, all train")
    full = train_heads(ctx.cfg, C, names, bag_fn(np.arange(len(tr))), tr.y, va_bags, va.y, tr.bags, seed=seed + 100, device=device)
    for split in splits:
        if split == "train":
            continue
        d = ctx.split(split)
        p, a = forward_bags(full, [b[i] for b, i in zip(d.bags, stage1.indices[split])], device, attention=True)
        probs[split], att[split] = p, a
    thresholds = M.max_f1_thresholds(va.y, probs["val"])
    return PassOne(probs, att, thresholds)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def exit_mask(probs: np.ndarray, thresholds: np.ndarray, delta: float, max_uncertain: int = 0) -> np.ndarray:
    """(V,) True = stop after pass 1: at most ``max_uncertain`` labels within ``delta`` logits of their threshold."""
    if not np.isfinite(delta):
        return np.zeros(len(probs), dtype=bool)
    t = np.where(np.isnan(thresholds), 0.5, thresholds)
    return (np.abs(_logit(probs) - _logit(t)[None]) < delta).sum(1) <= max_uncertain


def choose_gate(p1_val: np.ndarray, thresholds: np.ndarray, teacher_val_probs: np.ndarray, y_val: np.ndarray,
                agree: float = 0.97, deltas=(0.5, 1.0, 1.5, 2.0), max_uncertain=(0, 1, 2, 3, 4, 6),
                min_exited: int = 20) -> tuple[tuple[float, int], dict]:
    """(delta, m) with the highest val exit rate whose exited scans agree with the teacher's decisions on
    >= ``agree`` of labels (at least ``min_exited`` scans exited). (inf, 0) = never exit."""
    t_teacher = M.max_f1_thresholds(y_val, teacher_val_probs)
    dec_t = teacher_val_probs >= np.where(np.isnan(t_teacher), 0.5, t_teacher)[None]
    dec_1 = p1_val >= np.where(np.isnan(thresholds), 0.5, thresholds)[None]
    table, best, best_rate = {}, (math.inf, 0), 0.0
    for d in deltas:
        for m in max_uncertain:
            ex = exit_mask(p1_val, thresholds, d, m)
            rate = float(ex.mean())
            agreement = float((dec_t[ex] == dec_1[ex]).mean()) if ex.any() else 1.0
            table[f"{d}/{m}"] = {"exit_rate": rate, "agreement": agreement}
            if agreement >= agree and ex.sum() >= min_exited and rate > best_rate:
                best, best_rate = (d, m), rate
    return best, table


def stage_two(stage1: StageOneBags, split: str, ns: list[int], k2: int, probs: np.ndarray,
              cell_q: list[np.ndarray] | None, exit_: np.ndarray, policy: str,
              p1_att: list[np.ndarray] | None = None) -> list[np.ndarray]:
    out = []
    for i, (idx, n) in enumerate(zip(stage1.indices[split], ns)):
        if exit_[i] or k2 <= 0:
            out.append(np.asarray(idx))
            continue
        u = probs[i] * (1 - probs[i]) + 1e-4
        if policy == "learned":
            mass = u @ cell_q[i]
        elif policy == "attention":
            mass = u @ p1_att[i]
        elif policy == "uniform":
            lo, hi = cells(idx, n)
            mass = (hi - lo).astype(np.float64)
        else:
            raise ValueError(f"policy must be learned, attention or uniform, got {policy!r}")
        out.append(add_by_mass(idx, n, mass, k2))
    return out
