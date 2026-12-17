"""In-process MIL head training on stored embeddings, for the parts of phase 3 that need heads which are NOT the
final, recorded result: the cross-fitted teacher (fold heads) and the pass-1 heads of the two-stage selectors.
Final heads for every selector go through the normal trainer (scripts/model/train_mil.py with a selection file),
so they get the usual records, ledgers and clinical report.

The recipe mirrors ct_model.training.trainer.train_experiment: FeatureNorm on train slices, head bias = train
prevalence, AdamW (decay on matrices only), linear warm-up then cosine, gradient clipping, best epoch on val
macro AUROC.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from ..models.volume_classifier import VolumeClassifier
from ..registry import LOSSES
from ..training import metrics as M
from ..training.config import ExperimentConfig
from ..training.trainer import _param_groups, build_model, lr_factor

BagFn = Callable[[int, int, np.random.Generator], np.ndarray]   # (volume index, epoch, rng) -> (k, D) bag


def _batch(bags: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(b.shape[0] for b in bags)
    x = torch.zeros(len(bags), n, bags[0].shape[1])
    m = torch.zeros(len(bags), n, dtype=torch.bool)
    for i, b in enumerate(bags):
        x[i, : b.shape[0]] = torch.from_numpy(np.asarray(b, dtype=np.float32))
        m[i, : b.shape[0]] = True
    return x, m


@torch.no_grad()
def forward_bags(model: VolumeClassifier, bags: list[np.ndarray], device, batch_size: int = 64,
                 attention: bool = False) -> tuple[np.ndarray, list[np.ndarray] | None]:
    """(probs (V, C), per-volume attention (C, k_i) or None) for a list of bags."""
    model.eval()
    probs, atts = [], []
    for s in range(0, len(bags), batch_size):
        chunk = bags[s:s + batch_size]
        x, m = _batch(chunk)
        out = model(x.to(device), m.to(device))
        probs.append(torch.sigmoid(out.logits).float().cpu().numpy())
        if attention:
            a = out.attention.float().cpu().numpy()
            a = a if a.ndim == 3 else a[:, None]
            atts += [a[i, :, : b.shape[0]] for i, b in enumerate(chunk)]
    return np.concatenate(probs), (atts if attention else None)


def train_heads(cfg: ExperimentConfig, n_labels: int, label_names: list[str], train_bag: BagFn, y_train: np.ndarray,
                val_bags: list[np.ndarray], y_val: np.ndarray, norm_bags: list[np.ndarray], seed: int,
                device, epochs: int | None = None, log: Callable[[str], None] | None = None,
                init: dict | None = None, lr: float | None = None) -> VolumeClassifier:
    """Train one seed. ``train_bag(i, epoch, rng)`` gives volume i's bag for that epoch (selection + jitter);
    ``norm_bags`` fit FeatureNorm (normally the full train bags, as the reference).
    ``init``: continue from these weights instead (their FeatureNorm is kept; they count as epoch 0)."""
    torch.manual_seed(seed)
    o = cfg.optim
    epochs = epochs or o.max_epochs
    model = build_model(cfg, norm_bags[0].shape[1], label_names)
    if init is None:
        model.feature_norm.fit(norm_bags)
        model.head.init_prior(np.nanmean(y_train, axis=0))
    else:
        model.load_state_dict(init)
    model.to(device)
    loss_fn = LOSSES.build(cfg.loss, train_labels=y_train).to(device)
    opt = torch.optim.AdamW(_param_groups(model, o.weight_decay), lr=lr or o.lr)
    n = len(y_train)
    spe = math.ceil(n / o.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, round(o.warmup_epochs * spe), spe * epochs))
    yt = torch.from_numpy(np.nan_to_num(y_train, nan=0.0).astype(np.float32))
    ym = torch.from_numpy(~np.isnan(y_train))
    best, best_state = -math.inf, None
    if init is not None:
        best = M.summary(y_val, forward_bags(model, val_bags, device)[0])["macro_auroc"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if log:
            log(f"    epoch  0 val macro AUROC {best:.4f}  (start weights)")
    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng((seed, ep))
        perm = rng.permutation(n)
        for s in range(0, n, o.batch_size):
            j = perm[s:s + o.batch_size]
            x, m = _batch([train_bag(int(i), ep, rng) for i in j])
            loss = loss_fn(model(x.to(device), m.to(device)).logits, yt[j].to(device), ym[j].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if o.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), o.grad_clip)
            opt.step()
            sched.step()
        p, _ = forward_bags(model, val_bags, device)
        auc = M.summary(y_val, p)["macro_auroc"]
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if log:
            log(f"    epoch {ep + 1:2d} val macro AUROC {auc:.4f}{'  *' if auc == best else ''}")
    model.load_state_dict(best_state)
    return model.eval()
