"""The teacher: where the full-slice model looks, per label, for every volume (phase-3 training targets).

* val / test: the reference 5-seed ensemble on every slice -- mean per-label attention (C, n) and probabilities.
* train: CROSS-FITTED. Train patients are split into ``n_folds`` folds; each fold's attention comes from heads
  trained (on all slices) without that fold, so the targets are not the over-confident in-sample attention.

Saved as ``teacher.npz``: for each split ``<split>_volume_ids``, ``<split>_offsets`` (V+1), ``<split>_att``
(C, M) float16 over all slices concatenated, ``<split>_probs`` (V, C); train also ``train_fold`` (V,).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.log import say
from .context import SelectionContext, patient_folds
from .heads import forward_bags, train_heads


@dataclass
class TeacherSplit:
    volume_ids: np.ndarray
    offsets: np.ndarray
    att: np.ndarray
    probs: np.ndarray
    fold: np.ndarray | None = None

    def __post_init__(self) -> None:
        self._pos = {str(v): i for i, v in enumerate(self.volume_ids)}

    def attention(self, volume_id: str) -> np.ndarray:
        """(C, n) per-label attention over every slice (each row sums to 1)."""
        i = self._pos[volume_id]
        return self.att[:, self.offsets[i]:self.offsets[i + 1]].astype(np.float32)

    def prob(self, volume_id: str) -> np.ndarray:
        return self.probs[self._pos[volume_id]]


def _pack(atts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.concatenate([[0], np.cumsum([a.shape[1] for a in atts])]).astype(np.int64)
    return offsets, np.concatenate(atts, axis=1).astype(np.float16)


def ensemble_outputs(models, bags, device) -> tuple[np.ndarray, list[np.ndarray]]:
    P, A = 0, None
    for m in models:
        p, a = forward_bags(m, bags, device, attention=True)
        P = P + p
        A = a if A is None else [x + y for x, y in zip(A, a)]
    return P / len(models), [x / len(models) for x in A]


def export_teacher(ctx: SelectionContext, out: str | Path, device, n_folds: int = 5, fold_seed: int = 0,
                   splits=("train", "val", "test")) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays, info = {}, {"reference": str(ctx.reference_dir), "seeds": len(ctx.reference), "n_folds": n_folds}
    ref_models = [t.model.to(device) for t in ctx.reference]
    for split in splits:
        if split == "train":
            continue
        d = ctx.split(split)
        say(f"teacher {split}: {len(d)} volumes, {len(ref_models)}-seed ensemble on every slice")
        probs, atts = ensemble_outputs(ref_models, d.bags, device)
        arrays[f"{split}_volume_ids"] = np.array(d.volume_ids)
        arrays[f"{split}_offsets"], arrays[f"{split}_att"] = _pack(atts)
        arrays[f"{split}_probs"] = probs.astype(np.float32)
    if "train" in splits:
        tr, va = ctx.split("train"), ctx.split("val")
        folds = patient_folds(tr.patient_ids, n_folds, fold_seed)
        probs = np.zeros((len(tr), len(ctx.label_names)), dtype=np.float32)
        atts: list[np.ndarray | None] = [None] * len(tr)
        for f in range(n_folds):
            keep = np.nonzero(folds != f)[0]
            held = np.nonzero(folds == f)[0]
            say(f"teacher train fold {f + 1}/{n_folds}: heads on {len(keep)} volumes, attention for {len(held)}")
            model = train_heads(ctx.cfg, len(ctx.label_names), ctx.label_names,
                                lambda i, ep, rng, keep=keep: tr.bags[keep[i]], tr.y[keep], va.bags, va.y,
                                [tr.bags[i] for i in keep], seed=f, device=device)
            p, a = forward_bags(model, [tr.bags[i] for i in held], device, attention=True)
            probs[held] = p
            for i, ai in zip(held, a):
                atts[i] = ai
        arrays["train_volume_ids"] = np.array(tr.volume_ids)
        arrays["train_offsets"], arrays["train_att"] = _pack(atts)
        arrays["train_probs"] = probs
        arrays["train_fold"] = folds
    arrays["info"] = np.array(json.dumps(info))
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    say(f"teacher written to {out}")
    return out


def load_teacher(path: str | Path) -> dict[str, TeacherSplit]:
    z = np.load(path, allow_pickle=False)
    out = {}
    for split in ("train", "val", "test"):
        if f"{split}_volume_ids" in z:
            out[split] = TeacherSplit(z[f"{split}_volume_ids"].astype(str), z[f"{split}_offsets"], z[f"{split}_att"],
                                      z[f"{split}_probs"], z[f"{split}_fold"] if f"{split}_fold" in z else None)
    return out
