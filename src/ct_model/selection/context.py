"""Shared phase-3 inputs: the frozen reference system and its stored slice embeddings, per split.

    ctx = SelectionContext.open("outputs/experiments/<name>/<hash8>")   # the reference 5-seed full-slice heads
    ctx.split("val").bags[i]     (n_i, 1024) float16, every slice of volume i (the v2 embedding store)
    ctx.split("val").y           (V, C) labels (NaN = unknown)
    ctx.reference                the 5 trained seeds (ct_model.training.trainer.TrainedExperiment)

The encoder is frozen in phase 3, so every selector can be scored on stored embeddings: encoding K chosen slices
gives exactly those rows of the store (LoRA v2 leaves blocks 0-11 unchanged; the store holds the final output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..training.data import open_data
from ..training.trainer import TrainedExperiment, load_trained
from ..utils.log import say

SPLITS = ("train", "val", "test")


@dataclass
class SplitData:
    name: str
    volume_ids: list[str]
    patient_ids: np.ndarray
    kernel: np.ndarray
    y: np.ndarray
    bags: list[np.ndarray] = field(repr=False)

    def __len__(self) -> int:
        return len(self.volume_ids)

    @property
    def n_slices(self) -> dict[str, int]:
        return {v: int(b.shape[0]) for v, b in zip(self.volume_ids, self.bags)}

    def index(self) -> dict[str, int]:
        return {v: i for i, v in enumerate(self.volume_ids)}


@dataclass
class SelectionContext:
    reference_dir: Path
    reference: list[TrainedExperiment]
    label_names: list[str]
    data: object
    _splits: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, reference_dir: str | Path, device: str | torch.device = "cpu", seeds: int | None = None) -> "SelectionContext":
        reference_dir = Path(reference_dir)
        seed_dirs = sorted(p for p in reference_dir.glob("seed*") if (p / "run_info.json").is_file())
        if seeds is not None:
            seed_dirs = seed_dirs[:seeds]
        if not seed_dirs:
            raise FileNotFoundError(f"no finished seed runs under {reference_dir}")
        ref = [load_trained(d, device=device) for d in seed_dirs]
        names = ref[0].label_names
        data = open_data(ref[0].cfg, labels=names)
        return cls(reference_dir, ref, names, data)

    @property
    def cfg(self):
        return self.reference[0].cfg

    def split(self, name: str) -> SplitData:
        if name not in self._splits:
            ds = self.data.dataset(name, None, preload=False)
            say(f"  loading {len(ds)} {name} bags")
            bags = [np.array(ds.bag(i)) for i in range(len(ds))]
            self._splits[name] = SplitData(
                name, [r.volume_id for r in ds.records], np.array([r.patient_id for r in ds.records]),
                np.array([r.kernel_class for r in ds.records]), ds.labels(), bags)
        return self._splits[name]

    def train_prevalence(self) -> np.ndarray:
        return np.nanmean(self.split("train").y, axis=0)


def patient_folds(patient_ids: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per volume; all volumes of a patient share a fold (cross-fitting never leaks a patient)."""
    uniq = np.unique(patient_ids)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {p: int(i % n_folds) for i, p in zip(range(len(uniq)), uniq[perm])}
    return np.array([fold_of[p] for p in patient_ids])
