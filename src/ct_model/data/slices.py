"""Which slices of a volume a model sees.

Phase 1 (frozen encoder, precomputed embeddings) uses ``all``: stage 2 encodes every slice once and
stage 3 can still subsample the bag. The other modes exist for phase 2 (LoRA), where gradients flow
through the encoder and a 16 GB GPU cannot hold ViT-L activations for ~230 slices per volume, and for
phase 3 (slice selection), where a selector decides which slices are encoded at all:

    all        every slice
    stride     every ``stride``-th slice (1.5 mm cache spacing -> stride 2 = 3 mm)
    uniform_k  ``k`` slices evenly spread along the body axis (deterministic: validation / test)
    random_k   ``k`` slices, one drawn at random from each of ``k`` equal segments (training: keeps
               full body-axis coverage while varying the slices every epoch)
    selected   the slices a phase-3 selector chose for this volume, read from a selection file
               (ct_model.selection.selection_file; ``selection`` = its path). ``jitter`` moves every
               chosen slice by a random offset in [-jitter, +jitter] (training augmentation only).

Indices are always returned sorted (and unique), so slice order (foot -> head, as in the cache) is
preserved.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MODES = ("all", "stride", "uniform_k", "random_k", "selected")
DETERMINISTIC_MODES = ("all", "stride", "uniform_k", "selected")  # allowed for val / test (with jitter 0)


@dataclass(frozen=True)
class SliceSampler:
    mode: str = "all"
    stride: int = 1
    k: int | None = None
    selection: str | None = None   # mode "selected": path of the selection file
    jitter: int = 0                # mode "selected": +- slices of random shift (training only)

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"slice sampler mode must be one of {list(_MODES)}, got {self.mode!r}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.mode in ("uniform_k", "random_k") and (self.k is None or self.k < 1):
            raise ValueError(f"mode {self.mode} needs k >= 1, got {self.k}")
        if self.mode == "selected" and not self.selection:
            raise ValueError("mode selected needs selection: <path of a selection file>")
        if self.jitter < 0 or (self.jitter and self.mode != "selected"):
            raise ValueError(f"jitter must be >= 0 and is only for mode selected, got {self.jitter} with {self.mode}")

    @property
    def deterministic(self) -> bool:
        return self.mode in DETERMINISTIC_MODES and self.jitter == 0

    def __call__(self, n_slices: int, rng: np.random.Generator | None = None,
                 volume_id: str | None = None) -> np.ndarray:
        if n_slices < 1:
            raise ValueError(f"a volume needs at least one slice, got {n_slices}")
        if self.mode == "all":
            return np.arange(n_slices)
        if self.mode == "stride":
            return np.arange(0, n_slices, self.stride)
        if self.mode == "selected":
            if volume_id is None:
                raise ValueError("mode selected needs the volume_id")
            from ..selection.selection_file import load_selection  # lazy: data does not depend on selection

            idx = load_selection(self.selection).indices(volume_id)
            if idx.size and (idx.min() < 0 or idx.max() >= n_slices):
                raise ValueError(f"selection {self.selection} has indices outside 0..{n_slices - 1} for {volume_id}")
            if self.jitter:
                rng = rng if rng is not None else np.random.default_rng()
                idx = np.clip(idx + rng.integers(-self.jitter, self.jitter + 1, idx.size), 0, n_slices - 1)
            return np.unique(idx)
        if n_slices <= self.k:
            return np.arange(n_slices)
        edges = np.linspace(0, n_slices, self.k + 1)
        if self.mode == "uniform_k":
            return np.floor((edges[:-1] + edges[1:]) / 2).astype(np.int64)
        rng = rng if rng is not None else np.random.default_rng()
        lo, hi = np.ceil(edges[:-1]).astype(np.int64), np.ceil(edges[1:]).astype(np.int64)
        return lo + (rng.random(self.k) * (hi - lo)).astype(np.int64)
