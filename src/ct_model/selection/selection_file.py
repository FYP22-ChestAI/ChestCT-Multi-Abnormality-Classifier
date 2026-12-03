"""A selection file: which slices of every volume a selector chose (phase 3).

One ``.npz`` per (selector, budget): every volume of every split the selector ran on, with a variable
number of slice indices per volume (two-stage selectors with an early exit keep fewer).

    volume_ids  (V,)    str
    offsets     (V+1,)  int64   indices of volume v are indices[offsets[v]:offsets[v+1]]
    indices     (M,)    int32   sorted, unique, 0-based slice positions in the HU cache / embedding store
    n_slices    (V,)    int32   the volume's slice count (a check against the store)
    meta        ()      str     JSON: selector, its parameters, budget, cost per volume, created

The training pipeline reads it through ``SliceSampler(mode="selected", selection=<path>)``; the config hash
covers the file's sha256, so a changed selection is a new run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass
class Selection:
    volume_ids: np.ndarray
    offsets: np.ndarray
    flat: np.ndarray
    n_slices: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._pos = {str(v): i for i, v in enumerate(self.volume_ids)}

    def __len__(self) -> int:
        return len(self.volume_ids)

    def __contains__(self, volume_id: str) -> bool:
        return volume_id in self._pos

    def indices(self, volume_id: str) -> np.ndarray:
        try:
            v = self._pos[volume_id]
        except KeyError:
            raise KeyError(f"volume {volume_id} is not in selection {self.meta.get('selector', '?')} "
                           f"({len(self)} volumes)") from None
        return self.flat[self.offsets[v]:self.offsets[v + 1]].astype(np.int64)

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {str(v): self.indices(str(v)) for v in self.volume_ids}


def build_selection(chosen: dict[str, np.ndarray], n_slices: dict[str, int], meta: dict | None = None) -> Selection:
    ids = sorted(chosen)
    arrays = []
    for v in ids:
        idx = np.unique(np.asarray(chosen[v], dtype=np.int64))
        n = int(n_slices[v])
        if idx.size == 0:
            raise ValueError(f"selection for {v} is empty")
        if idx.min() < 0 or idx.max() >= n:
            raise ValueError(f"selection for {v} has indices outside 0..{n - 1}: {idx.min()}..{idx.max()}")
        arrays.append(idx)
    offsets = np.concatenate([[0], np.cumsum([a.size for a in arrays])]).astype(np.int64)
    return Selection(np.array(ids), offsets, np.concatenate(arrays).astype(np.int32),
                     np.array([n_slices[v] for v in ids], dtype=np.int32), dict(meta or {}))


def save_selection(sel: Selection, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, volume_ids=sel.volume_ids.astype(str), offsets=sel.offsets, indices=sel.flat,
             n_slices=sel.n_slices, meta=np.array(json.dumps(sel.meta, sort_keys=True)))
    tmp.replace(path)
    load_selection.cache_clear()
    return path


@lru_cache(maxsize=64)
def _load(path: str, mtime: float) -> Selection:
    with np.load(path, allow_pickle=False) as z:
        return Selection(z["volume_ids"].astype(str), z["offsets"], z["indices"], z["n_slices"],
                         json.loads(str(z["meta"])))


def load_selection(path: str | Path) -> Selection:
    """Cached by (path, modification time): every dataset item looks a volume up in it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no selection file {p} -- run scripts/model/select_slices.py first")
    return _load(str(p.resolve()), p.stat().st_mtime)


load_selection.cache_clear = _load.cache_clear  # type: ignore[attr-defined]
