"""The scout's input: every slice of every volume at ``size`` px (default 64), windowed and stored as uint8.

Built once from the HU cache (224 px int16): clip to DALE's HU window [-997, 888], scale to 0..255, area-downsample.
One packed file per split, so the scout reads a volume as one contiguous block:

    <dir>/scout<size>_<split>.u8       (M, size, size) uint8, all slices of all volumes concatenated
    <dir>/scout<size>_<split>.json     volume_ids, offsets (V+1)

At 64 px a slice is 4 KB (the HU cache slice is 98 KB); the cost of computing this input at inference is part of
the scout's measured cost.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.datasets import HUVolumeDataset
from ..data.volumes import VolumeRecord
from ..utils.log import say

HU_LO, HU_HI = -997.0, 888.0


def to_scout(hu: torch.Tensor, size: int = 64) -> torch.Tensor:
    """(n, H, W) int16 HU -> (n, size, size) uint8: window, scale, area-downsample."""
    x = ((hu.float().clamp(HU_LO, HU_HI) - HU_LO) / (HU_HI - HU_LO))[:, None]
    x = F.interpolate(x, size=(size, size), mode="area")[:, 0]
    return (x * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)


class ScoutCache:
    def __init__(self, folder: str | Path, split: str, size: int = 64):
        self.folder, self.split, self.size = Path(folder), split, size
        meta = json.loads(self.meta_path.read_text())
        self.volume_ids = meta["volume_ids"]
        self.offsets = np.asarray(meta["offsets"], dtype=np.int64)
        self._pos = {v: i for i, v in enumerate(self.volume_ids)}
        self.data = np.memmap(self.data_path, dtype=np.uint8, mode="r", shape=(int(self.offsets[-1]), size, size))

    @property
    def data_path(self) -> Path:
        return self.folder / f"scout{self.size}_{self.split}.u8"

    @property
    def meta_path(self) -> Path:
        return self.folder / f"scout{self.size}_{self.split}.json"

    def __contains__(self, volume_id: str) -> bool:
        return volume_id in self._pos

    def volume(self, volume_id: str) -> np.ndarray:
        i = self._pos[volume_id]
        return np.asarray(self.data[self.offsets[i]:self.offsets[i + 1]])


def build_scout_cache(records: list[VolumeRecord], folder: str | Path, split: str, size: int = 64,
                      device: str | torch.device = "cpu", workers: int = 8) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / f"scout{size}_{split}.json"
    if meta_path.is_file():
        say(f"scout cache {meta_path} exists -- skipped")
        return meta_path
    offsets = np.concatenate([[0], np.cumsum([r.n_slices for r in records])]).astype(np.int64)
    data_path = folder / f"scout{size}_{split}.u8"
    out = np.memmap(data_path, dtype=np.uint8, mode="w+", shape=(int(offsets[-1]), size, size))
    loader = DataLoader(HUVolumeDataset(records), batch_size=None, shuffle=False, num_workers=workers)
    for k, item in enumerate(loader):
        if item["error"]:
            raise RuntimeError(f"{item['volume_id']}: {item['error']}")
        i = item["index"]
        out[offsets[i]:offsets[i + 1]] = to_scout(item["hu"].to(device), size).cpu().numpy()
        if (k + 1) % 500 == 0:
            say(f"  scout cache {split}: {k + 1}/{len(records)} volumes")
    out.flush()
    del out
    meta_path.write_text(json.dumps({"volume_ids": [r.volume_id for r in records], "offsets": offsets.tolist(),
                                     "size": size, "hu_window": [HU_LO, HU_HI]}))
    say(f"scout cache {split}: {len(records)} volumes, {offsets[-1]} slices -> {data_path}")
    return meta_path
