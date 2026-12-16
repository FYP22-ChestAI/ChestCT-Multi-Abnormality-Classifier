"""Loader for RAD-ChestCT volumes (Draelos et al., Zenodo 6406114).

Each ``.npz`` holds one array under key ``ct``: int16 HU, already resampled by the
dataset provider to 0.8 mm isotropic and clipped to [-1000, 1000] HU.

Axis order in the file is (superior->inferior, anterior->posterior, patient right->left),
i.e. the usual radiological display. Our convention (loader.py) is (Z, Y, X) in RAS+:
(inferior->superior, posterior->anterior, patient left->right). Every axis is reversed,
which is a z flip plus a 180-degree in-plane rotation (no mirror, handedness kept).
Checked on samples against the CT-RATE cache: liver side, spine/table side, lung apex
(docs/rad_chestct/a2_profile.md).

The [-1000, 1000] clip loses nothing the encoder sees: DALE-CT-2S clips its input to
[-997, 888] HU (configs/model/encoders/dale_ct_2s.yaml).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import Volume

RAD_SPACING_MM = 0.8
RAD_HU_CLIP = (-1000, 1000)


def load_rad_npz_volume(path: str | Path, volume_id: str | None = None) -> Volume:
    path = Path(path)
    with np.load(path) as z:
        raw = z["ct"]
    if raw.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3D array under 'ct', got shape {raw.shape}")
    hu = np.ascontiguousarray(raw[::-1, ::-1, ::-1]).astype(np.float32)
    return Volume(
        hu=hu,
        spacing=(RAD_SPACING_MM, RAD_SPACING_MM, RAD_SPACING_MM),
        orientation="RAS+",
        meta={
            "source_path": str(path),
            "volume_id": volume_id or path.name.split(".")[0],
            "format": "rad_npz",
            "provider_hu_clip": list(RAD_HU_CLIP),
        },
    )
