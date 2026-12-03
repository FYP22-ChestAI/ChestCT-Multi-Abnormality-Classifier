"""The dataset the models were trained and evaluated on: one row per usable scan (train / val / test), with
its kernel, scanner, patient, size and the 18 report labels; and the three views of a scan for the viewer.

The scans are those of a trained model's data run (``VolumeExplainer.data``), so the counts are exactly what
training and evaluation used (scans that failed QC or have no embeddings are not in it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.scan import radiological

SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}
VIEWS = ("Axial", "Coronal", "Sagittal")
_META = ["volume_id", "manufacturer", "ManufacturerModelName", "PatientSex", "PatientAge", "kernel",
         "spacing_z_mm", "spacing_y_mm", "spacing_x_mm", "crop_shape"]


def _age(text) -> float:
    """DICOM age ``083Y`` -> 83.0 (months / weeks / days are converted to years)."""
    text = str(text).strip().upper()
    if len(text) < 2 or not text[:-1].isdigit():
        return np.nan
    return int(text[:-1]) / {"Y": 1, "M": 12, "W": 52, "D": 365}.get(text[-1], np.nan)


def table(explainer) -> pd.DataFrame:
    """One row per usable scan: volume_id, patient_id, split, kernel (class), kernel_name, manufacturer,
    scanner, sex, age, n_slices, z/y/x extent in mm, npy_path, n_findings, and a 0/1/NaN column per finding."""
    run = explainer.data.run
    parts = getattr(run, "parts", (run,))
    meta = pd.concat([pd.read_csv(p.manifest_path, usecols=lambda c: c in _META or c.startswith("label_"),
                                  low_memory=False) for p in parts]).drop_duplicates("volume_id").set_index("volume_id")
    names = [c[len("label_"):] for c in meta.columns if c.startswith("label_")]
    rows = []
    for split in SPLITS:
        for vid in explainer.volume_ids(split):
            rec = explainer.record(vid)
            rows.append({"volume_id": vid, "patient_id": rec.patient_id, "split": rec.split,
                         "kernel_class": rec.kernel_class, "n_slices": rec.n_slices, "npy_path": str(rec.npy_path)})
    out = pd.DataFrame(rows).set_index("volume_id").join(meta, how="left")
    out = out.rename(columns={"kernel": "kernel_name"}).rename(columns={"kernel_class": "kernel"})
    crop = out["crop_shape"].astype(str).str.split("x", expand=True)
    out["z_mm"] = out["n_slices"] * out["spacing_z_mm"]
    out["y_mm"] = pd.to_numeric(crop[1], errors="coerce") * out["spacing_y_mm"] if crop.shape[1] > 2 else np.nan
    out["x_mm"] = pd.to_numeric(crop[2], errors="coerce") * out["spacing_x_mm"] if crop.shape[1] > 2 else np.nan
    out = out.rename(columns={"ManufacturerModelName": "scanner", "PatientSex": "sex"})
    out = out.rename(columns={f"label_{n}": n for n in names})
    out["age"] = out.pop("PatientAge").map(_age)
    out["n_findings"] = out[names].fillna(0).sum(axis=1).astype(int)
    out.attrs["findings"] = names
    out.attrs["run"] = run.name
    return out.reset_index()


def plane(hu: np.ndarray, view: str, index: int) -> np.ndarray:
    """One 2-D image of a (Z, Y, X) RAS+ cache in the usual radiological orientation:
    axial: anterior up, patient's right on the left; coronal: head up, patient's right on the left;
    sagittal: head up, anterior on the left."""
    if view == "Axial":
        return radiological(hu[index])
    if view == "Coronal":   # fixed row (posterior -> anterior), image (Z, X)
        return np.asarray(hu[:, index, :])[::-1, ::-1]
    return np.asarray(hu[:, :, index])[::-1, ::-1]  # sagittal: fixed column (patient's left -> right), image (Z, Y)


def plane_count(shape: tuple[int, int, int], view: str) -> int:
    return shape[{"Axial": 0, "Coronal": 1, "Sagittal": 2}[view]]


def display_size(row: pd.Series, view: str, longest: int = 512) -> tuple[int, int]:
    """(width, height) in pixels with the scan's real proportions (the cache stretches every slice to 224 x 224)."""
    z, y, x = (float(row.get(k, np.nan)) for k in ("z_mm", "y_mm", "x_mm"))
    w, h = {"Axial": (x, y), "Coronal": (x, z), "Sagittal": (y, z)}[view]
    if not (np.isfinite(w) and np.isfinite(h)) or w <= 0 or h <= 0:
        return longest, longest
    scale = longest / max(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))


def findings_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Per finding and split: scans with the finding and their share of the split's labelled scans."""
    names = data.attrs["findings"]
    rows = []
    for split, group in data.groupby("split"):
        for n in names:
            known = group[n].notna()
            pos = int((group[n] == 1).sum())
            rows.append({"finding": n, "split": split, "scans": pos,
                         "prevalence": pos / known.sum() if known.any() else np.nan})
    return pd.DataFrame(rows)


def cooccurrence(data: pd.DataFrame) -> pd.DataFrame:
    """P(column | row) over all scans: of the scans with the row finding, the share with the column finding."""
    y = data[data.attrs["findings"]].fillna(0).to_numpy(dtype=float)
    both = y.T @ y
    with np.errstate(invalid="ignore", divide="ignore"):
        share = both / np.diag(both)[:, None]
    return pd.DataFrame(share, index=data.attrs["findings"], columns=data.attrs["findings"])


def exists(path: str) -> bool:
    return Path(path).is_file()
