"""Phase 4 (error analysis) shared loaders: Phase-2 seed-ensemble predictions joined with CT-RATE metadata and reports.

Analysis runs on VALIDATION only (1,411 scans held out from the CT-RATE train pool); test is touched once, at the end.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa"
META = ROOT / "data/metadata"
REPORTS = META / "reports/dataset/radiology_text_reports"
OUT = ROOT / "outputs/phase4"


def labels() -> list[str]:
    cols = pd.read_csv(P2 / "seed0/predictions_val.csv", nrows=0).columns
    return [c[5:] for c in cols if c.startswith("prob_")]


def ensemble(split: str = "val", run_dir: Path = P2) -> pd.DataFrame:
    """Mean of the seeds' probabilities (aligned on volume_id) + true labels + kernel class."""
    if split == "val":
        files = sorted(run_dir.glob("seed*/predictions_val.csv"))
    else:
        files = sorted(run_dir.glob("seed*/eval/*__test/predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no {split} predictions under {run_dir}")
    frames = [pd.read_csv(f).set_index("volume_id").sort_index() for f in files]
    out = frames[0].copy()
    probs = [c for c in out.columns if c.startswith("prob_")]
    out[probs] = np.mean([f[probs].to_numpy() for f in frames], axis=0)
    out.attrs["seeds"] = len(frames)
    return out.reset_index()


def _age(x) -> float:
    m = re.match(r"(\d+)", str(x))
    return float(m.group(1)) if m else np.nan


def metadata(split: str = "val") -> pd.DataFrame:
    f = META / ("train_metadata.csv" if split == "val" else "validation_metadata.csv")
    m = pd.read_csv(f, low_memory=False)
    m["volume_id"] = m["VolumeName"].str.replace(".nii.gz", "", regex=False)
    m["age"] = m["PatientAge"].map(_age)
    m["xy_spacing"] = m["XYSpacing"].astype(str).str.extract(r"\[?\s*([0-9.]+)")[0].astype(float)
    keep = ["volume_id", "Manufacturer", "ManufacturerModelName", "PatientSex", "age", "ZSpacing", "NumberofSlices",
            "xy_spacing", "SliceThickness" if "SliceThickness" in m else "ZSpacing"]
    return m[[c for c in dict.fromkeys(keep)]]


def reports(split: str = "val") -> pd.DataFrame:
    f = REPORTS / ("train_reports.csv" if split == "val" else "validation_reports.csv")
    r = pd.read_csv(f)
    r["volume_id"] = r["VolumeName"].str.replace(".nii.gz", "", regex=False)
    r["text"] = (r["Findings_EN"].fillna("") + " " + r["Impressions_EN"].fillna("")).str.strip()
    return r[["volume_id", "text", "Findings_EN", "Impressions_EN"]]


_SIZE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm)\b", re.I)


def nodule_size_mm(text: str) -> float:
    """Largest size (mm) mentioned in a sentence that talks about a nodule; NaN if none."""
    best = np.nan
    for sent in re.split(r"(?<=[.;])\s+", str(text)):
        if "nodul" not in sent.lower():
            continue
        for v, u in _SIZE.findall(sent):
            mm = float(v.replace(",", ".")) * (10 if u.lower() == "cm" else 1)
            if mm < 80:                                  # ignore lesion/organ sizes that are clearly not nodules
                best = mm if np.isnan(best) else max(best, mm)
    return best


def joined(split: str = "val") -> tuple[pd.DataFrame, list[str]]:
    p = ensemble(split)
    df = p.merge(metadata(split), on="volume_id", how="left").merge(reports(split), on="volume_id", how="left")
    return df, labels()
