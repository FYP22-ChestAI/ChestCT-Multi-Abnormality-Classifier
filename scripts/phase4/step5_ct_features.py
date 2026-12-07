"""Phase 4, step 5a: hand-measured CT features per volume, straight from the HU cache (no model involved).

    python scripts/phase4/step5_ct_features.py [--workers 20] [--limit N]

Why: steps 1-3 say the weak findings are limited by the slice embedding. This step asks, finding by finding,
whether the IMAGE carries a measurable signal that the model does not use. Each feature group targets the
findings a radiologist (or a classical quantitative-CT tool) would measure it for:

  lung density (LAA-950/-910, HAA, dense fraction, percentiles; whole lung, z-thirds, anterior/posterior)
        -> emphysema, mosaic attenuation, fibrotic sequela, septal thickening, opacity, consolidation, atelectasis
  nodule candidates (compact dense blobs inside the lung, by diameter)          -> lung nodule
  mediastinum (between the lungs): soft tissue / fat / air / calcified blobs, width ratio
        -> lymphadenopathy, hiatal hernia (gas low in the mediastinum), coronary/arterial calcification,
           cardiomegaly, pericardial effusion
  pleural band (just outside the lung): fluid-density fraction                -> pleural effusion
  acquisition: in-plane pixel size after the 224 px stretch, z coverage, noise -> confounders

The cache is int16 HU, z at 1.5 mm, y/x stretched to 224 px (pixel size = crop extent / 224).
Writes outputs/phase4/step5/ct_features.csv (one row per volume, all splits).
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase4/step5"
MANIFESTS = sorted((ROOT / "data/runs/ctrate").glob("*/manifest.csv"))


def manifest() -> pd.DataFrame:
    m = pd.concat([pd.read_csv(f, low_memory=False) for f in MANIFESTS]).drop_duplicates("volume_id")
    m = m[m["qc_passed"].astype(bool) & m["split"].isin(["train", "val", "test"])]
    return m[["volume_id", "patient_id", "split", "npy_path", "spacing_z_mm", "spacing_y_mm", "spacing_x_mm", "crop_shape"]]


def _row_fill(mask2d: np.ndarray) -> np.ndarray:
    """Per row, everything between the leftmost and rightmost True pixel (a cheap per-slice 'hull' between the lungs)."""
    left = np.logical_or.accumulate(mask2d, axis=1)
    right = np.logical_or.accumulate(mask2d[:, ::-1], axis=1)[:, ::-1]
    return left & right


def lung_mask(v: np.ndarray) -> np.ndarray:
    air = v < -400
    lab, n = ndi.label(air)
    if n == 0:
        return np.zeros_like(air)
    border = np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    sizes = ndi.sum(air, lab, index=np.arange(1, n + 1))
    sizes[border[border > 0] - 1] = 0                          # outside air touches the in-plane border
    if sizes.max() == 0:
        return np.zeros_like(air)
    keep = np.nonzero(sizes >= 0.1 * sizes.max())[0] + 1         # both lungs (+ trachea); drops bowel / stomach gas
    lung = np.isin(lab, keep)
    for z in range(lung.shape[0]):                                # include vessels, nodules, dense patches inside the lung
        if lung[z].any():
            lung[z] = ndi.binary_fill_holes(lung[z])
    return lung


def _dens(h: np.ndarray, pre: str) -> dict:
    if h.size < 100:
        return {f"{pre}_{k}": np.nan for k in ("laa950", "laa910", "haa", "dense", "mean", "p15", "p85", "std")}
    return {f"{pre}_laa950": float((h < -950).mean()), f"{pre}_laa910": float((h < -910).mean()),
            f"{pre}_haa": float(((h >= -600) & (h <= -250)).mean()), f"{pre}_dense": float((h > -250).mean()),
            f"{pre}_mean": float(h.mean()), f"{pre}_p15": float(np.percentile(h, 15)),
            f"{pre}_p85": float(np.percentile(h, 85)), f"{pre}_std": float(h.std())}


def features(row) -> dict:
    v = np.load(ROOT / row.npy_path).astype(np.float32)
    cz, cy, cx = (int(s) for s in str(row.crop_shape).split("x"))
    dz, dy, dx = float(row.spacing_z_mm), cy * float(row.spacing_y_mm) / v.shape[1], cx * float(row.spacing_x_mm) / v.shape[2]
    vox = dz * dy * dx                                              # mm^3
    f = {"volume_id": row.volume_id, "px_y_mm": dy, "px_x_mm": dx, "z_extent_mm": v.shape[0] * dz}
    lung = lung_mask(v)
    zs = np.nonzero(lung.any((1, 2)))[0]
    f["lung_vol_l"] = float(lung.sum() * vox / 1e6)
    if len(zs) < 10 or f["lung_vol_l"] < 0.5:
        f["lung_ok"] = 0
        return f
    f["lung_ok"] = 1
    z0, z1 = zs[0], zs[-1] + 1
    f["lung_z_frac"] = (z1 - z0) / v.shape[0]                    # how much of the scan the lungs fill
    h = v[lung]
    f.update(_dens(h, "lung"))
    thirds = np.array_split(np.arange(z0, z1), 3)                 # index 0 = lowest z (feet side) in the cache
    for name, zz in zip(("low", "mid", "up"), thirds):
        f.update(_dens(v[zz][lung[zz]], f"lung_{name}"))
    yy = np.nonzero(lung.any((0, 2)))[0]
    ymid = (yy[0] + yy[-1]) // 2
    # RAS+ cache: row index grows towards ANTERIOR, so rows below ymid are the posterior (dependent) lung
    f.update(_dens(v[:, :ymid][lung[:, :ymid]], "lung_post"))
    f.update(_dens(v[:, ymid:][lung[:, ymid:]], "lung_ant"))
    f["lung_low_minus_up_laa950"] = f["lung_low_laa950"] - f["lung_up_laa950"]
    f["lung_post_minus_ant_mean"] = f["lung_post_mean"] - f["lung_ant_mean"]

    # nodule candidates: compact dense blobs inside the (1-voxel eroded) lung
    inner = ndi.binary_erosion(lung, iterations=1)
    dense = (v > -400) & inner
    lab, n = ndi.label(dense)
    cnt = {"nod_3_6": 0, "nod_6_10": 0, "nod_10_30": 0}
    dmax = 0.0
    if n:
        sl = ndi.find_objects(lab)
        sizes = np.bincount(lab.ravel())[1:]
        for i, s in enumerate(sl):
            vol = sizes[i] * vox
            d = (6 * vol / np.pi) ** (1 / 3)
            if d < 3 or d > 30:
                continue
            ext = np.array([(s[0].stop - s[0].start) * dz, (s[1].stop - s[1].start) * dy, (s[2].stop - s[2].start) * dx])
            if ext.max() / max(ext.min(), 1e-6) > 2.0 or vol / np.prod(ext) < 0.3:
                continue                                         # elongated or sparse: a vessel or airway wall
            cnt["nod_3_6" if d < 6 else "nod_6_10" if d < 10 else "nod_10_30"] += 1
            dmax = max(dmax, d)
    f.update(cnt)
    f["nod_n"] = sum(cnt.values())
    f["nod_dmax"] = dmax

    # mediastinum: per slice, between the lungs (row fill of the lung mask) minus the lung
    med = np.zeros_like(lung)
    for z in range(z0, z1):
        med[z] = _row_fill(lung[z])
    med &= ~ndi.binary_dilation(lung, iterations=1)
    mv = v[med]
    f["med_vol_ml"] = float(med.sum() * vox / 1e3)
    f["med_soft_frac"] = float(((mv > 0) & (mv < 100)).mean()) if mv.size else np.nan
    f["med_fat_frac"] = float(((mv > -200) & (mv < -50)).mean()) if mv.size else np.nan
    f["med_fluid_frac"] = float(((mv > -10) & (mv < 30)).mean()) if mv.size else np.nan
    f["med_p95"] = float(np.percentile(mv, 95)) if mv.size else np.nan   # high if contrast / dense calcium
    for name, zz in zip(("low", "mid", "up"), thirds):
        m3 = med[zz]
        vv = v[zz][m3]
        f[f"med_{name}_air_ml"] = float((vv < -800).sum() * vox / 1e3)
        f[f"med_{name}_soft_frac"] = float(((vv > 0) & (vv < 100)).mean()) if vv.size else np.nan
    # calcified blobs between the lungs (CT-RATE is non-contrast, so > 200 HU here is calcium or bone)
    calc = (v > 200) & med
    lab, n = ndi.label(calc)
    sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)
    small = sizes[(sizes >= 3) & (sizes * vox < 1000)] * vox      # >= 3 voxels (not noise); vertebrae / sternum are large
    f["calc_n"], f["calc_ml"] = int(len(small)), float(small.sum() / 1e3)
    f["calc_max_mm3"] = float(small.max()) if small.size else 0.0
    # widest gap between the lungs (heart level) vs the lungs' total width: a cardiothoracic-ratio proxy
    ratios, widths = [], []
    for z in thirds[1]:                                           # heart level: middle third, anterior rows only
        lx = np.nonzero(lung[z].any(0))[0]                        # (posterior recesses would span spine + liver)
        if len(lx) < 2:
            continue
        w = med[z, ymid:].sum(1).max() * dx
        ratios.append(w / ((lx[-1] - lx[0] + 1) * dx))
        widths.append(w)
    f["med_width_ratio"] = float(np.percentile(ratios, 90)) if ratios else np.nan
    f["med_width_mm"] = float(np.percentile(widths, 90)) if widths else np.nan

    # pleural band: up to ~5 px outside the lung, not mediastinum, inside the body
    body = v > -500
    band = ndi.binary_dilation(lung, iterations=5) & ~lung & ~med & body
    bv = v[band]
    f["pleura_fluid_frac"] = float(((bv > -10) & (bv < 40)).mean()) if bv.size else np.nan
    bp = v[:, :ymid][band[:, :ymid]]                              # posterior (dependent) band
    f["pleura_post_fluid_frac"] = float(((bp > -10) & (bp < 40)).mean()) if bp.size else np.nan

    # noise: HU std in subcutaneous fat-like voxels
    fat = (v > -150) & (v < -50) & body & ~med
    f["noise_fat_std"] = float(v[fat].std()) if fat.sum() > 100 else np.nan
    return f


def _safe(rec: dict):
    from types import SimpleNamespace
    row = SimpleNamespace(**rec)                                   # plain dicts pickle; itertuples rows do not
    try:
        return features(row)
    except Exception as e:                                         # noqa: BLE001 - one bad volume must not stop the run
        return {"volume_id": row.volume_id, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = manifest()
    out_f, parts = OUT / "ct_features.csv", OUT / "parts"
    parts.mkdir(exist_ok=True)
    old = sorted(parts.glob("part_*.csv"))
    done = set(pd.concat([pd.read_csv(f, usecols=["volume_id"]) for f in old])["volume_id"]) if old else set()
    todo = m[~m.volume_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(m)} volumes, {len(done)} done, {len(todo)} to do, {a.workers} workers", flush=True)
    rows = todo.to_dict("records")
    buf = []
    with Pool(a.workers) as pool:
        for i, f in enumerate(pool.imap_unordered(_safe, rows, chunksize=4), 1):
            buf.append(f)
            if len(buf) >= 200 or i == len(rows):
                pd.DataFrame(buf).to_csv(parts / f"part_{len(old):04d}_{i:06d}.csv", index=False)
                buf = []
                print(f"  {len(done) + i}/{len(m)}", flush=True)
    allf = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("part_*.csv"))]).drop_duplicates("volume_id")
    allf = m[["volume_id", "patient_id", "split"]].merge(allf, on="volume_id")
    allf.to_csv(out_f, index=False)
    print(f"{len(allf)} rows -> {out_f}; errors: {int(allf.get('error', pd.Series(dtype=str)).notna().sum())}, "
          f"lung not found: {int((allf.get('lung_ok', 1) == 0).sum())}")
    print("##### ct_features DONE", flush=True)


if __name__ == "__main__":
    main()
