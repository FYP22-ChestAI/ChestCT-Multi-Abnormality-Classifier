"""Phase A2: profile sample RAD-ChestCT volumes and check they fit the CT-RATE pipeline.

For each sample .npz in data/rad_chestct/volumes (train/valid only by default):
  raw stats   -> shape, HU percentiles, share of voxels at the provider clip (-1000 / +1000)
  pipeline    -> run the unchanged CT-RATE preprocessing (configs/preprocessing.yaml) via the
                 rad_npz loader; record slices, crop shape, QC; save a montage
  encoder view-> HU distribution of body voxels after the DALE-CT-2S input clip [-997, 888]
The same "pipeline output" stats are computed for a random sample of CT-RATE cache volumes,
so the two datasets are compared in the same (cache) space.

Outputs go to outputs/rad_chestct/a2_profile/ (git-ignored). Nothing is written to data/cache.

    python scripts/rad_chestct/a2_profile.py --n-ctrate 60
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ct_preprocessing.config import load_config
from ct_preprocessing.pipeline import process_scan
from ct_preprocessing.quality import save_montage

VOL_DIR = Path("data/rad_chestct/volumes")
OUT = Path("outputs/rad_chestct/a2_profile")
ENC_CLIP = (-997.0, 888.0)   # configs/model/encoders/dale_ct_2s.yaml
BODY_HU = -500.0             # same threshold the crop uses
PCTS = [1, 5, 25, 50, 75, 95, 99]


def cache_stats(arr: np.ndarray) -> dict:
    """Stats of a preprocessed (K, 224, 224) int16 volume, as the encoder will see it."""
    a = arr.astype(np.float32)
    body = a > BODY_HU
    vals = np.clip(a[body], *ENC_CLIP)
    lung = (a > -950) & (a < -600)
    st = {
        "n_slices": int(arr.shape[0]),
        "body_fraction": float(body.mean()),          # how much of the 224x224 frame is body
        "lung_fraction": float(lung.mean()),
        "at_enc_low": float((a <= ENC_CLIP[0]).mean()),
        "at_enc_high": float((a >= ENC_CLIP[1]).mean()),
        "body_mean": float(vals.mean()),
        "body_std": float(vals.std()),
        "air_outside_mean": float(a[~body].mean()) if (~body).any() else float("nan"),
    }
    st.update({f"body_p{p}": float(v) for p, v in zip(PCTS, np.percentile(vals, PCTS))})
    # sharpness proxy: mean |Laplacian| inside the lungs (noise + reconstruction kernel)
    lap = np.abs(4 * a[:, 1:-1, 1:-1] - a[:, :-2, 1:-1] - a[:, 2:, 1:-1] - a[:, 1:-1, :-2] - a[:, 1:-1, 2:])
    st["lung_lap_mean"] = float(lap[lung[:, 1:-1, 1:-1]].mean()) if lung.any() else float("nan")
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ctrate", type=int, default=60)
    ap.add_argument("--include-test", action="store_true", help="also profile tst*.npz (off: test stays untouched)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "montages").mkdir(exist_ok=True)
    cfg = load_config()
    meta = pd.read_csv("data/rad_chestct/metadata/CT_Scan_Metadata_Complete_35747.csv", low_memory=False)
    meta = meta.set_index("NoteAcc_DEID")

    rows = []
    for f in sorted(VOL_DIR.glob("*.npz")):
        vid = f.stem
        if vid.startswith("tst") and not args.include_test:
            continue
        with np.load(f) as z:
            raw = z["ct"]
        r = {"dataset": "RAD-ChestCT", "volume_id": vid, "raw_shape": "x".join(map(str, raw.shape)),
             "raw_at_-1000": float((raw <= -1000).mean()), "raw_at_+1000": float((raw >= 1000).mean())}
        r.update({f"raw_p{p}": float(v) for p, v in zip(PCTS, np.percentile(raw[::2, ::4, ::4], PCTS))})
        m = meta.loc[vid]
        r.update(manufacturer=m.Manufacturer, kernel=m.ConvolutionKernel, slice_thickness=m.SliceThickness,
                 orig_slices=m.orig_numslices)
        res = process_scan(f, cfg.preprocess, volume_id=vid, qc_thresholds=cfg.qc, scan_format="rad_npz")
        if res.error:
            r["error"] = res.error
        else:
            r.update(qc_passed=res.qc.passed, qc_reasons=";".join(res.qc.reasons), qc_flags=";".join(res.qc.flags),
                     crop_shape="x".join(map(str, res.crop_shape)))
            r.update(cache_stats(res.hu))
            save_montage(res.hu, OUT / "montages" / f"{vid}.png")
            np.save(OUT / "montages" / f"{vid}_cache.npy", res.hu)  # small (~20 MB); for A3, deleted with outputs
        rows.append(r)
        print(vid, r.get("n_slices"), r.get("crop_shape"), r.get("qc_passed"), r.get("error", ""), flush=True)

    random.seed(0)
    ct_files = random.sample(sorted(Path("data/cache").glob("*.npy")), args.n_ctrate)
    for f in ct_files:
        meta_json = json.loads(f.with_suffix(".meta.json").read_text())
        r = {"dataset": "CT-RATE", "volume_id": f.stem, "crop_shape": meta_json["stats"].get("crop_shape")}
        r.update(cache_stats(np.load(f)))
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "profile.csv", index=False)
    num = [c for c in df.columns if c.startswith(("n_slices", "body_", "lung_", "at_enc", "air_"))]
    summary = df.groupby("dataset")[num].median().T
    summary.to_csv(OUT / "summary_median.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
