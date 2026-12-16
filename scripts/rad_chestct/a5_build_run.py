"""Phase A5: build the RAD-ChestCT run manifest the model code reads (source radchestct, run a5).

One row per volume cached in data/rad_chestct/cache: ids, split, slices, QC, kernel class, scanner,
the pre-specified subgroups (A2), and the 18 label_* columns of the label mapping (A4; excluded labels
are empty). Rebuild it whenever more volumes are cached; the model code records the manifest's sha256.

    python scripts/rad_chestct/a5_build_run.py --labels v1
    python scripts/rad_chestct/a5_build_run.py --run a6_f25_d0 --train-keys <ids.txt> --val-keys <ids.txt>   (A6)

--train-keys / --val-keys restrict the train / val rows to those volume ids (A6 data fractions, the val300
sample); every listed volume must be cached. Test rows are always every cached test volume.

Writes data/rad_chestct/runs/radchestct/a5/manifest.csv (git-ignored) and the cache record
(fingerprint) of data/rad_chestct/cache, which the embedding store is keyed on.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from ct_preprocessing.cache_record import ensure_cache_matches
from ct_preprocessing.config import load_config

DATA_CONFIG = "configs/rad_chestct/data.yaml"
SPLIT = {"trn": "train", "val": "val", "tst": "test"}
LABEL_FILE = {"train": "train", "val": "valid", "test": "test"}

# Reconstruction-kernel class of every kernel in the 3,630 accessible scans (A2/A3): GE BONE / LUNG and
# Siemens B70f / B80f are sharp; GE STANDARD / SOFT and Siemens B30f-B45f, Br40d, Bv40d, I30f/I31f are soft.
SHARP_KERNELS = {"BONE", "LUNG", "B70f", "B80f"}


def kernel_name(raw: str) -> str:
    m = re.match(r"\[\s*'([^']+)'", str(raw))
    return m.group(1) if m else str(raw).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="v1", help="label-mapping version (data/rad_chestct/labels/<v>/)")
    ap.add_argument("--run", default="a5")
    ap.add_argument("--train-keys", help="file of train volume ids to keep (default: every cached train volume)")
    ap.add_argument("--val-keys", help="file of val volume ids to keep (default: every cached val volume)")
    args = ap.parse_args()
    keep = {split: set(Path(f).read_text().split()) for split, f in (("train", args.train_keys), ("val", args.val_keys)) if f}

    cfg = load_config(DATA_CONFIG)
    cache = Path(cfg.paths.cache_dir)
    ensure_cache_matches(cache, cfg.preprocess, allow_new_settings=True)

    meta = pd.read_csv(Path(cfg.paths.metadata_dir) / "CT_Scan_Metadata_Complete_35747.csv", low_memory=False)
    meta = meta.set_index("NoteAcc_DEID")
    rows = []
    for f in sorted(cache.glob("*.meta.json")):
        vid = f.name.removesuffix(".meta.json")
        st = json.loads(f.read_text())["stats"]
        m = meta.loc[vid]
        k = kernel_name(m.ConvolutionKernel)
        rows.append({
            "volume_id": vid, "patient_id": m.MRN_DEID, "scan_id": vid, "split": SPLIT[vid[:3]],
            "subset": m.Subset_Assigned, "n_slices": st["n_slices"], "qc_passed": st["qc_passed"],
            "crop_shape": st["crop_shape"], "manufacturer": m.Manufacturer, "kernel": k,
            "kernel_class": "sharp" if k in SHARP_KERNELS else "soft",
            "slice_thickness": pd.to_numeric(m.SliceThickness, errors="coerce"),
            "z_extent_mm": float(m.final_numslices) * 0.8,
        })
    man = pd.DataFrame(rows)
    for split, ids in keep.items():
        missing = ids - set(man.volume_id)
        if missing:
            raise SystemExit(f"{len(missing)} listed {split} volumes are not cached yet (e.g. {sorted(missing)[0]})")
        man = man[(man.split != split) | man.volume_id.isin(ids)]
    man = man.reset_index(drop=True)
    man["thick_slices"] = man.slice_thickness >= 1.0              # pre-specified subgroups (A2)
    man["long_scan"] = man.z_extent_mm > 450

    labels = []
    for split, stem in LABEL_FILE.items():
        p = Path("data/rad_chestct/labels") / args.labels / f"{stem}.csv"
        labels.append(pd.read_csv(p))
    lab = pd.concat(labels)
    man = man.merge(lab, on="volume_id", how="left", validate="one_to_one")
    if man.filter(like="label_").drop(columns=[c for c in man if c.endswith("mosaic_attenuation_pattern")]).isna().any().any():
        raise SystemExit("some cached volumes have no labels in the mapping files")

    out = Path(cfg.paths.runs_dir) / "radchestct" / args.run
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)
    (out / "run.json").write_text(json.dumps({"source": "radchestct", "run": args.run, "labels": args.labels,
                                              "data_config": DATA_CONFIG}, indent=1))
    print(man.groupby("split").agg(volumes=("volume_id", "size"), patients=("patient_id", "nunique"),
                                   qc_passed=("qc_passed", "sum"), sharp=("kernel_class", lambda s: (s == "sharp").sum()))
          .to_string())
    print(f"-> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
