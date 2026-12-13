"""Apply a CT-RATE -> RAD-ChestCT label mapping and write per-split label files.

    python scripts/rad_chestct/label_map.py --map configs/rad_chestct/label_map_v1.yaml

Writes (git-ignored, derived from restricted data):
  data/rad_chestct/labels/<version>/{train,valid,test}.csv  -- volume_id + 18 CT-RATE label columns in the
      model's output order (column label_<name>); unmapped (excluded) labels are left empty (NaN)
  outputs/rad_chestct/a4_label_map/<version>_prevalence.csv -- positives / prevalence per label and split
The CT-RATE label order is read from the CT-RATE run manifest, so it matches the model heads.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MD = Path("data/rad_chestct/metadata")
SPLITS = {"train": "imgtrain", "valid": "imgvalid", "test": "imgtest"}
CTRATE_MANIFEST = Path("data/runs/ctrate/train-sharp-10800/manifest.csv")


def ctrate_labels() -> list[str]:
    cols = pd.read_csv(CTRATE_MANIFEST, nrows=0).columns
    return [c.removeprefix("label_") for c in cols if c.startswith("label_")]


def resolve(spec: dict, sets: dict, columns: pd.Index) -> list[str]:
    locs = spec["locations"]
    locs = None if locs == "any" else (sets[locs] if isinstance(locs, str) else locs)
    abn = set(spec["rad"])
    return [c for c in columns if c.split("*")[0] in abn and (locs is None or c.split("*")[1] in locs)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="configs/rad_chestct/label_map_v1.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.map).read_text())
    ver = cfg["version"]
    names = ctrate_labels()
    missing = set(names) ^ set(cfg["labels"])
    if missing:
        raise SystemExit(f"mapping and CT-RATE labels differ: {sorted(missing)}")

    out_dir = Path("data/rad_chestct/labels") / ver
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Path("outputs/rad_chestct/a4_label_map")
    rep.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, stem in SPLITS.items():
        raw = pd.read_csv(MD / f"{stem}_Abnormality_and_Location_Labels.csv").set_index("NoteAcc_DEID")
        out = pd.DataFrame(index=raw.index)
        for name in names:
            spec = cfg["labels"][name]
            if spec["tier"] == "excluded":
                out[f"label_{name}"] = np.nan
                continue
            cols = resolve(spec, cfg["location_sets"], raw.columns)
            out[f"label_{name}"] = (raw[cols].max(axis=1) > 0).astype(int)
            rows.append({"label": name, "tier": spec["tier"], "match": spec["match"], "split": split,
                         "n": len(out), "positives": int(out[f"label_{name}"].sum()),
                         "prevalence": round(float(out[f"label_{name}"].mean()), 4), "rad_columns": len(cols)})
        out.index.name = "volume_id"
        out.to_csv(out_dir / f"{split}.csv")
    prev = pd.DataFrame(rows)
    prev.to_csv(rep / f"{ver}_prevalence.csv", index=False)
    wide = prev.pivot_table(index=["label", "tier", "match"], columns="split", values="positives").reset_index()
    print(wide[["label", "tier", "match", "train", "valid", "test"]].to_string(index=False))


if __name__ == "__main__":
    main()
