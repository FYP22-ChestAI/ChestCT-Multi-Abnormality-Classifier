"""Phase 5, step 3: finish run train-sharp-10800 after step3_ingest_encode.py (its new scans' HU files are deleted).

    python scripts/phase5/step3_finalize.py [--dry-run]

1. merge_manifests.py -> the run's manifest.csv.
2. The run's qc_report.csv WITHOUT re-reading the HU cache: rows of the volumes earlier runs cached come from those
   runs' qc_report.csv (same cache files, same QC settings); rows of the new volumes from the per-chunk QC that
   step3_ingest_encode.py ran before deleting them (RUN/p5_qc/). qc_report.py itself would mark the deleted volumes
   "not preprocessed".
3. assign_splits.py: the val quota is already full and the test pool is a rule, so every new patient -> train.
4. Checks: every patient already in data/splits/ctrate.csv keeps its split (compared to a copy taken first), every new
   patient is train, and every new QC-passed train volume is in the CLS and cls_mean_max stores and the scout chunks.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/runs/ctrate/train-sharp-10800"
OLD = [ROOT / "data/runs/ctrate/train-sharp-5800", ROOT / "data/runs/ctrate/train-soft-1000"]
SPLITS = ROOT / "data/splits/ctrate.csv"
STORES = [ROOT / "data/embeddings/dale_ct_2s_lora_dale2s_kernel_v2-3d421704",
          ROOT / "data/embeddings/dale_ct_2s_lora_dale2s_kernel_v2_cmm-d32745f2"]
SCOUT_X = ROOT / "outputs/selection/scout_cache_x10800"


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    wl = pd.read_csv(RUN / "worklist.csv")
    done = len(list((RUN / "p5_done").glob("chunk_*.done")))
    if done != wl.chunk.nunique():
        raise SystemExit(f"only {done} of {wl.chunk.nunique()} chunks are done -- let step3_ingest_encode.py finish")
    backup = ROOT / "outputs/phase5/step3/ctrate_splits_before.csv"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.is_file():
        shutil.copy2(SPLITS, backup)

    sh("scripts/preprocessing/merge_manifests.py", "--source", "ctrate", "--run", RUN.name)
    man = pd.read_csv(RUN / "manifest.csv", low_memory=False)
    old_qc = pd.concat([pd.read_csv(r / "qc_report.csv") for r in OLD]).drop_duplicates("volume_id")
    new_qc = pd.concat([pd.read_csv(f) for f in sorted((RUN / "p5_qc").glob("chunk_*.csv"))]).drop_duplicates("volume_id")
    qc = pd.concat([old_qc[~old_qc.volume_id.isin(new_qc.volume_id)], new_qc])
    qc = qc[qc.volume_id.isin(man.volume_id)]
    missing = sorted(set(man.volume_id) - set(qc.volume_id))
    if missing:
        raise SystemExit(f"{len(missing)} manifest volumes have no QC row, e.g. {missing[:5]}")
    qc.to_csv(RUN / "qc_report.csv", index=False)
    print(f"qc_report.csv: {len(qc)} rows ({len(new_qc)} new), {int(qc.passed.sum())} passed", flush=True)

    sh("scripts/preprocessing/assign_splits.py", "--source", "ctrate", "--run", RUN.name, *(["--dry-run"] if args.dry_run else []))
    if args.dry_run:
        return
    before = pd.read_csv(backup).set_index("patient_id").split
    after = pd.read_csv(SPLITS).set_index("patient_id").split
    changed = (after.reindex(before.index) != before).sum()
    new_p = after.index.difference(before.index)
    print(f"splits: {len(before)} patients before, {len(after)} after; {changed} existing assignments changed; "
          f"new patients by split: {after.loc[new_p].value_counts().to_dict()}", flush=True)
    assert changed == 0, "an existing patient's split changed"
    assert set(after.loc[new_p]) <= {"train"}, "a new patient was not assigned to train"

    man = pd.read_csv(RUN / "manifest.csv", low_memory=False)
    old_ids = set().union(*(set(pd.read_csv(r / "worklist.csv").volume_id) for r in OLD))
    new_tr = man[(man.split == "train") & ~man.volume_id.isin(old_ids)]
    have_scout = set()
    for f in SCOUT_X.glob("chunk_*.npz"):
        have_scout |= set(np.load(f)["volume_ids"].astype(str))
    for s in STORES:
        lack = [v for v in new_tr.volume_id if not (s / f"{v}.npy").is_file()]
        assert not lack, f"{s.name}: {len(lack)} new train volumes missing, e.g. {lack[:5]}"
    lack = sorted(set(new_tr.volume_id) - have_scout)
    assert not lack, f"{len(lack)} new train volumes have no scout thumbnails, e.g. {lack[:5]}"
    print(f"OK: {len(new_tr)} new train volumes ({new_tr.patient_id.nunique()} patients) in both stores and the scouts", flush=True)


if __name__ == "__main__":
    main()
