"""Phase A8: the untouched RAD-ChestCT holdout -- official validation scans of patients that are not in val300.

    python scripts/rad_chestct/a8_holdout.py            # resumable; run it in tmux (a8_holdout.sh)

A5-A7 used 300 of the 984 official validation scans (val300). The scans of every other patient were never used for
training, early stopping, thresholds or scoring. They are streamed in blocks, in a patient-random order (seed 0):
  ingest (unchanged preprocessing) -> LoRA v2 embeddings and the A6-C (100%) ones -> 64 px scout thumbnails -> delete the block's HU volumes.
Only the HU files this script wrote are deleted, and only once their embedding and thumbnail exist; volumes cached
before it started are kept. No label is read for any decision here.

Writes (git-ignored): data/rad_chestct/manifest/a8_holdout.csv (the fixed list), runs radchestct/a8_hold_b<k>.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PY = sys.executable
MAN = Path("data/rad_chestct/manifest")
CACHE = Path("data/rad_chestct/cache")
LIST = MAN / "a8_holdout.csv"
KEYS = MAN / "a8_keys"
BLOCK = 124
MIN_FREE_GB = "8"
LORA_C = "outputs/rad_chestct/a6/adapters/a6_lora_f100_lr3e-05/1d022499/seed0/encoder.yaml"


def fixed_list() -> pd.DataFrame:
    if LIST.is_file():
        return pd.read_csv(LIST)
    s = pd.read_csv("data/rad_chestct/metadata/Summary_3630.csv", usecols=["NoteAcc_DEID", "MRN_DEID"])
    v = s[s.NoteAcc_DEID.str.startswith("val")].rename(columns={"NoteAcc_DEID": "volume_id", "MRN_DEID": "patient_id"})
    used = set(v[v.volume_id.isin(pd.read_csv(MAN / "ingest_a5_val300.csv").volume_id)].patient_id)
    v = v[~v.patient_id.isin(used)]
    pats = np.random.default_rng(0).permutation(np.sort(v.patient_id.unique()))
    v = v.assign(rank=v.patient_id.map({p: i for i, p in enumerate(pats)})).sort_values(["rank", "volume_id"])
    v["block"] = np.arange(len(v)) // BLOCK
    v["cached_before"] = [(CACHE / f"{i}.npy").is_file() for i in v.volume_id]
    v.to_csv(LIST, index=False)
    return v


def sh(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    v = fixed_list()
    print(f"holdout: {len(v)} scans, {v.patient_id.nunique()} patients, {v.block.nunique()} blocks", flush=True)
    KEYS.mkdir(exist_ok=True)
    (KEYS / "none.txt").write_text("")
    for k, d in v.groupby("block"):
        done = KEYS / f"block{k}.done"
        if done.is_file():
            continue
        keys = KEYS / f"block{k}.txt"
        keys.write_text("\n".join(d.volume_id) + "\n")
        run = f"a8_hold_b{k}"
        sh(PY, "scripts/rad_chestct/ingest.py", "--name", run, "--pools", "val", "--keys-file", str(keys), "--chunk", "24",
           "--fetch-workers", "8", "--min-free-gb", MIN_FREE_GB)
        sh(PY, "scripts/rad_chestct/a5_build_run.py", "--run", run, "--train-keys", str(KEYS / "none.txt"), "--val-keys", str(keys))
        sh(PY, "scripts/model/encode_volumes.py", "--config", "configs/rad_chestct/encode.yaml", "--source", "radchestct",
           "--run", run, "--splits", "val", "--min-free-gb", MIN_FREE_GB)
        sh(PY, "scripts/model/encode_volumes.py", "--config", "configs/rad_chestct/encode.yaml", "--source", "radchestct",   # A6-C
           "--encoder", LORA_C, "--run", run, "--splits", "val", "--min-free-gb", MIN_FREE_GB)
        sh(PY, "scripts/rad_chestct/a8_thumbnails.py", "--run", run)
        done.write_text("")
        n = 0
        for vid, before in zip(d.volume_id, d.cached_before):
            f = CACHE / f"{vid}.npy"
            if not before and f.is_file():
                f.unlink()
                n += 1
        print(f"A8_BLOCK {k} done: {len(d)} scans; {n} HU files written by this job deleted", flush=True)
    print("A8_HOLDOUT_READY", flush=True)


if __name__ == "__main__":
    main()
