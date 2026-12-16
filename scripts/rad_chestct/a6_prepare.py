"""Phase A6: data for the adaptation runs -- the pooled run, its embeddings and LASS selection, the fraction runs.

    python scripts/rad_chestct/a6_prepare.py --stage s1      # after the first 25% of train patients are cached
    python scripts/rad_chestct/a6_prepare.py --stage s2      # after all of train is cached
    python scripts/rad_chestct/a6_prepare.py --stage pilot   # whatever train is cached now (pipeline check only)

Per stage:
  1. run a6_pool_<stage>: the stage's train volumes + the val300 sample + every cached test volume
  2. LoRA v2 embeddings of its volumes (only new ones are encoded)
  3. the frozen LASS selection of every volume -> data/rad_chestct/selections/..._rad_a6_pool_<stage>.npz
  4. one run per (fraction, draw) available at that stage, a6_f<f>_d<d>: its train patients + val300 + test
     (stage s1: every draw of 5% / 10% and 25% d0; stage s2: 25% d1 / d2, 50%, 100%)
Draws: d0 is the nested prefix of the seed-0 patient order (a6_train_order.csv); d1 / d2 are random patient
subsets (seed = draw) of the 25% prefix (5%, 10%) or of all of train (25%). The keys are written to
data/rad_chestct/manifest/a6_keys/. Everything here is git-ignored.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PY = sys.executable
MAN = Path("data/rad_chestct/manifest")
KEYS = MAN / "a6_keys"
CACHE = Path("data/rad_chestct/cache")
CFG = yaml.safe_load(Path("configs/rad_chestct/a6_adapt.yaml").read_text())


def sh(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def write(name: str, ids) -> Path:
    KEYS.mkdir(parents=True, exist_ok=True)
    p = KEYS / f"{name}.txt"
    p.write_text("\n".join(sorted(ids)) + "\n")
    return p


def draw(order: pd.DataFrame, f: int, d: int) -> list[str]:
    n_all = order.patient_id.nunique()
    n = round(f / 100 * n_all)
    if d == 0:
        pats = set(order[order.patient_rank < n].patient_id)
    else:
        pool = order[order.in_25pct] if f < 25 else order   # 25% d1 / d2: from all of train
        cand = np.sort(pool.patient_id.unique())
        pats = set(np.random.default_rng(d).choice(cand, size=n, replace=False))
    return list(order[order.patient_id.isin(pats)].volume_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pilot", "s1", "s2"])
    ap.add_argument("--skip-encode", action="store_true")
    args = ap.parse_args()

    order = pd.read_csv(MAN / "a6_train_order.csv")
    cached = {p.name.removesuffix(".meta.json") for p in CACHE.glob("trn*.meta.json")}
    val300 = pd.read_csv(MAN / "ingest_a5_val300.csv").query("ok == True").volume_id
    val_keys = write("val300", val300)

    if args.stage == "pilot":
        pool, runs = sorted(cached), {}
    else:
        pool_ids = order[order.in_25pct].volume_id if args.stage == "s1" else order.volume_id
        missing = set(pool_ids) - cached
        if missing:
            raise SystemExit(f"stage {args.stage}: {len(missing)} train volumes are not cached yet")
        pool = list(pool_ids)
        wanted = [(f, d) for f, ds in CFG["fractions"].items() for d in ds]
        runs = {(f, d): draw(order, f, d) for f, d in wanted
                if (args.stage == "s1") == (f < 25 or (f == 25 and d == 0))}

    pool_run = f"a6_pool_{args.stage}"
    sh(PY, "scripts/rad_chestct/a5_build_run.py", "--run", pool_run, "--train-keys", str(write(pool_run, pool)),
       "--val-keys", str(val_keys))
    if not args.skip_encode:
        sh(PY, "scripts/model/encode_volumes.py", "--config", "configs/rad_chestct/encode.yaml", "--source", "radchestct",
           "--run", pool_run, "--splits", "train", "val", "test")
    sh(PY, "scripts/rad_chestct/a5_lass_select.py", "--run", pool_run, "--splits", "train", "val", "test")

    rows = []
    for (f, d), ids in sorted(runs.items()):
        name = f"a6_f{f}_d{d}"
        sh(PY, "scripts/rad_chestct/a5_build_run.py", "--run", name, "--train-keys", str(write(name, ids)),
           "--val-keys", str(val_keys))
        rows.append({"run": name, "fraction": f, "draw": d, "stage": args.stage, "train_volumes": len(ids),
                     "train_patients": order[order.volume_id.isin(ids)].patient_id.nunique()})
    if rows:
        idx = MAN / "a6_runs.csv"
        old = pd.read_csv(idx) if idx.is_file() else pd.DataFrame()
        new = pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("run", keep="last").sort_values(["fraction", "draw"])
        new.to_csv(idx, index=False)
        print(new.to_string(index=False))


if __name__ == "__main__":
    main()
