"""Reproducibility record of the RAD-ChestCT study: sha256 of every input and model that the reported numbers depend on.

    python scripts/rad_chestct/repro_record.py            # write outputs/rad_chestct/repro_record.json
    python scripts/rad_chestct/repro_record.py --check    # compare the files on disk with the saved record

Hashes only: no scan ids, labels or predictions. The record stays git-ignored with the data; the docs quote its first 12
characters per item.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

OUT = Path("outputs/rad_chestct/repro_record.json")
RUNS = Path("outputs/rad_chestct/a6/runs")
SEL = Path("data/rad_chestct/selections")
ITEMS = {
    "label mapping v1": ["configs/rad_chestct/label_map_v1.yaml"],
    "RAD labels v1 (train, valid, test)": ["data/rad_chestct/labels/v1/train.csv", "data/rad_chestct/labels/v1/valid.csv", "data/rad_chestct/labels/v1/test.csv"],
    "preprocessing config": ["configs/rad_chestct/data.yaml"],
    "run manifest a5 (test, val300)": ["data/rad_chestct/runs/radchestct/a5/manifest.csv"],
    "run manifest a6 100%": ["data/rad_chestct/runs/radchestct/a6_f100_d0/manifest.csv"],
    "holdout list (A8)": ["data/rad_chestct/manifest/a8_holdout.csv"],
    "encoder: LoRA v2 adapter": ["outputs/adapters/lora_dale2s_kernel_v2/a1a48ce9/seed0/adapter*"],
    "encoder: A6-C adapter (100%)": ["outputs/rad_chestct/a6/adapters/a6_lora_f100_lr3e-05/1d022499/seed0/adapter*"],
    "CT-RATE Full + QMIL, 5 seeds": ["outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e/seed*/checkpoints/best.pt"],
    "CT-RATE LASS + QMIL, 5 seeds": ["outputs/selection/runs/p5x_qmil_tf_q4/d44a0560/seed*/checkpoints/best.pt"],
    "LASS selector parts": ["outputs/selection/scouts/conv/scout.pt", "outputs/phase5/step3/lass_x/pass1_full.pt",
                            "outputs/selection/two_stage/lass_fl_k16/acquisition.pt"],
    "frozen LASS selection, A5": [str(SEL / "ts_lass_fl_16+16_learned_exit_rad_a5.npz")],
    "frozen LASS selection, A6": [str(SEL / "ts_lass_fl_16+16_learned_exit_rad_a6_pool_s2.npz")],
    **{f"A6 {m.capitalize()} {s}, 100%, 5 seeds": [f"{RUNS}/a6_{m}_{s}_f100d0/*/seed*/checkpoints/best.pt"] for m in ("full", "lass") for s in "ABC"},
    "A5 test predictions": ["outputs/rad_chestct/a5_zero_shot/predictions/*_test.csv"],
    "A6 test predictions": ["outputs/rad_chestct/a6/test/predictions/*.csv"],
    "recommendation before the A6 test read": ["outputs/rad_chestct/a6/recommended.json"],
    "A8 protocol, saved before any A8 result": ["outputs/rad_chestct/a8/protocol_2026-12-16.md"],
    "run manifest A8 holdout": ["data/rad_chestct/runs/radchestct/a8_hold/manifest.csv"],
    "A8 re-fitted selector": [f"outputs/rad_chestct/a8/selector/{f}" for f in ("teacher.pkl", "scout/**/scout.pt", "stage1.pkl", "pass1.pkl", "acquisition.pt", "gate.json")],
    "A8 selections: re-fitted, even (val300 and holdout)": [str(SEL / "a8_*.npz")],
    "frozen LASS selection, A8 holdout": [str(SEL / "ts_lass_fl_16+16_learned_exit_rad_a8_hold.npz")],
    "A8 LASS B, re-fitted selector, 5 seeds": ["outputs/rad_chestct/a8/runs/a8_lass_B_refit/*/seed*/checkpoints/best.pt"],
    "A8 LASS B, even slices, 5 seeds": ["outputs/rad_chestct/a8/runs/a8_lass_B_even/*/seed*/checkpoints/best.pt"],
    "A8 holdout predictions": ["outputs/rad_chestct/a8/holdout/predictions/*.csv"],
}


def digest(patterns: list[str]) -> dict:
    files = sorted({f for p in patterns for f in Path(".").glob(p) if f.is_file()})
    if not files:
        raise SystemExit(f"nothing matches {patterns}")
    h = hashlib.sha256()
    for f in files:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return {"files": len(files), "sha256": h.hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    now = {k: digest(v) for k, v in ITEMS.items()}
    if ap.parse_args().check:
        old = json.loads(OUT.read_text())["items"]
        bad = [k for k in now if now[k] != old.get(k)]
        print("all items match" if not bad else f"CHANGED: {bad}")
        sys.exit(bool(bad))
    import numpy
    import timm
    import torch
    rec = {"made": datetime.now().isoformat(timespec="seconds"),
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
           "software": {"python": sys.version.split()[0], "torch": torch.__version__, "timm": timm.__version__, "numpy": numpy.__version__},
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "items": now}
    OUT.write_text(json.dumps(rec, indent=1))
    for k, v in now.items():
        print(f"| {k} | {v['files']} | `{v['sha256'][:12]}` |")


if __name__ == "__main__":
    main()
