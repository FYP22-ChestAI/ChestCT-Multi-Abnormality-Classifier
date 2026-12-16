"""Phase A5: zero-shot predictions of the CT-RATE-trained models on RAD-ChestCT (no RAD training, nothing re-fitted).

Models (named in advance, docs/rad_chestct/research_plan.md A5):
  full  -- P5 · Full · QMIL · 12.8k   outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e   every slice
  lass  -- P5 · LASS · QMIL · 12.8k ★ outputs/selection/runs/p5x_qmil_tf_q4/d44a0560   the frozen LASS selection
Each: 5 seeds, the best checkpoint, CT-RATE feature standardisation; the ensemble is the equal-weight mean of the
seeds' probabilities (as the CT-RATE clinical report). Slices are read from the RAD embedding store, encoded with
the same LoRA v2 encoder (configs/rad_chestct/encode.yaml).

    python scripts/rad_chestct/a5_predict.py --splits val test

Writes (git-ignored) outputs/rad_chestct/a5_zero_shot/predictions/<model>_<split>.csv: one row per volume,
prob_<label> per seed (prob_<label>__s<k>) and the ensemble (prob_<label>), true_<label> from mapping v1, plus
the slices read. Re-running overwrites; nothing here looks at the metrics.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ct_model.data.slices import SliceSampler
from ct_model.training.data import open_data
from ct_model.training.trainer import load_trained, predict
from ct_model.utils.device import resolve_device
from ct_model.utils.log import say

MODELS = {
    "full": "outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e",
    "lass": "outputs/selection/runs/p5x_qmil_tf_q4/d44a0560",
}
SELECTION = "data/rad_chestct/selections/ts_lass_fl_16+16_learned_exit_rad_{run}.npz"
OUT = Path("outputs/rad_chestct/a5_zero_shot/predictions")


def rad_cfg(cfg, run: str, model: str):
    sampler = {"mode": "all"} if model == "full" else {"mode": "selected", "selection": SELECTION.format(run=run)}
    if model != "full" and cfg.data.eval_slice_sampler.get("mode") != "selected":
        raise ValueError("the LASS model is expected to evaluate on a selection")
    data = dataclasses.replace(cfg.data, source="radchestct", run=run, eval_slice_sampler=sampler)
    return dataclasses.replace(cfg, data_config="configs/rad_chestct/data.yaml",
                               encode_config="configs/rad_chestct/encode.yaml", data=data)


def run_model(name: str, split: str, run: str, dev) -> pd.DataFrame:
    seeds = sorted(p for p in Path(MODELS[name]).glob("seed*") if (p / "checkpoints" / "best.pt").is_file())
    if len(seeds) != 5:
        raise SystemExit(f"{name}: expected 5 seeds, found {len(seeds)}")
    frame, probs = None, []
    for s in seeds:
        tr = load_trained(s, device=dev)
        cfg = rad_cfg(tr.cfg, run, name)
        data = open_data(cfg, labels=tr.label_names)
        sampler = SliceSampler(**cfg.data.eval_slice_sampler)
        ds = data.dataset(split, None, preload=True, sampler=sampler)
        p, _ = predict(tr.model, ds, dev)
        probs.append(p)
        if frame is None:
            names = tr.label_names
            y = ds.labels()
            frame = pd.DataFrame({"volume_id": [r.volume_id for r in ds.records],
                                  "patient_id": [r.patient_id for r in ds.records],
                                  "n_slices": [r.n_slices for r in ds.records],
                                  "slices_read": [len(sampler(r.n_slices, volume_id=r.volume_id)) for r in ds.records]})
            for c, lab in enumerate(names):
                frame[f"true_{lab}"] = y[:, c]
        say(f"  {name} {s.name} {split}: {len(ds)} volumes")
    ens = np.mean(probs, axis=0)
    cols = {f"prob_{lab}__{s.name}": p[:, c] for s, p in zip(seeds, probs) for c, lab in enumerate(names)}
    cols |= {f"prob_{lab}": ens[:, c] for c, lab in enumerate(names)}
    return pd.concat([frame, pd.DataFrame(cols, index=frame.index)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="a5")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = resolve_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"run": args.run, "models": {m: MODELS[m] for m in args.models}, "selection": SELECTION.format(run=args.run)}
    for split in args.splits:
        for m in args.models:
            f = run_model(m, split, args.run, dev)
            f.to_csv(OUT / f"{m}_{split}.csv", index=False)
            say(f"{m} {split}: {len(f)} volumes, mean slices read {f.slices_read.mean():.1f} of {f.n_slices.mean():.1f}")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
