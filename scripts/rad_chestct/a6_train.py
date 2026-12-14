"""Phase A6: adapt the Phase-5 CT-RATE models to RAD-ChestCT (strategies A / B of configs/rad_chestct/a6_adapt.yaml).

    python scripts/rad_chestct/a6_train.py --runs a6_f5_d0 a6_f10_d0 --models full lass --strategies A B
    python scripts/rad_chestct/a6_train.py --runs all-ready          # every run listed in a6_runs.csv

Each (model, strategy, data run, seed) is one training run of the existing trainer, started from the CT-RATE
best checkpoint of the same seed (config `init`). Architecture, samplers and loss are copied from the CT-RATE
source; LASS models read the frozen LASS selection of the stage the data run belongs to. Validation = the val300
sample (early stopping, thresholds). The test split is never read here. Finished runs are skipped, interrupted
ones resume, so the driver can simply be rerun.

Runs land in outputs/rad_chestct/a6/runs/a6_<model>_<strategy>_f<f>d<d>/<hash8>/seed<k>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd
import yaml

from ct_model.training.config import OptimSection, parse_experiment
from ct_model.training.trainer import AlreadyTrained, train_experiment
from ct_model.utils.log import say

CFG = yaml.safe_load(Path("configs/rad_chestct/a6_adapt.yaml").read_text())
SELECTION = "data/rad_chestct/selections/ts_lass_fl_16+16_learned_exit_rad_{pool}.npz"


def stage_of(run: str) -> str:
    if run.startswith("a6_pool_"):
        return run.removeprefix("a6_pool_")
    idx = pd.read_csv("data/rad_chestct/manifest/a6_runs.csv").set_index("run")
    return idx.loc[run, "stage"]


def adapt_config(model: str, strategy: str, run: str, seed: int):
    src = Path(CFG["sources"][model])
    base = parse_experiment(yaml.safe_load((src / f"seed{seed}" / "config.yaml").read_text()))
    st = CFG["strategies"][strategy]
    pool = f"a6_pool_{stage_of(run)}"
    data = dataclasses.replace(base.data, source="radchestct", run=run, train_kernel_classes=None)
    if model == "lass":
        sel = SELECTION.format(pool=pool)
        data = dataclasses.replace(data, train_slice_sampler={**base.data.train_slice_sampler, "selection": sel},
                                   eval_slice_sampler={**base.data.eval_slice_sampler, "selection": sel})
    o = CFG["optim"]
    optim = OptimSection(optimizer="adamw", lr=st["lr"], weight_decay=o["weight_decay"], batch_size=o["batch_size"],
                         max_epochs=o["max_epochs"], warmup_epochs=o["warmup_epochs"], grad_clip=o["grad_clip"],
                         patience=o["patience"], monitor=o["monitor"])
    tag = run.removeprefix("a6_").replace("_", "")
    return dataclasses.replace(
        base, name=f"a6_{model}_{strategy}_{tag}", data_config="configs/rad_chestct/data.yaml",
        encode_config="configs/rad_chestct/encode.yaml", data=data, optim=optim, seed=seed,
        output_dir=CFG["output_dir"], init={"from": str(src / "seed{seed}"), "trainable": st["trainable"]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="data runs, or all-ready (every run in a6_runs.csv)")
    ap.add_argument("--models", nargs="+", default=list(CFG["sources"]), choices=list(CFG["sources"]))
    ap.add_argument("--strategies", nargs="+", default=list(CFG["strategies"]), choices=list(CFG["strategies"]))
    ap.add_argument("--seeds", nargs="+", type=int, default=CFG["seeds"])
    args = ap.parse_args()
    runs = list(pd.read_csv("data/rad_chestct/manifest/a6_runs.csv").run) if args.runs == ["all-ready"] else args.runs

    for run in runs:
        for model in args.models:
            for strategy in args.strategies:
                for seed in args.seeds:
                    cfg = adapt_config(model, strategy, run, seed)
                    try:
                        r = train_experiment(cfg)
                        say(f"A6 {cfg.name} seed{seed}: val macro AUROC {r.val_summary['macro_auroc']:.4f}")
                    except AlreadyTrained:
                        say(f"A6 {cfg.name} seed{seed}: already trained")


if __name__ == "__main__":
    main()
