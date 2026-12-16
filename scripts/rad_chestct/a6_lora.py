"""Phase A6, strategy C: LoRA adaptation of the encoder on RAD-ChestCT train, then strategy-B heads on it.

    python scripts/rad_chestct/a6_lora.py adapters --fractions 25            # the learning-rate search (25% of train)
    python scripts/rad_chestct/a6_lora.py adapters --fractions 100 50 10     # with the chosen learning rate
    python scripts/rad_chestct/a6_lora.py heads --fractions 25 100 50 10     # re-encode, then train the heads

Settings: configs/rad_chestct/a6_lora.yaml. Data: the d0 runs of a6_prepare.py (train fraction + val300). Everything is
resumable: finished adapters, embeddings and heads are skipped. Test volumes are encoded, but never scored here.
Writes outputs/rad_chestct/a6/adapters/ and outputs/rad_chestct/a6/runs/a6_<model>_C_f<f>d0/ (git-ignored).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a6_train import adapt_config  # noqa: E402

from ct_model.adapt.config import parse_adapt_config  # noqa: E402
from ct_model.adapt.trainer import AlreadyAdapted, train_adapter  # noqa: E402
from ct_model.training.trainer import AlreadyTrained, train_experiment  # noqa: E402
from ct_model.utils.log import say, stream_logs  # noqa: E402

CFG = yaml.safe_load(Path("configs/rad_chestct/a6_lora.yaml").read_text())
ADAPTERS = Path(CFG["adapter"]["output_dir"])
LR_CHOICE = ADAPTERS / "lr_choice.json"


def run_name(f: int) -> str:
    return f"a6_f{f}_d0"


def adapter_config(f: int, lr: float):
    n = int(pd.read_csv("data/rad_chestct/manifest/a6_runs.csv").set_index("run").loc[run_name(f), "train_volumes"])
    raw = {**CFG["adapter"], "name": f"a6_lora_f{f}_lr{lr:g}", "data": {"source": "radchestct", "run": run_name(f)}}
    o = {**raw["optim"], "lr_lora": lr, "epochs": CFG["epochs"][f]}
    steps = math.ceil(math.ceil(n / o["scans_per_step"]) / o["accumulation"]) * o["epochs"]
    raw["optim"] = {**o, "warmup_steps": max(1, round(CFG["warmup_share"] * steps))}
    return parse_adapt_config(raw, origin="configs/rad_chestct/a6_lora.yaml")


def finished(f: int, lr: float) -> dict | None:
    """run_info of the finished adapter (its folder name holds the config hash), or None."""
    for p in sorted((ADAPTERS / f"a6_lora_f{f}_lr{lr:g}").glob("*/seed0/run_info.json")):
        info = json.loads(p.read_text())
        if info["status"] == "finished":
            return {**info, "dir": p.parent.as_posix()}
    return None


def train(f: int, lr: float) -> dict:
    try:
        train_adapter(adapter_config(f, lr))
    except AlreadyAdapted:
        say(f"C adapter f{f} lr {lr:g}: already adapted")
    return finished(f, lr)


def chosen_lr() -> float:
    return json.loads(LR_CHOICE.read_text())["lr_lora"]


def adapters(fractions: list[int]) -> None:
    search = CFG["lr_search"]
    if not LR_CHOICE.is_file():
        rows = {lr: train(search["fraction"], lr)["best_value"] for lr in search["lr_lora"]}
        best = max(rows, key=rows.get)
        LR_CHOICE.write_text(json.dumps({"lr_lora": best, "val_macro_auroc": {f"{k:g}": v for k, v in rows.items()},
                                         "fraction": search["fraction"]}, indent=1))
        say(f"C learning rate: {best:g} (val300 macro AUROC {rows})")
    for f in fractions:
        info = train(f, chosen_lr())
        say(f"C adapter f{f}: best epoch {info['best_epoch']}, val macro AUROC {info['best_value']:.4f}")


def heads(fractions: list[int]) -> None:
    h = CFG["heads"]
    for f in fractions:
        info = finished(f, chosen_lr())
        if info is None:
            raise SystemExit(f"fraction {f}: no finished adapter")
        enc = info["encoder_yaml"]
        subprocess.run([sys.executable, "scripts/model/encode_volumes.py", "--config", "configs/rad_chestct/encode.yaml",
                        "--encoder", enc, "--source", "radchestct", "--run", run_name(f), "--splits", "train", "val", "test",
                        "--min-free-gb", str(CFG["min_free_gb"])], check=True)
        for model in h["models"]:
            for seed in h["seeds"]:
                cfg = adapt_config(model, h["strategy"], run_name(f), seed)
                cfg = dataclasses.replace(cfg, name=f"a6_{model}_C_f{f}d0", encoder=enc)
                try:
                    r = train_experiment(cfg)
                    say(f"A6 {cfg.name} seed{seed}: val macro AUROC {r.val_summary['macro_auroc']:.4f}")
                except AlreadyTrained:
                    say(f"A6 {cfg.name} seed{seed}: already trained")
        say(f"A6_C_HEADS f{f} trained")


def main() -> None:
    stream_logs()
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["adapters", "heads"])
    ap.add_argument("--fractions", nargs="+", type=int, required=True, choices=sorted(CFG["epochs"]))
    args = ap.parse_args()
    {"adapters": adapters, "heads": heads}[args.step](args.fractions)


if __name__ == "__main__":
    main()
