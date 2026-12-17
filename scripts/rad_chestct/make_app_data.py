"""Collect the RAD-ChestCT results (A5, A6, A8) for the demo app and the A7 report into outputs/rad_chestct/app_data.json.

    python scripts/rad_chestct/make_app_data.py

Aggregate numbers only: no volume ids, no per-scan predictions (RAD-ChestCT licence, docs/rad_chestct/a1_inventory.md).
Parts that do not exist yet (strategy C, the A6 test read) are left out; run it again when they do.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

A5 = Path("outputs/rad_chestct/a5_zero_shot/metrics")
A6 = Path("outputs/rad_chestct/a6")
A8 = Path("outputs/rad_chestct/a8")
OUT = Path("outputs/rad_chestct/app_data.json")


def rows(path: Path) -> list[dict]:
    """A csv as records; NaN becomes null."""
    return json.loads(pd.read_csv(path).to_json(orient="records")) if path.is_file() else []


def main() -> None:
    zs = json.loads((A5 / "summary.json").read_text())
    ref = {}   # CT-RATE test AUROC per label, the same two models
    from a5_metrics import CTRATE, arrays
    from ct_model.training import metrics as M
    names = zs["labels_primary"] + zs["labels_secondary"]
    for m, d in CTRATE.items():
        ref[m] = dict(zip(names, map(float, M.auroc_per_label(*arrays(pd.read_csv(Path(d) / "predictions.csv"), names)))))
    data = {
        "made": datetime.now().isoformat(timespec="seconds"),
        "zero_shot": {"summary": zs, "per_label": rows(A5 / "per_label.csv"), "thresholds": rows(A5 / "thresholds.csv"),
                      "subgroups": rows(A5 / "subgroups.csv"), "reference": rows(A5 / "reference.csv"), "ctrate_per_label": ref},
        "adapt_val": rows(A6 / "val_summary/runs.csv"),
        "adapters": [],
        "test": None,
    }
    for p in sorted((A6 / "adapters").glob("*/*/seed0/run_info.json")):
        info = json.loads(p.read_text())
        if info["status"] == "finished":
            hist = pd.read_csv(p.parent / "metrics.csv")
            data["adapters"].append({"name": info["run_id"].split("/")[0], "train_scans": info["data"]["train_scans"],
                                     "best_epoch": info["best_epoch"], "best_value": info["best_value"],
                                     "start_value": float(hist.val_macro_auroc.iloc[0]), "hours": float(hist.seconds.sum() / 3600)})
    if (A6 / "test/summary.json").is_file():
        t = A6 / "test"
        data["test"] = {"summary": json.loads((t / "summary.json").read_text()),
                        **{k: rows(t / f"{k}.csv") for k in ("gains", "pairs", "per_label", "label_gains", "operating", "compute", "training_time")}}
    d, h = A8 / "domain", A8 / "holdout"
    if (d / "cross.csv").is_file():
        data["a8"] = {**{k: rows(d / f"{k}.csv") for k in ("distance", "align", "cross", "label_definitions")},
                      "selector": json.loads((A8 / "selector/select.json").read_text()), "holdout": None}
        if (h / "summary.json").is_file():
            data["a8"]["holdout"] = {"summary": json.loads((h / "summary.json").read_text()),
                                     **{k: rows(h / f"{k}.csv") for k in ("models", "pairs", "per_label", "label_gains", "optimism")}}
    OUT.write_text(json.dumps(data, indent=1))
    print(f"-> {OUT}: {len(data['adapt_val'])} validation rows, {len(data['adapters'])} adapters, "
          f"test {'included' if data['test'] else 'not read yet'}")


if __name__ == "__main__":
    main()
