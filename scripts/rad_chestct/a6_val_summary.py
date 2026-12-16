"""A6 validation summary (val300 only; RAD test is never read here).

For every finished adaptation run a6_<model>_<strategy>_f<f>d<d> (A, B, C) it builds the 5-seed ensemble (mean of the seed
probabilities) on val300 and reports, on the 14 primary labels of mapping v1:
  macro AUROC / AUPRC of the ensemble, mean +- sd of the single seeds, the best epochs,
  gain over the zero-shot ensemble of the same source model (A5 val predictions), paired patient bootstrap 95% CI.
Validation is also the early-stopping set, so every number here is optimistic; it is for choosing settings only.

Writes outputs/rad_chestct/a6/val_summary/{runs.csv, by_fraction.csv}.
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import N_BOOT, arrays, tiers  # noqa: E402

from ct_model.selection.compare import paired_bootstrap_both
from ct_model.training import metrics as M

RUNS = Path("outputs/rad_chestct/a6/runs")
ZERO_SHOT = Path("outputs/rad_chestct/a5_zero_shot/predictions")
OUT = Path("outputs/rad_chestct/a6/val_summary")
WORKERS = 8
NAME = re.compile(r"^a6_(full|lass)_([ABC])_f(\d+)d(\d+)$")


def load_run(run_dir: Path, labels: list[str]) -> tuple[pd.DataFrame, list[float], list[int]] | None:
    hashes = [h for h in run_dir.iterdir() if h.is_dir()]
    if len(hashes) != 1:
        return None
    seeds = sorted(hashes[0].glob("seed*/predictions_val.csv"))
    if len(seeds) != 5:
        return None
    frames = [pd.read_csv(s).set_index("volume_id") for s in seeds]
    base = frames[0][["patient_id"] + [f"true_{n}" for n in labels]].copy()
    seed_au, epochs = [], []
    for s, f in zip(seeds, frames):
        f = f.loc[base.index]
        seed_au.append(M.macro_auroc(*arrays(f, labels)))
        m = pd.read_csv(s.parent / "metrics.csv")
        epochs.append(int(m.loc[m["val_macro_auroc"].idxmax(), "epoch"]))
    for n in labels:
        base[f"prob_{n}"] = np.mean([f.loc[base.index, f"prob_{n}"].to_numpy() for f in frames], axis=0)
    return base, seed_au, epochs


def _ci_job(job):
    y, p, pz, pat, n_boot = job
    return paired_bootstrap_both(y, p, pz, pat, n_boot=n_boot)


def main() -> None:
    prim = tiers()["primary"]
    zs = {m: pd.read_csv(ZERO_SHOT / f"{m}_val.csv").set_index("volume_id") for m in ("full", "lass")}
    jobs, meta = [], []
    for d in sorted(RUNS.iterdir()):
        g = NAME.match(d.name)
        if not g:
            continue
        got = load_run(d, prim)
        if got is None:
            print(f"skip {d.name} (not finished)", flush=True)
            continue
        f, seed_au, epochs = got
        z = zs[g[1]].loc[f.index]
        y, p = arrays(f, prim)
        yz, pz = arrays(z, prim)
        assert np.array_equal(np.nan_to_num(y, nan=-1), np.nan_to_num(yz, nan=-1)), d.name
        jobs.append((y, p, pz, f["patient_id"].to_numpy(), N_BOOT))
        meta.append((d.name, g, len(f), y, p, pz, seed_au, epochs))
    print(f"{len(jobs)} runs, bootstrap on {WORKERS} workers", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        cis = list(ex.map(_ci_job, jobs))
    rows = []
    for (name, g, n, y, p, pz, seed_au, epochs), (lo, hi, alo, ahi) in zip(meta, cis):
        rows.append({"model": g[1], "strategy": g[2], "fraction": int(g[3]), "draw": int(g[4]), "n_val": n,
                     "auroc": M.macro_auroc(y, p), "auprc": M.macro_auprc(y, p),
                     "zs_auroc": M.macro_auroc(y, pz), "zs_auprc": M.macro_auprc(y, pz),
                     "gain_auroc": M.macro_auroc(y, p) - M.macro_auroc(y, pz), "gain_lo": lo, "gain_hi": hi,
                     "gain_auprc": M.macro_auprc(y, p) - M.macro_auprc(y, pz), "gain_auprc_lo": alo, "gain_auprc_hi": ahi,
                     "seed_auroc_mean": float(np.mean(seed_au)), "seed_auroc_sd": float(np.std(seed_au, ddof=1)),
                     "best_epoch_min": min(epochs), "best_epoch_max": max(epochs)})
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows).sort_values(["model", "strategy", "fraction", "draw"])
    runs.to_csv(OUT / "runs.csv", index=False)
    agg = runs.groupby(["model", "strategy", "fraction"]).agg(
        draws=("draw", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        gain_mean=("gain_auroc", "mean"), auprc_mean=("auprc", "mean"), gain_auprc_mean=("gain_auprc", "mean"),
        zs_auroc=("zs_auroc", "first")).reset_index()
    agg.to_csv(OUT / "by_fraction.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 4, "display.max_columns", 30):
        print(runs.drop(columns=["n_val", "zs_auprc"]).to_string(index=False))
        print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
