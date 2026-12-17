"""Phase A8, parts 3 and 4: the one read of the untouched RAD holdout (492 official validation scans, 316 patients).

    python scripts/rad_chestct/a8_test.py dry       # the whole pipeline on val300, checked against the stored val predictions
    python scripts/rad_chestct/a8_test.py score     # predictions and metrics on the holdout, once

Protocol: docs/rad_chestct/a8_remaining_questions.md. Every model is named here in advance; nothing is chosen. RAD test is not
predicted again: pooled numbers reuse the stored A5 / A6 test predictions. Same labels, metrics and patient bootstrap
(2,000 resamples) as A5-A6. Writes (git-ignored) outputs/rad_chestct/a8/holdout/ (dry run: .../a8/dry/).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import N_BOOT, arrays, macro_with_ci, tiers  # noqa: E402
from a5_predict import MODELS  # noqa: E402
from a6_test import PRED as A6_PRED, seed_dirs  # noqa: E402
from a6_val_summary import ZERO_SHOT  # noqa: E402

from ct_model.clinical.scorecard import auroc_ci_per_label  # noqa: E402
from ct_model.data.slices import SliceSampler  # noqa: E402
from ct_model.selection.compare import ensemble_val, paired_bootstrap_both  # noqa: E402
from ct_model.training import metrics as M  # noqa: E402
from ct_model.training.data import open_data  # noqa: E402
from ct_model.training.trainer import load_trained, predict  # noqa: E402
from ct_model.utils.device import resolve_device  # noqa: E402

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
A8 = Path("outputs/rad_chestct/a8")
SEL = "data/rad_chestct/selections/"
FROZEN = SEL + "ts_lass_fl_16+16_learned_exit_rad_{}.npz"
WORKERS = 8
TRIO = [f"{m}_{s}" for m in ("full", "lass") for s in ("zero-shot", "A", "B", "C")]   # also have test predictions
PAIRS = ([(f"{m}_{s}", f"{m}_zero-shot") for m in ("full", "lass") for s in "ABC"]
         + [(f"{m}_C", f"{m}_B") for m in ("full", "lass")] + [(f"lass_{s}", f"full_{s}") for s in ("zero-shot", "A", "B", "C")])
REFIT = [("lass_B_refit", "lass_B"), ("full_B", "lass_B"), ("full_B", "lass_B_refit"), ("lass_B_even", "lass_B"), ("lass_B_refit", "lass_B_even")]


def models(dry: bool) -> dict[str, tuple[list[Path], str | None]]:
    """name -> (5 seed folders, the slice selection it reads)."""
    pool, tail = ("a6_pool_s2", "") if dry else ("a8_hold", "_hold")
    out = {}
    for m in ("full", "lass"):
        sel = None if m == "full" else FROZEN.format(pool)
        out[f"{m}_zero-shot"] = (sorted(Path(MODELS[m]).glob("seed*")), sel)
        for s in "ABC":
            out[f"{m}_{s}"] = (seed_dirs(f"a6_{m}_{s}_f100d0"), sel)
    for k in ("refit", "even"):
        cfg = [h for h in (A8 / f"runs/a8_lass_B_{k}").iterdir() if h.is_dir()]
        assert len(cfg) == 1
        out[f"lass_B_{k}"] = (sorted(p.parent for p in cfg[0].glob("seed*/val_metrics.json")), f"{SEL}a8_{k}{tail}.npz")
    for k, (seeds, sel) in out.items():
        if len(seeds) != 5 or (sel and not Path(sel).is_file()):
            raise SystemExit(f"{k}: {len(seeds)} seeds, selection {sel} -- not ready")
    return out


def predict_all(run: str, dry: bool, out: Path) -> dict[str, pd.DataFrame]:
    dev, frames = resolve_device("auto"), {}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for name, (seeds, sel) in models(dry).items():
        probs, ds = [], None
        for s in seeds:
            tr = load_trained(s, device=dev)
            if ds is None:
                sc = {"mode": "all"} if sel is None else {"mode": "selected", "selection": sel}
                cfg = dataclasses.replace(tr.cfg, data_config="configs/rad_chestct/data.yaml", encode_config="configs/rad_chestct/encode.yaml",
                                          data=dataclasses.replace(tr.cfg.data, source="radchestct", run=run, train_kernel_classes=None,
                                                                   eval_slice_sampler=sc))
                sampler = SliceSampler(**sc)
                ds = open_data(cfg, labels=tr.label_names).dataset("val", None, preload=True, sampler=sampler)
                y, names = ds.labels(), tr.label_names
                f = pd.DataFrame({"volume_id": [r.volume_id for r in ds.records], "patient_id": [r.patient_id for r in ds.records],
                                  "slices_read": [len(sampler(r.n_slices, volume_id=r.volume_id)) for r in ds.records],
                                  **{f"true_{n}": y[:, c] for c, n in enumerate(names)}})
            probs.append(predict(tr.model, ds, dev)[0])
        cols = {f"prob_{n}__{s.name}": p[:, c] for s, p in zip(seeds, probs) for c, n in enumerate(names)}
        cols |= {f"prob_{n}": np.mean(probs, 0)[:, c] for c, n in enumerate(names)}
        frames[name] = pd.concat([f, pd.DataFrame(cols)], axis=1)
        frames[name].to_csv(out / f"predictions/{name}.csv", index=False)
        print(f"{name}: {len(f)} scans, {f.slices_read.mean():.2f} slices", flush=True)
    return frames


def stored(which: str) -> dict[str, pd.DataFrame]:
    """The predictions made in A5 / A6 for val300 or test."""
    ids = None
    out = {}
    for m in ("full", "lass"):
        for s in "ABC":
            run = f"a6_{m}_{s}_f100d0"
            out[f"{m}_{s}"] = pd.read_csv(A6_PRED / f"{run}.csv") if which == "test" else ensemble_val(seed_dirs(run)[0].parent)
            ids = out[f"{m}_{s}"].volume_id
        z = pd.read_csv(ZERO_SHOT / f"{m}_{which}.csv")
        out[f"{m}_zero-shot"] = z.set_index("volume_id").loc[ids].reset_index()
    if which == "val":
        for k in ("refit", "even"):
            out[f"lass_B_{k}"] = ensemble_val(next((A8 / f"runs/a8_lass_B_{k}").iterdir()))
    return out


def _pair(job):
    y, a, b, pat = job
    lo, hi, alo, ahi = paired_bootstrap_both(y, a, b, pat, n_boot=N_BOOT)
    return {"auroc": M.macro_auroc(y, a) - M.macro_auroc(y, b), "lo": lo, "hi": hi,
            "auprc": M.macro_auprc(y, a) - M.macro_auprc(y, b), "auprc_lo": alo, "auprc_hi": ahi}


def _ci(job):
    y, p, pat = job
    c, d = macro_with_ci(y, p, pat, M.macro_auroc), macro_with_ci(y, p, pat, M.macro_auprc)
    return {"auroc": c["value"], "lo": c["lo"], "hi": c["hi"], "auprc": d["value"], "auprc_lo": d["lo"], "auprc_hi": d["hi"]}


def metrics(hold: dict[str, pd.DataFrame], out: Path) -> None:
    T = tiers()
    prim, every = T["primary"], T["primary"] + T["secondary"]
    test = stored("test")
    keep = ["volume_id", "patient_id"] + [f"{k}_{n}" for n in every for k in ("true", "prob")]
    sets = {"val300": stored("val"), "holdout": hold, "test": test,
            "holdout + test": {k: pd.concat([hold[k][keep], test[k][keep]], ignore_index=True) for k in TRIO}}
    cis, prs = [], []
    for s, fr in sets.items():
        ref = next(iter(fr.values())).volume_id.to_numpy()
        fr = {k: f.set_index("volume_id").loc[ref].reset_index() for k, f in fr.items()}
        sets[s] = fr
        pat, y = fr["full_B"].patient_id.astype(str).to_numpy(), arrays(fr["full_B"], prim)[0]
        assert all(np.array_equal(arrays(f, prim)[0], y, equal_nan=True) for f in fr.values()), s
        P = {k: arrays(f, prim)[1] for k, f in fr.items()}
        cis += [((s, k), (y, p, pat)) for k, p in P.items()]
        prs += [((s, a, b), (y, P[a], P[b], pat)) for a, b in PAIRS + REFIT if a in P and b in P]
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as ex:
        a = pd.DataFrame([{"set": k[0], "model": k[1], "scans": len(j[0]), "patients": len(set(j[2])), **r}
                          for (k, j), r in zip(cis, ex.map(_ci, [j for _, j in cis]))])
        b = pd.DataFrame([{"set": k[0], "new": k[1], "old": k[2], **r} for (k, _), r in zip(prs, ex.map(_pair, [j for _, j in prs]))])
    a.to_csv(out / "models.csv", index=False)
    b.to_csv(out / "pairs.csv", index=False)
    lab = []
    for s in ("holdout", "test", "holdout + test"):
        for k in ("full_zero-shot", "lass_zero-shot", "full_B", "lass_B"):
            f = sets[s][k]
            ya, pa = arrays(f, every)
            lo, hi = auroc_ci_per_label(ya, pa, f.patient_id.astype(str).to_numpy(), n_boot=N_BOOT)
            au = M.auroc_per_label(ya, pa)
            lab += [{"set": s, "model": k, "label": n, "n_pos": int(np.nansum(ya[:, c])), "auroc": au[c], "lo": lo[c], "hi": hi[c]}
                    for c, n in enumerate(every)]
    pd.DataFrame(lab).to_csv(out / "per_label.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "scored": datetime.now().isoformat(timespec="seconds"), "n_scans": len(hold["full_B"]), "n_patients": int(hold["full_B"].patient_id.nunique()),
        "n_boot": N_BOOT, "slices_read": {k: float(f.slices_read.mean()) for k, f in hold.items()}}, indent=1))
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.precision", 4):
        print(a.drop(columns=["auprc_lo", "auprc_hi"]).to_string(index=False), "\n")
        print(b.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dry", "score"])
    dry = ap.parse_args().step == "dry"
    out = A8 / ("dry" if dry else "holdout")
    if not dry and (out / "summary.json").is_file():
        raise SystemExit(f"the holdout was already scored; the results are in {out}")
    hold = predict_all("a6_f100_d0" if dry else "a8_hold", dry, out)
    if dry:
        for k, f in stored("val").items():
            c = [c for c in f if c.startswith("prob_") and "__" not in c]
            d = np.abs(f.set_index("volume_id")[c] - hold[k].set_index("volume_id").loc[f.volume_id, c]).to_numpy().max()
            print(f"  {k}: largest difference from the stored val300 prediction {d:.1e}")
            assert d < 5e-3, k
    metrics(hold, out)


if __name__ == "__main__":
    main()
