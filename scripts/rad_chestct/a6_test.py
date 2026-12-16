"""Phase A6: the one read of RAD-ChestCT test for the adaptation study (protocol: docs/rad_chestct/a6_adaptation.md).

    python scripts/rad_chestct/a6_val_summary.py            # validation first
    python scripts/rad_chestct/a6_test.py recommend         # write down the recommended strategy (validation only)
    python scripts/rad_chestct/a6_test.py predict           # per-seed and ensemble test predictions of every A6 run
    python scripts/rad_chestct/a6_test.py metrics           # all metrics, once

`predict` and `metrics` refuse to run without the recommendation, and unless every planned run is finished.
Zero-shot = the A5 test predictions. Same labels, code and patient bootstrap (2,000 resamples) as A5.
Writes (git-ignored) outputs/rad_chestct/a6/test/: predictions/<run>.csv, gains.csv, pairs.csv, per_label.csv,
operating.csv, compute.csv, summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import N_BOOT, arrays, macro_with_ci, thresholded, tiers  # noqa: E402
from a6_val_summary import NAME, RUNS, ZERO_SHOT  # noqa: E402

from ct_model.clinical.operating import Calibration, _per_label, threshold_at_specificity  # noqa: E402
from ct_model.clinical.scorecard import auroc_ci_per_label, ece_per_label  # noqa: E402
from ct_model.selection.compare import paired_bootstrap_both  # noqa: E402
from ct_model.training import metrics as M  # noqa: E402

OUT = Path("outputs/rad_chestct/a6/test")
PRED = OUT / "predictions"
RECOMMENDED = Path("outputs/rad_chestct/a6/recommended.json")
VAL = Path("outputs/rad_chestct/a6/val_summary/runs.csv")
WORKERS, MAIN = 8, 100
GFLOPS_PER_SLICE, SCOUT_GFLOPS, STAGE1 = 119.3, 5.76, 16


def planned() -> list[str]:
    ab = yaml.safe_load(Path("configs/rad_chestct/a6_adapt.yaml").read_text())["fractions"]
    c = yaml.safe_load(Path("configs/rad_chestct/a6_lora.yaml").read_text())["epochs"]
    return [f"a6_{m}_{s}_f{f}d{d}" for m in ("full", "lass") for s in "AB" for f, ds in ab.items() for d in ds] + \
           [f"a6_{m}_C_f{f}d0" for m in ("full", "lass") for f in c]


def seed_dirs(run: str) -> list[Path]:
    """The 5 finished seeds; the folder is the only config of the run."""
    hashes = [h for h in (RUNS / run).glob("*") if h.is_dir()]
    if len(hashes) != 1:
        raise SystemExit(f"{run}: expected one config, found {len(hashes)}")
    seeds = sorted(p.parent for p in hashes[0].glob("seed*/val_metrics.json"))
    if len(seeds) != 5:
        raise SystemExit(f"{run}: {len(seeds)} of 5 seeds finished")
    return seeds


def recommend() -> None:
    if RECOMMENDED.is_file():
        raise SystemExit(f"already recorded: {RECOMMENDED.read_text()}")
    v = pd.read_csv(VAL).query("fraction == @MAIN")
    lass = v[v.model == "lass"].set_index("strategy").auroc
    if set(lass.index) != set("ABC"):
        raise SystemExit("run a6_val_summary.py after every strategy is trained at 100%")
    RECOMMENDED.write_text(json.dumps({"strategy": lass.idxmax(), "rule": "best LASS val300 macro AUROC at 100% of train",
                                       "val_macro_auroc": {m: g.set_index("strategy").auroc.round(4).to_dict() for m, g in v.groupby("model")},
                                       "recorded": datetime.now().isoformat(timespec="seconds")}, indent=1))
    print(RECOMMENDED.read_text())


def predict_all() -> None:
    from ct_model.data.slices import SliceSampler
    from ct_model.training.data import open_data
    from ct_model.training.trainer import load_trained, predict
    from ct_model.utils.device import resolve_device

    dev = resolve_device("auto")
    PRED.mkdir(parents=True, exist_ok=True)
    runs = {r: seed_dirs(r) for r in planned()}   # every run must be finished before the first prediction
    for run, seeds in runs.items():
        if (PRED / f"{run}.csv").is_file():
            continue
        frame, probs, ds = None, [], None
        for s in seeds:
            tr = load_trained(s, device=dev)
            if ds is None:
                sampler = SliceSampler(**tr.cfg.data.eval_slice_sampler)
                ds = open_data(tr.cfg, labels=tr.label_names).dataset("test", None, preload=True, sampler=sampler)
                y, names = ds.labels(), tr.label_names
                frame = pd.DataFrame({"volume_id": [r.volume_id for r in ds.records], "patient_id": [r.patient_id for r in ds.records],
                                      "n_slices": [r.n_slices for r in ds.records],
                                      "slices_read": [len(sampler(r.n_slices, volume_id=r.volume_id)) for r in ds.records]})
                frame = pd.concat([frame, pd.DataFrame({f"true_{n}": y[:, c] for c, n in enumerate(names)})], axis=1)
            probs.append(predict(tr.model, ds, dev)[0])
        cols = {f"prob_{n}__{s.name}": p[:, c] for s, p in zip(seeds, probs) for c, n in enumerate(names)}
        cols |= {f"prob_{n}": np.mean(probs, axis=0)[:, c] for c, n in enumerate(names)}
        pd.concat([frame, pd.DataFrame(cols)], axis=1).to_csv(PRED / f"{run}.csv", index=False)
        print(f"{run}: {len(frame)} test volumes", flush=True)


def _pair(job):
    y, a, b, pat = job
    lo, hi, alo, ahi = paired_bootstrap_both(y, a, b, pat, n_boot=N_BOOT)
    d = M.macro_auroc(y, a) - M.macro_auroc(y, b)
    return {"auroc": d, "auroc_lo": lo, "auroc_hi": hi, "auprc": M.macro_auprc(y, a) - M.macro_auprc(y, b),
            "auprc_lo": alo, "auprc_hi": ahi}


def _ci(job):
    y, p, pat = job
    return {"auroc": macro_with_ci(y, p, pat, M.macro_auroc), "auprc": macro_with_ci(y, p, pat, M.macro_auprc)}


def val_ensemble(run: str) -> pd.DataFrame:
    frames = [pd.read_csv(s / "predictions_val.csv").set_index("volume_id") for s in seed_dirs(run)]
    out = frames[0].copy()
    for c in [c for c in out if c.startswith("prob_")]:
        out[c] = np.mean([f.loc[out.index, c].to_numpy() for f in frames], axis=0)
    return out


def metrics() -> None:
    T = tiers()
    prim, every = T["primary"], T["primary"] + T["secondary"]
    test = {f"zs_{m}": pd.read_csv(ZERO_SHOT / f"{m}_test.csv") for m in ("full", "lass")}
    test |= {r: pd.read_csv(PRED / f"{r}.csv") for r in planned()}
    ref = test["zs_full"]
    y, pat = arrays(ref, prim)[0], ref.patient_id.to_numpy()
    for k, f in test.items():
        assert (f.volume_id == ref.volume_id).all() and np.array_equal(arrays(f, prim)[0], y, equal_nan=True), k
    P = {k: arrays(f, prim)[1] for k, f in test.items()}

    def info(k):
        if k.startswith("zs_"):
            return {"run": k, "model": k[3:], "strategy": "zero-shot", "fraction": 0, "draw": 0}
        g = NAME.match(k)
        return {"run": k, "model": g[1], "strategy": g[2], "fraction": int(g[3]), "draw": int(g[4])}

    main_run = lambda m, s: f"a6_{m}_{s}_f{MAIN}d0"
    pairs = [(main_run(m, "C"), main_run(m, "B")) for m in ("full", "lass")]
    pairs += [(main_run(m, "B"), main_run(m, "A")) for m in ("full", "lass")]
    pairs += [("zs_lass", "zs_full")] + [(main_run("lass", s), main_run("full", s)) for s in "ABC"]
    adapted = [k for k in test if not k.startswith("zs_")]
    with ProcessPoolExecutor(WORKERS) as ex:
        cis = list(ex.map(_ci, [(y, P[k], pat) for k in test]))
        gains = list(ex.map(_pair, [(y, P[k], P[f"zs_{info(k)['model']}"], pat) for k in adapted]))
        pr = list(ex.map(_pair, [(y, P[a], P[b], pat) for a, b in pairs]))
    gain_of = dict(zip(adapted, gains))
    rows = []
    for k, c in zip(test, cis):
        seeds = [M.macro_auroc(*arrays(test[k], prim, f"__seed{s}")) for s in range(5)]
        rows.append({**info(k), "auroc": c["auroc"]["value"], "auroc_lo": c["auroc"]["lo"], "auroc_hi": c["auroc"]["hi"],
                     "auprc": c["auprc"]["value"], "auprc_lo": c["auprc"]["lo"], "auprc_hi": c["auprc"]["hi"],
                     "seed_mean": float(np.mean(seeds)), "seed_sd": float(np.std(seeds, ddof=1)),
                     **{f"gain_{n}": v for n, v in gain_of.get(k, {}).items()}})
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "gains.csv", index=False)
    PR = pd.DataFrame([{"new": a, "old": b, **r} for (a, b), r in zip(pairs, pr)])
    PR.to_csv(OUT / "pairs.csv", index=False)

    lab, ops, comp = [], [], []
    for m in ("full", "lass"):
        for s in ("zero-shot", "A", "B", "C"):
            k = f"zs_{m}" if s == "zero-shot" else main_run(m, s)
            f = test[k]
            ya, pa = arrays(f, every)
            au, ap = M.auroc_per_label(ya, pa), M.auprc_per_label(ya, pa)
            lo, hi = auroc_ci_per_label(ya, pa, pat, n_boot=N_BOOT)
            lab += [{"model": m, "strategy": s, "label": n, "tier": "primary" if n in prim else "secondary",
                     "n_pos": int(np.nansum(ya[:, c])), "auroc": au[c], "auroc_lo": lo[c], "auroc_hi": hi[c], "auprc": ap[c]}
                    for c, n in enumerate(every)]
            if s == "zero-shot":
                ids = val_ensemble(main_run(m, "A")).index
                v = pd.read_csv(ZERO_SHOT / f"{m}_val.csv").set_index("volume_id").loc[ids]
            else:
                v = val_ensemble(k)
            yv, pv = arrays(v, prim)
            cal = Calibration.fit(yv, pv, None, "platt")
            pc, pvc = cal.apply(P[k]), cal.apply(pv)
            row = {"model": m, "strategy": s, "ece_raw": float(np.nanmean(ece_per_label(y, P[k]))),
                   "ece_platt": float(np.nanmean(ece_per_label(y, pc)))}
            for point, thr in (("max_f1", M.max_f1_thresholds(yv, pvc)), ("spec95", _per_label(yv, pvc, threshold_at_specificity, 0.95))):
                t = thresholded(y, pc, thr)
                row |= {f"{point}_sens": t["macro_sens"], f"{point}_spec": t["macro_spec"]}
            ops.append(row)
            # LASS with C: stage 1 also needs the CT-RATE encoder; blocks 0-11 are shared, so half a pass for 16 slices
            extra = STAGE1 / 2 if (m, s) == ("lass", "C") else 0.0
            eq = float(f.slices_read.mean()) + extra
            comp.append({"model": m, "strategy": s, "slices_read": float(f.slices_read.mean()), "slice_equivalents": eq,
                         "gflops": eq * GFLOPS_PER_SLICE + (SCOUT_GFLOPS if m == "lass" else 0)})
    comp = pd.DataFrame(comp)
    comp["pct_of_full"] = 100 * comp.gflops / comp.gflops.iloc[0]
    pd.DataFrame(lab).to_csv(OUT / "per_label.csv", index=False)
    pd.DataFrame(ops).to_csv(OUT / "operating.csv", index=False)
    comp.to_csv(OUT / "compute.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"scored": datetime.now().isoformat(timespec="seconds"), "n_scans": len(ref),
                                                  "n_patients": int(ref.patient_id.nunique()), "n_boot": N_BOOT,
                                                  "recommended": json.loads(RECOMMENDED.read_text())}, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 4):
        for t in (G, PR, pd.DataFrame(ops), comp):
            print(t.to_string(index=False), "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["recommend", "predict", "metrics"])
    step = ap.parse_args().step
    if step != "recommend" and not RECOMMENDED.is_file():
        raise SystemExit("record the recommended strategy first (a6_test.py recommend)")
    if step == "metrics" and (OUT / "summary.json").is_file():
        raise SystemExit("RAD test was already scored for A6; the results are in " + str(OUT))
    {"recommend": recommend, "predict": predict_all, "metrics": metrics}[step]()


if __name__ == "__main__":
    main()
