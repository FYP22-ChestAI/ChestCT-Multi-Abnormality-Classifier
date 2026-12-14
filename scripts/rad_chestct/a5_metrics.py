"""Phase A5.4: zero-shot metrics on RAD-ChestCT, exactly as fixed in docs/rad_chestct/a5_zero_shot.md.

Reads the predictions of scripts/rad_chestct/a5_predict.py (5-seed ensembles, Full and LASS) and computes:
  primary     macro AUROC over the 14 primary labels (mapping v1) on RAD test, patient bootstrap 95% CI,
              and the paired bootstrap of LASS - Full on the same resamples
  also        macro AUPRC (+ prevalence baseline), per-label AUROC / AUPRC (primary + secondary), per-seed
              spread, thresholded sensitivity / specificity, ECE, subgroups (n >= 30, both classes present)
  reference   the same two models on CT-RATE test, same 14 labels, all scans and by kernel (sharp / soft)
Thresholds and calibration come ONLY from the RAD validation sample (val300) or are the CT-RATE operating points
carried over unchanged; the RAD test split chooses nothing.

    python scripts/rad_chestct/a5_metrics.py

Writes (git-ignored) outputs/rad_chestct/a5_zero_shot/metrics/: summary.json, per_label.csv, thresholds.csv,
subgroups.csv, reference.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ct_model.clinical.operating import Calibration, _per_label, threshold_at_specificity
from ct_model.clinical.scorecard import auroc_ci_per_label, ece_per_label
from ct_model.selection.compare import paired_bootstrap_both
from ct_model.training import metrics as M

PRED = Path("outputs/rad_chestct/a5_zero_shot/predictions")
OUT = Path("outputs/rad_chestct/a5_zero_shot/metrics")
MANIFEST = Path("data/rad_chestct/runs/radchestct/a5/manifest.csv")
VAL_SAMPLE = Path("data/rad_chestct/manifest/ingest_a5_val300.csv")
CTRATE = {
    "full": "outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e/ensemble/clinical/ctrate__train-sharp-10800+train-soft-1000__test",
    "lass": "outputs/selection/runs/p5x_qmil_tf_q4/d44a0560/ensemble/clinical/ctrate__train-sharp-10800+train-soft-1000__test",
}
NAMES = {"full": "P5 · Full · QMIL · 12.8k", "lass": "P5 · LASS · QMIL · 12.8k ★"}
N_BOOT, MIN_GROUP = 2000, 30


def tiers() -> dict[str, list[str]]:
    labels = yaml.safe_load(Path("configs/rad_chestct/label_map_v1.yaml").read_text())["labels"]
    out = {"primary": [], "secondary": []}
    for name, spec in labels.items():
        if spec["tier"] in out:
            out[spec["tier"]].append(name)
    return out


def arrays(f: pd.DataFrame, labels: list[str], suffix: str = "") -> tuple[np.ndarray, np.ndarray]:
    return (f[[f"true_{n}" for n in labels]].to_numpy(float), f[[f"prob_{n}{suffix}" for n in labels]].to_numpy(float))


def macro_with_ci(y, p, patients, metric, seed=0) -> dict:
    lo, hi = M.bootstrap_ci(y, p, patients, metric=metric, n_boot=N_BOOT, seed=seed)
    return {"value": metric(y, p), "lo": lo, "hi": hi}


def thresholded(y, p, t) -> dict:
    sens, spec = [], []
    for c in range(y.shape[1]):
        k = ~np.isnan(y[:, c])
        yy, pred = y[k, c], p[k, c] >= t[c]
        if 0 < yy.sum() < yy.size and not np.isnan(t[c]):
            sens.append(pred[yy == 1].mean())
            spec.append((~pred[yy == 0]).mean())
    return {"macro_sens": float(np.mean(sens)), "macro_spec": float(np.mean(spec)), "labels": len(sens)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T = tiers()
    prim, sec = T["primary"], T["secondary"]
    man = pd.read_csv(MANIFEST).set_index("volume_id")
    val_ids = set(pd.read_csv(VAL_SAMPLE).query("ok == True").volume_id)

    test = {m: pd.read_csv(PRED / f"{m}_test.csv") for m in ("full", "lass")}
    val = {m: pd.read_csv(PRED / f"{m}_val.csv").query("volume_id in @val_ids").reset_index(drop=True) for m in test}
    assert (test["full"].volume_id == test["lass"].volume_id).all() and (val["full"].volume_id == val["lass"].volume_id).all()
    patients = test["full"].patient_id.to_numpy()
    summary = {"labels_primary": prim, "labels_secondary": sec, "n_test_scans": len(patients),
               "n_test_patients": int(len(set(patients))), "n_val_sample": len(val["full"]), "models": {}}

    # ---------------------------------------------------------------- primary + AUPRC + seeds
    yt, _ = arrays(test["full"], prim)
    prevalence = np.nanmean(yt, axis=0)
    summary["prevalence_baseline_auprc"] = float(prevalence.mean())
    rows_label, rows_thr = [], []
    for m, f in test.items():
        y, p = arrays(f, prim)
        y_all, p_all = arrays(f, prim + sec)
        seeds = sorted({c.split("__")[1] for c in f if "__seed" in c})
        per_seed = [M.macro_auroc(*arrays(f, prim, f"__{s}")) for s in seeds]
        summary["models"][m] = {
            "name": NAMES[m],
            "macro_auroc": macro_with_ci(y, p, patients, M.macro_auroc),
            "macro_auprc": macro_with_ci(y, p, patients, M.macro_auprc),
            "macro_auroc_17": M.macro_auroc(y_all, p_all),
            "seed_macro_auroc": {"mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1)),
                                 "min": float(np.min(per_seed)), "max": float(np.max(per_seed))},
            "slices_read_mean": float(f.slices_read.mean()), "n_slices_mean": float(f.n_slices.mean()),
        }
        # per label
        au, ap = M.auroc_per_label(y_all, p_all), M.auprc_per_label(y_all, p_all)
        lo, hi = auroc_ci_per_label(y_all, p_all, patients, n_boot=N_BOOT)
        for c, n in enumerate(prim + sec):
            rows_label.append({"model": m, "label": n, "tier": "primary" if n in prim else "secondary",
                               "n_pos": int(np.nansum(y_all[:, c])), "prevalence": float(np.nanmean(y_all[:, c])),
                               "auroc": au[c], "auroc_lo": lo[c], "auroc_hi": hi[c], "auprc": ap[c]})

        # ---------------------------------------------------------------- operating points + calibration
        yv, pv = arrays(val[m], prim)
        rad_cal = Calibration.fit(yv, pv, None, "platt")
        p_rad, pv_cal = rad_cal.apply(p), rad_cal.apply(pv)
        ops = json.loads((Path(CTRATE[m]) / "operating_points.json").read_text())
        ct_cal = Calibration("platt", np.array([[ops["calibration"]["global"][n]["slope"],
                                                 ops["calibration"]["global"][n]["intercept"]] for n in prim]))
        p_ct = ct_cal.apply(p)
        thr = {n: np.array([ops["thresholds"][n][k] for k in prim], float) for n in ("max_f1", "report")}
        rad_thr = {"max_f1": M.max_f1_thresholds(yv, pv_cal),
                   "report": _per_label(yv, pv_cal, threshold_at_specificity, 0.95)}
        for src, probs, table in (("RAD val300 (pre-specified)", p_rad, rad_thr), ("CT-RATE carried over", p_ct, thr)):
            for point in ("max_f1", "report"):
                rows_thr.append({"model": m, "thresholds_from": src, "point": point,
                                 **thresholded(y, probs, table[point])})
        summary["models"][m]["ece"] = {
            "raw": float(np.nanmean(ece_per_label(y, p))),
            "ctrate_platt": float(np.nanmean(ece_per_label(y, p_ct))),
            "rad_val_platt": float(np.nanmean(ece_per_label(y, p_rad))),
        }
        summary["models"][m]["val_sample_macro_auroc"] = M.macro_auroc(yv, pv)

    # ---------------------------------------------------------------- paired LASS - Full
    y, pl = arrays(test["lass"], prim)
    _, pf = arrays(test["full"], prim)
    lo_au, hi_au, lo_ap, hi_ap = paired_bootstrap_both(y, pl, pf, patients, n_boot=N_BOOT)
    summary["lass_minus_full"] = {
        "auroc": {"value": M.macro_auroc(y, pl) - M.macro_auroc(y, pf), "lo": lo_au, "hi": hi_au},
        "auprc": {"value": M.macro_auprc(y, pl) - M.macro_auprc(y, pf), "lo": lo_ap, "hi": hi_ap},
    }

    # ---------------------------------------------------------------- subgroups (pre-specified)
    rows_sub = []
    meta = man.loc[test["full"].volume_id]
    groups = {"manufacturer": meta.manufacturer.to_numpy(), "kernel_class": meta.kernel_class.to_numpy(),
              "thick_slices": meta.thick_slices.astype(str).to_numpy(), "long_scan": meta.long_scan.astype(str).to_numpy()}
    for g, values in groups.items():
        for v in sorted(set(values)):
            rows = values == v
            row = {"group_by": g, "group": v, "n_scans": int(rows.sum())}
            if rows.sum() < MIN_GROUP:
                rows_sub.append({**row, "reported": False})
                continue
            out = {}
            for m in test:
                yy, pp = arrays(test[m][rows], prim)
                out[m] = M.macro_auroc(yy, pp)
                out[f"{m}_labels"] = int((~np.isnan(M.auroc_per_label(yy, pp))).sum())
            yy, pl_ = arrays(test["lass"][rows], prim)
            _, pf_ = arrays(test["full"][rows], prim)
            d_lo, d_hi, _, _ = paired_bootstrap_both(yy, pl_, pf_, patients[rows], n_boot=N_BOOT)
            rows_sub.append({**row, "reported": True, "full": out["full"], "lass": out["lass"],
                             "lass_minus_full": out["lass"] - out["full"], "diff_lo": d_lo, "diff_hi": d_hi,
                             "labels_scored": out["full_labels"]})

    # ---------------------------------------------------------------- CT-RATE reference (same 14 labels)
    rows_ref = []
    for m, d in CTRATE.items():
        f = pd.read_csv(Path(d) / "predictions.csv")
        for grp, sub in (("all", f), ("sharp", f[f.kernel_class == "sharp"]), ("soft", f[f.kernel_class == "soft"])):
            yy, pp = arrays(sub, prim)
            ci = macro_with_ci(yy, pp, sub.patient_id.to_numpy(), M.macro_auroc)
            rows_ref.append({"model": m, "dataset": "CT-RATE test", "group": grp, "n_scans": len(sub),
                             "macro_auroc": ci["value"], "lo": ci["lo"], "hi": ci["hi"],
                             "macro_auprc": M.macro_auprc(yy, pp)})
        s = summary["models"][m]
        rows_ref.append({"model": m, "dataset": "RAD-ChestCT test", "group": "all", "n_scans": len(patients),
                         "macro_auroc": s["macro_auroc"]["value"], "lo": s["macro_auroc"]["lo"],
                         "hi": s["macro_auroc"]["hi"], "macro_auprc": s["macro_auprc"]["value"]})

    pd.DataFrame(rows_label).to_csv(OUT / "per_label.csv", index=False)
    pd.DataFrame(rows_thr).to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(rows_sub).to_csv(OUT / "subgroups.csv", index=False)
    pd.DataFrame(rows_ref).to_csv(OUT / "reference.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({m: {k: summary["models"][m][k] for k in ("macro_auroc", "macro_auprc", "seed_macro_auroc", "ece")}
                      for m in test}, indent=1, default=float))
    print("LASS - Full:", json.dumps(summary["lass_minus_full"], default=float))
    print(pd.DataFrame(rows_ref).round(4).to_string(index=False))
    print(pd.DataFrame(rows_thr).round(3).to_string(index=False))
    print(pd.DataFrame(rows_sub).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
