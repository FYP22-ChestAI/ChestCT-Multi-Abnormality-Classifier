"""Phase 4, step 1: where does Phase 2 (LoRA v2, every slice) fail?  VALIDATION only.

Per finding: AUROC / AUPRC / prevalence, then AUROC inside subgroups (kernel, scanner, slice spacing, number of slices,
in-plane pixel size, age, sex, number of findings on the scan, and nodule size read from the report). A subgroup is
flagged when its AUROC differs from the finding's overall AUROC with a patient-bootstrap 95% CI excluding 0
(>= 15 positives and 15 negatives in the group).

    python scripts/phase4/step1_error_slicing.py      -> outputs/phase4/step1/*.csv + summary.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import common as C

OUT = C.OUT / "step1"
N_BOOT = 400
rng = np.random.default_rng(0)


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def group_columns(df: pd.DataFrame, labs: list[str]) -> dict[str, pd.Series]:
    n_find = df[[f"true_{l}" for l in labs]].sum(axis=1)
    scanner = df["ManufacturerModelName"].where(df["ManufacturerModelName"].map(df["ManufacturerModelName"].value_counts()) >= 60, "other")
    return {
        "kernel": df["kernel_class"],
        "manufacturer": df["Manufacturer"].replace({"SIEMENS": "Siemens Healthineers"}),
        "scanner_model": scanner,
        "z_spacing_mm": pd.cut(df["ZSpacing"], [0, 1.0, 1.25, 2.0, 5], labels=["<=1.0", "1.0-1.25", "1.25-2.0", ">2.0"]),
        "n_slices_raw": pd.qcut(df["NumberofSlices"], 4, duplicates="drop").astype(str),
        "xy_pixel_mm": pd.qcut(df["xy_spacing"], 3, duplicates="drop").astype(str),
        "age": pd.cut(df["age"], [0, 40, 55, 70, 120], labels=["<40", "40-55", "55-70", "70+"]),
        "sex": df["PatientSex"],
        "n_findings": pd.cut(n_find, [-1, 0, 2, 5, 18], labels=["0", "1-2", "3-5", "6+"]),
    }


def boot_diff(y, s, grp_mask, patients, n_boot=N_BOOT):
    """Patient bootstrap of AUROC(group) - AUROC(all)."""
    up = np.unique(patients)
    idx_of = {p: np.nonzero(patients == p)[0] for p in up}
    diffs = []
    for _ in range(n_boot):
        r = np.concatenate([idx_of[p] for p in rng.choice(up, len(up))])
        g = r[grp_mask[r]]
        a, b = auc(y[g], s[g]), auc(y[r], s[r])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(a - b)
    return np.percentile(diffs, [2.5, 97.5]) if len(diffs) > 50 else (np.nan, np.nan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, labs = C.joined("val")
    df["nodule_mm"] = df["text"].map(C.nodule_size_mm)
    pat = df["patient_id"].to_numpy()

    overall = []
    for l in labs:
        y, s = df[f"true_{l}"].to_numpy(), df[f"prob_{l}"].to_numpy()
        overall.append({"finding": l, "prevalence": y.mean(), "n_pos": int(y.sum()), "auroc": auc(y, s),
                        "auprc": average_precision_score(y, s), "auprc_chance": y.mean()})
    ov = pd.DataFrame(overall).sort_values("auroc")
    ov.to_csv(OUT / "per_finding.csv", index=False)

    rows = []
    for gname, g in group_columns(df, labs).items():
        for level in sorted(g.dropna().unique(), key=str):
            m = (g == level).to_numpy()
            for l in labs:
                y, s = df[f"true_{l}"].to_numpy(), df[f"prob_{l}"].to_numpy()
                npos, nneg = int(y[m].sum()), int(m.sum() - y[m].sum())
                a = auc(y[m], s[m])
                row = {"group": gname, "level": str(level), "n": int(m.sum()), "finding": l, "n_pos": npos, "n_neg": nneg,
                       "auroc": a, "overall": ov.set_index("finding").loc[l, "auroc"]}
                row["diff"] = a - row["overall"]
                if npos >= 15 and nneg >= 15 and abs(row["diff"]) >= 0.03:
                    lo, hi = boot_diff(y, s, m, pat)
                    row.update(ci_lo=lo, ci_hi=hi, flagged=bool(lo > 0 or hi < 0))
                rows.append(row)
    sub = pd.DataFrame(rows)
    sub.to_csv(OUT / "subgroups.csv", index=False)

    # nodule size from the report: AUROC of each size band (positives in band) vs all negatives
    y, s = df["true_lung_nodule"].to_numpy(), df["prob_lung_nodule"].to_numpy()
    band = pd.cut(df["nodule_mm"], [0, 4, 6, 10, 80], labels=["<=4 mm", "4-6 mm", "6-10 mm", ">10 mm"]).astype(str)
    band[df["nodule_mm"].isna()] = "no size given"
    nod = []
    for b in ["<=4 mm", "4-6 mm", "6-10 mm", ">10 mm", "no size given"]:
        pos = (y == 1) & (band == b).to_numpy()
        m = pos | (y == 0)
        nod.append({"size_band": b, "n_pos": int(pos.sum()), "auroc_vs_all_negatives": auc(y[m], s[m]),
                    "median_prob": float(np.median(s[pos])) if pos.any() else np.nan})
    neg_size = int(((y == 0) & df["nodule_mm"].notna().to_numpy()).sum())
    nod = pd.DataFrame(nod)
    nod.to_csv(OUT / "nodule_size.csv", index=False)

    flagged = sub[sub.get("flagged", False) == True].sort_values("diff")
    flagged.to_csv(OUT / "flagged.csv", index=False)
    with open(OUT / "summary.md", "w") as fh:
        fh.write(f"# Step 1 — error slicing (validation, {len(df)} scans, Phase-2 5-seed ensemble)\n\n")
        fh.write("## Per finding\n\n" + ov.round(3).to_string(index=False) + "\n\n")
        fh.write("## Subgroups with a clear AUROC difference (patient-bootstrap 95% CI excludes 0)\n\n")
        fh.write((flagged[["group", "level", "finding", "n_pos", "n_neg", "auroc", "overall", "diff", "ci_lo", "ci_hi"]].round(3).to_string(index=False)
                  if len(flagged) else "none") + "\n\n")
        fh.write("## Lung nodule by largest size in the report\n\n" + nod.round(3).to_string(index=False) +
                 f"\n\nNegatives whose report still gives a nodule size: {neg_size}\n")
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
