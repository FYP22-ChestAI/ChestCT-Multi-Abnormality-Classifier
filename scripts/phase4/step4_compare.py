"""Phase 4, step 4: score each fix against Phase 2 on VALIDATION (5-seed ensembles, paired patient bootstrap).

    python scripts/phase4/step4_compare.py p4_qmil_none p4_qmil_tf ...      (experiment names in outputs/experiments/)
    python scripts/phase4/step4_compare.py --split test <name>              (ONLY for the fix kept on validation)

Writes outputs/phase4/step4/compare_<split>.csv (macro) and per_finding_<split>.csv.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, str(C.ROOT / "src"))
from ct_model.training import metrics as M  # noqa: E402

OUT = C.OUT / "step4"
WEAK = ["lung_nodule", "bronchiectasis", "pulmonary_fibrotic_sequela", "lymphadenopathy", "hiatal_hernia", "atelectasis",
        "peribronchial_thickening"]


def run_dir(name: str):
    d = sorted(p for p in (C.ROOT / "outputs/experiments" / name).glob("*") if p.is_dir())
    if len(d) != 1:
        raise SystemExit(f"{name}: expected one config hash, found {[x.name for x in d]}")
    return d[0]


def arrays(df: pd.DataFrame, labs):
    return (df[[f"true_{l}" for l in labs]].to_numpy(float), df[[f"prob_{l}" for l in labs]].to_numpy(float),
            df["patient_id"].to_numpy())


def boot(y, pa, pb, pat, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    up = np.unique(pat)
    idx = {p: np.nonzero(pat == p)[0] for p in up}
    au, ap, lab = [], [], []
    for _ in range(n):
        r = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        la, lb = M.auroc_per_label(y[r], pa[r]), M.auroc_per_label(y[r], pb[r])
        au.append(np.nanmean(la) - np.nanmean(lb))
        ap.append(np.nanmean(M.auprc_per_label(y[r], pa[r])) - np.nanmean(M.auprc_per_label(y[r], pb[r])))
        lab.append(np.asarray(la) - np.asarray(lb))
    q = lambda a: np.percentile(a, [2.5, 97.5], axis=0)
    return q(au), q(ap), q(np.array(lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    labs = C.labels()
    ref = C.ensemble(a.split)
    y, pref, pat = arrays(ref, labs)
    ref_lab = M.auroc_per_label(y, pref)
    rows, per = [], []
    for name in a.names:
        rd = run_dir(name)
        e = C.ensemble(a.split, rd).set_index("volume_id").loc[ref["volume_id"]].reset_index()
        _, p, _ = arrays(e, labs)
        lab = M.auroc_per_label(y, p)
        (alo, ahi), (plo, phi), labci = boot(y, p, pref, pat, a.n_boot)
        d_au = float(np.nanmean(lab) - np.nanmean(ref_lab))
        d_ap = float(np.nanmean(M.auprc_per_label(y, p)) - np.nanmean(M.auprc_per_label(y, pref)))
        dl = np.asarray(lab) - np.asarray(ref_lab)
        w = [labs.index(l) for l in WEAK]
        rows.append({"experiment": name, "hash": rd.name, "seeds": len(list(rd.glob("seed*/predictions_val.csv"))),
                     "macro_auroc": float(np.nanmean(lab)), "d_auroc": d_au, "auroc_lo": alo, "auroc_hi": ahi,
                     "d_auprc": d_ap, "auprc_lo": plo, "auprc_hi": phi, "d_auroc_weak7": float(np.mean(dl[w])),
                     "n_findings_up": int((dl > 0).sum()), "n_clear_up": int((labci[0] > 0).sum()), "n_clear_down": int((labci[1] < 0).sum())})
        for i, l in enumerate(labs):
            per.append({"experiment": name, "finding": l, "phase2": ref_lab[i], "auroc": lab[i], "d": dl[i],
                        "lo": labci[0][i], "hi": labci[1][i]})
        print(pd.DataFrame(rows[-1:]).round(4).to_string(index=False), flush=True)
    t = pd.DataFrame(rows)
    pf = pd.DataFrame(per)
    f1, f2 = OUT / f"compare_{a.split}.csv", OUT / f"per_finding_{a.split}.csv"
    # keep earlier experiments in the files, replace re-scored ones
    if f1.is_file():
        t = pd.concat([pd.read_csv(f1).query("experiment not in @a.names"), t])
        pf = pd.concat([pd.read_csv(f2).query("experiment not in @a.names"), pf])
    t.to_csv(f1, index=False)
    pf.to_csv(f2, index=False)
    print(f"\nPhase 2 {a.split} macro AUROC {np.nanmean(ref_lab):.4f}\n")
    print(t.round(4).to_string(index=False))
    print(pf[pf.finding.isin(WEAK)].pivot(index="finding", columns="experiment", values="d").round(4).to_string())


if __name__ == "__main__":
    main()
