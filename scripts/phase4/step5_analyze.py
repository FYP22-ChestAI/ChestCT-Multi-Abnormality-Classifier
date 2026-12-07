"""Phase 4, step 5b: per finding, does the image carry a measurable signal the model misses?

    python scripts/phase4/step5_analyze.py                 (validation; the analysis)
    python scripts/phase4/step5_analyze.py --split test    (ONLY for the fixes kept on validation)

Inputs: outputs/phase4/step5/ct_features.csv (step5_ct_features.py) and the Phase-2 5-seed ensemble.

Per finding:
  1. strongest single features on validation (oriented AUROC) - what a classical measurement sees;
  2. a feature-only model (gradient boosting) fitted on TRAIN labels, scored on validation - how much of the
     finding a hand-measured description of the scan carries on its own;
  3. complementarity: on validation, model logit alone vs model logit + feature-model score, cross-fitted by patient
     (5 folds), with a paired patient-bootstrap CI. A clear gain means the model misses that signal and the
     feature score is a targeted fix for that finding;
  4. severity check: among positive scans, does the model's probability rise with the measured severity
     (Spearman rho with the finding's strongest feature)?

Writes outputs/phase4/step5/{per_finding,top_features,severity}_<split>.csv and summary_<split>.md.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import common as C

OUT = C.OUT / "step5"
ID = ["volume_id", "patient_id", "split", "error", "lung_ok"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(split):
    f = pd.read_csv(OUT / "ct_features.csv", low_memory=False)
    feats = [c for c in f.columns if c not in ID]
    man = pd.concat([pd.read_csv(m, low_memory=False) for m in sorted((C.ROOT / "data/runs/ctrate").glob("*/manifest.csv"))])
    man = man.drop_duplicates("volume_id")
    labs = C.labels()
    tr = f[f.split == "train"].merge(man[["volume_id"] + [f"label_{l}" for l in labs]], on="volume_id")
    ev = C.ensemble(split).merge(f, on="volume_id", how="left")
    return tr, ev, feats, labs


def boot_delta(y, a, b, pat, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    up = np.unique(pat)
    idx = {p: np.nonzero(pat == p)[0] for p in up}
    d = []
    for _ in range(n):
        r = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if y[r].min() == y[r].max():
            continue
        d.append(roc_auc_score(y[r], a[r]) - roc_auc_score(y[r], b[r]))
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    tr, ev, feats, labs = load(a.split)
    print(f"train {len(tr)}, {a.split} {len(ev)} scans ({ev[feats[0]].isna().sum()} without features), {len(feats)} features")
    Xtr, Xev = tr[feats].to_numpy(float), ev[feats].to_numpy(float)
    pat = ev["patient_id_x" if "patient_id_x" in ev else "patient_id"].to_numpy()
    rows, tops, sev = [], [], []
    for l in labs:
        y = ev[f"true_{l}"].to_numpy(int)
        pm = ev[f"prob_{l}"].to_numpy(float)
        auc_m = roc_auc_score(y, pm)
        # 1. single features
        uni = []
        for j, c in enumerate(feats):
            x = Xev[:, j]
            ok = ~np.isnan(x)
            if ok.sum() < 100 or np.nanstd(x) == 0:
                continue
            u = roc_auc_score(y[ok], x[ok])
            uni.append((c, max(u, 1 - u), "+" if u >= 0.5 else "-"))
        uni.sort(key=lambda t: -t[1])
        for c, u, s in uni[:5]:
            tops.append({"finding": l, "feature": c, "auroc": u, "direction": s})
        # 2. feature-only model, fitted on train labels
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                            early_stopping=True, validation_fraction=0.15, random_state=0)
        gb.fit(Xtr, tr[f"label_{l}"].to_numpy(int))
        pf = gb.predict_proba(Xev)[:, 1]
        auc_f = roc_auc_score(y, pf)
        # 3. complementarity, cross-fitted by patient on the evaluation split
        Z0 = logit(pm)[:, None]
        Z1 = np.column_stack([logit(pm), logit(pf)])
        s0, s1 = np.zeros(len(y)), np.zeros(len(y))
        for tri, tei in GroupKFold(5).split(Z0, y, pat):
            s0[tei] = LogisticRegression().fit(Z0[tri], y[tri]).decision_function(Z0[tei])
            s1[tei] = LogisticRegression().fit(Z1[tri], y[tri]).decision_function(Z1[tei])
        auc0, auc1 = roc_auc_score(y, s0), roc_auc_score(y, s1)
        lo, hi = boot_delta(y, s1, s0, pat)
        rows.append({"finding": l, "prevalence": y.mean(), "auroc_model": auc_m, "auroc_features_only": auc_f,
                     "best_single_feature": uni[0][0], "best_single_auroc": uni[0][1],
                     "auroc_model_cv": auc0, "auroc_model_plus_features_cv": auc1, "gain": auc1 - auc0, "gain_lo": lo,
                     "gain_hi": hi})
        # 4. severity: among positives, does the model's probability follow the strongest measured feature?
        c, _, s = uni[0]
        x = ev[c].to_numpy(float)
        pos = (y == 1) & ~np.isnan(x)
        rho = spearmanr(x[pos], pm[pos]).statistic
        rho_f = spearmanr(x[pos], pf[pos]).statistic
        sev.append({"finding": l, "feature": c, "direction": s, "rho_model_pos": rho, "rho_featmodel_pos": rho_f})
        print(f"{l:36s} model {auc_m:.3f}  features-only {auc_f:.3f}  best single {uni[0][0]} {uni[0][1]:.3f}  "
              f"model+features {auc1:.3f} vs {auc0:.3f}: {auc1 - auc0:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)
        ev = ev.assign(**{f"featprob_{l}": pf})
    r, t, s = pd.DataFrame(rows), pd.DataFrame(tops), pd.DataFrame(sev)
    r.to_csv(OUT / f"per_finding_{a.split}.csv", index=False)
    t.to_csv(OUT / f"top_features_{a.split}.csv", index=False)
    s.to_csv(OUT / f"severity_{a.split}.csv", index=False)
    ev[["volume_id"] + [f"featprob_{l}" for l in labs]].to_csv(OUT / f"featprob_{a.split}.csv", index=False)
    with open(OUT / f"summary_{a.split}.md", "w") as fh:
        fh.write(f"# Step 5 - measured CT signal vs the model ({a.split})\n\n")
        fh.write(r.sort_values("auroc_model").round(4).to_string(index=False) + "\n\n## Top single features\n\n")
        fh.write(t.round(3).to_string(index=False) + "\n\n## Severity (Spearman among positives)\n\n")
        fh.write(s.round(3).to_string(index=False) + "\n")
    print(r.sort_values("auroc_model").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
