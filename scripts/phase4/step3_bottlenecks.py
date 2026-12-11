"""Phase 4, step 3: one test per suspected bottleneck.  Choices on VALIDATION only.

T1 context vs own evidence. Per finding, 5-fold patient-grouped logistic regression on validation predicting the label from
   (a) context = logits of the OTHER 17 findings + age + sex, (b) own logit only, (c) both.
   (a) close to (b)  -> the model's score for this finding is mostly "how abnormal is the scan", not the finding itself.
   (c) > (b)         -> a second-stage model using the other findings would add accuracy (a cheap fix).
T2 data. Per-finding validation AUROC of the learning-curve runs (12.5 / 25 / 50 / 100 % of training patients, 3 seeds):
   gain per doubling of the data.
T3 pooling / aggregator. Linear probes trained on the TRAINING split on pooled slice embeddings (mean, max, mean+max),
   scored on validation, against the Phase-2 gated-ABMIL heads. A probe that beats ABMIL on a finding means the
   per-finding attention pooling is losing information the encoder has (aggregator bottleneck).

    python scripts/phase4/step3_bottlenecks.py        -> outputs/phase4/step3/*.csv, summary.md
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import common as C

sys.path.insert(0, str(C.ROOT / "src"))
OUT = C.OUT / "step3"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cv_auc(X, y, groups, C_=1.0):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C_, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return roc_auc_score(y, pred)


def t1_context(df, labs):
    L = np.column_stack([logit(df[f"prob_{l}"].to_numpy()) for l in labs])
    demo = np.column_stack([df["age"].fillna(df["age"].median()).to_numpy(), (df["PatientSex"] == "M").astype(float).to_numpy()])
    g = df["patient_id"].to_numpy()
    rows = []
    for c, l in enumerate(labs):
        y = df[f"true_{l}"].to_numpy().astype(int)
        others = np.delete(L, c, axis=1)
        rows.append({"finding": l,
                     "auroc_model": roc_auc_score(y, L[:, c]),
                     "auroc_age_sex": cv_auc(demo, y, g),
                     "auroc_context": cv_auc(np.column_stack([others, demo]), y, g),
                     "auroc_own_cv": cv_auc(L[:, [c]], y, g),
                     "auroc_own_plus_context": cv_auc(np.column_stack([L, demo]), y, g)})
    t = pd.DataFrame(rows)
    t["own_minus_context"] = t["auroc_model"] - t["auroc_context"]
    t["stack_gain"] = t["auroc_own_plus_context"] - t["auroc_own_cv"]
    return t


def t2_learning_curves(labs):
    rows = []
    for f in glob.glob(str(C.ROOT / "outputs/jobs/lora_improve/lc/frac*/*/*/seed*/val_per_label.csv")):
        frac = float(f.split("/frac")[1].split("/")[0])
        d = pd.read_csv(f)[["label", "auroc"]]
        d["frac"] = frac
        rows.append(d)
    d = pd.concat(rows).groupby(["label", "frac"]).auroc.mean().unstack()
    d.columns = [f"auroc@{c:g}" for c in d.columns]
    fr = np.log2([0.125, 0.25, 0.5, 1.0])
    d["gain_per_doubling"] = [np.polyfit(fr, r.to_numpy(), 1)[0] for _, r in d.iterrows()]
    d["gain_last_doubling"] = d["auroc@1"] - d["auroc@0.5"]
    return d.reset_index().rename(columns={"label": "finding"})


def t3_probes(labs, df_val):
    from ct_model.selection.context import SelectionContext
    ctx = SelectionContext.open(C.P2, seeds=1)
    feats = {}
    for split in ("train", "val"):
        d = ctx.split(split)
        mean = np.stack([b.astype(np.float32).mean(0) for b in d.bags])
        mx = np.stack([b.astype(np.float32).max(0) for b in d.bags])
        feats[split] = {"mean": mean, "max": mx, "mean+max": np.hstack([mean, mx]), "y": d.y, "ids": d.volume_ids}
        d.bags.clear()
    order = pd.Series(range(len(feats["val"]["ids"])), index=feats["val"]["ids"])
    rows = []
    for c, l in enumerate(labs):
        ytr, yva = feats["train"]["y"][:, c], feats["val"]["y"][:, c]
        ok_tr, ok_va = ~np.isnan(ytr), ~np.isnan(yva)
        r = {"finding": l}
        for kind in ("mean", "max", "mean+max"):
            sc = StandardScaler().fit(feats["train"][kind][ok_tr])
            m = LogisticRegression(C=0.01, max_iter=3000).fit(sc.transform(feats["train"][kind][ok_tr]), ytr[ok_tr].astype(int))
            p = m.predict_proba(sc.transform(feats["val"][kind][ok_va]))[:, 1]
            r[f"probe_{kind}"] = roc_auc_score(yva[ok_va].astype(int), p)
        pv = df_val.set_index("volume_id").loc[feats["val"]["ids"], f"prob_{l}"].to_numpy()
        r["abmil"] = roc_auc_score(yva[ok_va].astype(int), pv[ok_va])
        rows.append(r)
        print(r, flush=True)
    t = pd.DataFrame(rows)
    t["best_probe_minus_abmil"] = t[["probe_mean", "probe_max", "probe_mean+max"]].max(1) - t["abmil"]
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, labs = C.joined("val")
    t1 = t1_context(df, labs).sort_values("auroc_model")
    t1.to_csv(OUT / "t1_context.csv", index=False)
    print(t1.round(3).to_string(index=False), flush=True)
    t2 = t2_learning_curves(labs).sort_values("gain_per_doubling", ascending=False)
    t2.to_csv(OUT / "t2_learning_curves.csv", index=False)
    print(t2.round(4).to_string(index=False), flush=True)
    t3 = t3_probes(labs, df).sort_values("best_probe_minus_abmil", ascending=False)
    t3.to_csv(OUT / "t3_probes.csv", index=False)
    with open(OUT / "summary.md", "w") as fh:
        fh.write("# Step 3 — bottleneck tests (validation)\n\n## T1 context vs own evidence\n\n" + t1.round(3).to_string(index=False))
        fh.write("\n\n## T2 learning curves per finding (val AUROC)\n\n" + t2.round(4).to_string(index=False))
        fh.write("\n\n## T3 linear probes on pooled embeddings vs gated ABMIL\n\n" + t3.round(3).to_string(index=False) + "\n")
    print(open(OUT / "summary.md").read())
    print("##### step3 DONE")


if __name__ == "__main__":
    main()
