"""Phase 4, step 6b: does resolution fix the weak findings? 224 px vs 448 px on the SAME validation scans.

    python scripts/phase4/step6_compare_res.py

Both stores come from the same LoRA v2 encoder; only the HU cache's in-plane size differs (224 vs 448 px).
Per finding, a probe (mean-pooled slice embeddings, standardised, L2 logistic regression with C chosen by an inner
CV) is cross-fitted by patient (5 folds) on the pilot's validation scans, once per resolution, with identical folds.
The per-finding difference gets a paired patient-bootstrap CI. Also reports the difference by cache-pixel tertile
(step 5 found coarse pixels hurt), since 448 should help most where the 224 pixel was coarsest.

Writes outputs/phase4/step6/res_per_finding.csv and res_summary.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C

EMB = C.ROOT / "data/embeddings"
S224 = EMB / "dale_ct_2s_lora_dale2s_kernel_v2-3d421704"
S448 = EMB / "dale_ct_2s_lora_dale2s_kernel_v2_hr448-c1772f8d"
OUT = C.OUT / "step6"


def pooled(store, vids):
    return np.stack([np.load(store / f"{v}.npy").astype(np.float32).mean(0) for v in vids])


def cv_probe(X, y, groups, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1], cv=3,
                                                                 scoring="roc_auc", max_iter=2000))
        m.fit(X[tr], y[tr])
        p[te] = m.decision_function(X[te])
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = C.ensemble("val")
    have = {p.stem for p in S448.glob("*.npy")}
    ev = ev[ev.volume_id.isin(have)].reset_index(drop=True)
    labs = C.labels()
    feats = pd.read_csv(C.OUT / "step5/ct_features.csv", usecols=["volume_id", "px_x_mm", "px_y_mm"])
    ev = ev.merge(feats, on="volume_id", how="left")
    px = np.sqrt(ev.px_x_mm * ev.px_y_mm).to_numpy()
    tert = pd.qcut(px, 3, labels=["fine", "mid", "coarse"]).astype(str)
    pat = ev["patient_id"].to_numpy()
    print(f"{len(ev)} validation scans in both stores", flush=True)
    X2, X4 = pooled(S224, ev.volume_id), pooled(S448, ev.volume_id)
    folds = list(GroupKFold(5).split(X2, groups=pat))
    rng = np.random.default_rng(0)
    up = np.unique(pat)
    idx = {p: np.nonzero(pat == p)[0] for p in up}
    boots = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
    rows = []
    for l in labs:
        y = ev[f"true_{l}"].to_numpy(int)
        p2, p4 = cv_probe(X2, y, pat, folds), cv_probe(X4, y, pat, folds)
        a2, a4 = roc_auc_score(y, p2), roc_auc_score(y, p4)
        d = [roc_auc_score(y[r], p4[r]) - roc_auc_score(y[r], p2[r]) for r in boots if 0 < y[r].sum() < len(r)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        row = {"finding": l, "n_pos": int(y.sum()), "probe_224": a2, "probe_448": a4, "d": a4 - a2, "lo": lo, "hi": hi}
        for t in ("fine", "coarse"):
            m = tert == t
            row[f"d_{t}"] = roc_auc_score(y[m], p4[m]) - roc_auc_score(y[m], p2[m])
        rows.append(row)
        print(f"{l:36s} 224 {a2:.3f}  448 {a4:.3f}  {a4 - a2:+.4f} [{lo:+.4f},{hi:+.4f}]  "
              f"fine-px {row['d_fine']:+.3f} coarse-px {row['d_coarse']:+.3f}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "res_per_finding.csv", index=False)
    with open(OUT / "res_summary.md", "w") as fh:
        fh.write(f"# Step 6 - 224 vs 448 px, same {len(ev)} validation scans, cross-fitted probes\n\n")
        fh.write(r.sort_values("probe_224").round(4).to_string(index=False) + "\n\n")
        fh.write(f"macro: 224 {r.probe_224.mean():.4f}, 448 {r.probe_448.mean():.4f}, change {r.d.mean():+.4f}\n")
    print(f"\nmacro: 224 {r.probe_224.mean():.4f}  448 {r.probe_448.mean():.4f}  {r.d.mean():+.4f}")


if __name__ == "__main__":
    main()
