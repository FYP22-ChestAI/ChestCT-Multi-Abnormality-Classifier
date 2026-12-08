"""Phase 5, step 2b: cheap check of the patch-grid store before any full encode or head training (VALIDATION only).

    python scripts/phase5/step2_probe.py [--jobs 8]

The Phase-4 step-6 probe protocol on the SAME validation scans and the SAME LASS-selected slices
(Phase-3 LASS, ts_lass_fl_16+16_learned_exit): per finding, a standardised L2 logistic regression (C by inner 3-fold
CV on AUROC), cross-fitted by patient (5 GroupKFold folds, identical for every feature set). A scan's features are
the mean AND the max over its selected slices of the per-slice vector of:

    cls        CLS store                                  (2 x 1024)
    cmm        cls_mean_max store: CLS, mean, max patch   (2 x 3072)  -- what the step-1 cmm heads already see
    grid       cls_grid store: CLS, 4x4 regions x 128     (2 x 3072)
    cmm_grid   cmm + the grid store's 16 regions          (2 x 5120)  -- does the grid add to what step 1 has?

Gate (plan step 2): grid vs cls on the 7 weak findings >= +0.01 with CI above 0, no finding clearly worse.
Also reported: grid vs cmm and cmm_grid vs cmm. Paired patient bootstrap, 1,000 resamples.

Writes outputs/phase5/step2/probe_per_finding.csv, probe_summary.csv and probe.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4"))
sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C  # noqa: E402
from step0b_lass_rootcause import WEAK  # noqa: E402

EMB = ROOT / "data/embeddings"
STORES = {"cls": "dale_ct_2s_lora_dale2s_kernel_v2-3d421704", "cmm": "dale_ct_2s_lora_dale2s_kernel_v2_cmm-d32745f2",
          "grid": "dale_ct_2s_lora_dale2s_kernel_v2_grid4-06142834"}
SEL = ROOT / "outputs/selection/selections/ts_lass_fl_16+16_learned_exit.npz"
OUT = ROOT / "outputs/phase5/step2"
PAIRS = [("grid", "cls"), ("grid", "cmm"), ("cmm_grid", "cmm"), ("cmm", "cls")]


def selected(vids) -> dict:
    z = np.load(SEL)
    v, o, ix = z["volume_ids"].astype(str), z["offsets"], z["indices"]
    pos = {x: i for i, x in enumerate(v)}
    return {x: ix[o[pos[x]]:o[pos[x] + 1]] for x in vids}


def pooled(store: str, vids, sel, cols=slice(None)) -> np.ndarray:
    out = []
    for v in vids:
        e = np.load(EMB / store / f"{v}.npy", mmap_mode="r")[sel[v]][:, cols].astype(np.float32)
        out.append(np.concatenate([e.mean(0), e.max(0)]))
    return np.stack(out)


def cv_probe(X, y, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1], cv=3,
                                                                 scoring="roc_auc", max_iter=2000))
        m.fit(X[tr], y[tr])
        p[te] = m.decision_function(X[te])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev = C.ensemble("val").sort_values("volume_id").reset_index(drop=True)
    vids, labs, pat = ev.volume_id.tolist(), C.labels(), ev["patient_id"].to_numpy()
    sel = selected(vids)
    print(f"{len(vids)} validation scans, {np.mean([len(s) for s in sel.values()]):.1f} LASS slices each", flush=True)
    X = {"cls": pooled(STORES["cls"], vids, sel), "cmm": pooled(STORES["cmm"], vids, sel),
         "grid": pooled(STORES["grid"], vids, sel)}
    reg = pooled(STORES["grid"], vids, sel, cols=slice(1024, None))
    X["cmm_grid"] = np.concatenate([X["cmm"], reg], axis=1)
    print({k: v.shape for k, v in X.items()}, flush=True)
    folds = list(GroupKFold(5).split(X["cls"], groups=pat))

    jobs = [(l, k) for l in labs for k in X]
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(cv_probe)(X[k], ev[f"true_{l}"].to_numpy(int), folds) for l, k in jobs)
    P = {k: np.zeros((len(vids), len(labs))) for k in X}
    for (l, k), p in zip(jobs, res):
        P[k][:, labs.index(l)] = p
    Y = ev[[f"true_{l}" for l in labs]].to_numpy(int)

    def aucs(r):
        return {k: np.array([roc_auc_score(Y[r, j], P[k][r, j]) if 0 < Y[r, j].sum() < len(r) else np.nan
                             for j in range(len(labs))]) for k in P}

    full = aucs(np.arange(len(vids)))
    rng = np.random.default_rng(0)
    up = np.unique(pat)
    idx = {p: np.nonzero(pat == p)[0] for p in up}
    weak = [labs.index(w) for w in WEAK]
    bl, bm, bw = ({p: [] for p in PAIRS} for _ in range(3))
    for _ in range(1000):
        a = aucs(np.concatenate([idx[p] for p in rng.choice(up, len(up))]))
        for x, y in PAIRS:
            d = a[x] - a[y]
            bl[(x, y)].append(d)
            bm[(x, y)].append(np.nanmean(d))
            bw[(x, y)].append(np.nanmean(d[weak]))
    rows = []
    for j, l in enumerate(labs):
        row = {"finding": l, "weak": l in WEAK, "n_pos": int(Y[:, j].sum()), **{k: full[k][j] for k in P}}
        for x, y in PAIRS:
            lo, hi = np.nanpercentile(np.array(bl[(x, y)])[:, j], [2.5, 97.5])
            row.update({f"{x}-{y}": full[x][j] - full[y][j], f"{x}-{y}_lo": lo, f"{x}-{y}_hi": hi})
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "probe_per_finding.csv", index=False)
    summ = []
    for x, y in PAIRS:
        lo_l, hi_l = np.nanpercentile(np.array(bl[(x, y)]), [2.5, 97.5], axis=0)
        summ.append({"pair": f"{x} vs {y}", "macro": np.nanmean(full[x] - full[y]),
                     "macro_lo": np.percentile(bm[(x, y)], 2.5), "macro_hi": np.percentile(bm[(x, y)], 97.5),
                     "weak7": np.nanmean((full[x] - full[y])[weak]),
                     "weak7_lo": np.percentile(bw[(x, y)], 2.5), "weak7_hi": np.percentile(bw[(x, y)], 97.5),
                     "up": ", ".join(labs[j] for j in np.nonzero(lo_l > 0)[0]),
                     "down": ", ".join(labs[j] for j in np.nonzero(hi_l < 0)[0])})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "probe_summary.csv", index=False)
    g = s.iloc[0]
    passed = g.weak7 >= 0.01 and g.weak7_lo > 0 and not g.down
    L = [f"# Phase 5 step 2b: patch-grid probe ({len(vids)} validation scans, Phase-3 LASS slices)", "",
         "Probe macro AUROC: " + ", ".join(f"{k} {np.nanmean(full[k]):.4f}" for k in P), "",
         "| Comparison | Macro Δ [CI] | Weak-7 Δ [CI] | Findings up (CI) | Findings down (CI) |", "|---|---|---|---|---|"]
    for _, q in s.iterrows():
        L.append(f"| {q.pair} | {q.macro:+.4f} [{q.macro_lo:+.4f}, {q.macro_hi:+.4f}] | {q.weak7:+.4f} "
                 f"[{q.weak7_lo:+.4f}, {q.weak7_hi:+.4f}] | {q.up or '–'} | {q.down or '–'} |")
    L += ["", f"**Gate (grid vs cls: weak-7 ≥ +0.01 with CI above 0, nothing clearly worse): {'PASS' if passed else 'FAIL'}**", "",
          "## Per finding (probe AUROC)", "", r[["finding", "weak", "n_pos", *P, "grid-cls", "grid-cmm", "cmm_grid-cmm"]]
          .sort_values("cls").round(4).to_string(index=False)]
    (OUT / "probe.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(PAIRS)]))


if __name__ == "__main__":
    main()
