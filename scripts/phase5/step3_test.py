"""Phase 5 step 3: the named Phase-5 LASS model vs Phase 2, Phase-3 LASS and the equal-data Phase-2 control (p5x_p2),
on VALIDATION and on CT-RATE TEST (scored once). 5-seed ensembles, paired patient bootstrap (1,000).

Writes outputs/phase5/step3/final_{macro,per_finding}.csv and final.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4")); sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C  # noqa: E402
from compare_lass import run_dir  # noqa: E402
from step0b_lass_rootcause import WEAK, auc_cols  # noqa: E402


def ap_cols(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Average precision (AUPRC) per column, as sklearn's average_precision_score for untied scores; works on
    bootstrap resamples with repeated rows."""
    o = np.argsort(-p, axis=0, kind="stable")
    ys = np.take_along_axis(y, o, 0)
    prec = np.cumsum(ys, 0) / np.arange(1, len(y) + 1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (prec * ys).sum(0) / ys.sum(0)

OUT = ROOT / "outputs/phase5/step3"
MODELS = {  # name -> (run dirs averaged, slices read per scan on val)
    "Phase 2 (6.8k train, all slices)": [C.P2],
    "Phase-3 LASS (6.8k)": [run_dir("p3_ts_lass_fl_16+16_learned_exit")],
    "Phase 2 control (12.8k train, all slices)": [run_dir("p5x_p2")],
    "Phase-5 LASS (12.8k, 4-head ensemble)": [run_dir(n) for n in ("p5x_lass", "p5x_qmil_tf_q4", "p5x_cmm_abmil", "p5x_cmm_qmil_tf_q4")],
    "Phase-5 LASS, LASS head only (12.8k)": [run_dir("p5x_lass")],
}
PAIRS = [("Phase-5 LASS (12.8k, 4-head ensemble)", "Phase 2 (6.8k train, all slices)"),
         ("Phase-5 LASS (12.8k, 4-head ensemble)", "Phase-3 LASS (6.8k)"),
         ("Phase-5 LASS (12.8k, 4-head ensemble)", "Phase 2 control (12.8k train, all slices)"),
         ("Phase-5 LASS, LASS head only (12.8k)", "Phase 2 control (12.8k train, all slices)"),
         ("Phase 2 control (12.8k train, all slices)", "Phase 2 (6.8k train, all slices)")]


def load(split):
    labs = C.labels()
    base = C.ensemble(split, C.P2).set_index("volume_id").sort_index()
    vids = base.index.to_numpy()
    y = base[[f"true_{l}" for l in labs]].to_numpy(float); pat = base["patient_id"].to_numpy()
    P = {}
    for k, dirs in MODELS.items():
        ps = []
        for d in dirs:
            df = C.ensemble(split, d).set_index("volume_id").reindex(vids)
            assert C.ensemble(split, d).attrs["seeds"] == 5, f"{d}: not 5 seeds on {split}"
            a = df[[f"prob_{l}" for l in labs]].to_numpy(float)
            assert not np.isnan(a).any(), f"{d}: missing {split} scans"
            ps.append(a)
        P[k] = np.mean(ps, axis=0)
    return labs, y, pat, P


def main():
    macro, per = [], []
    for split in ("val", "test"):
        labs, y, pat, P = load(split)
        weak = [labs.index(w) for w in WEAK]
        rng = np.random.default_rng(0); up = np.unique(pat); rows = {p: np.nonzero(pat == p)[0] for p in up}
        D = {p: [] for p in PAIRS}; DA = {p: [] for p in PAIRS}
        for _ in range(1000):
            r = np.concatenate([rows[p] for p in rng.choice(up, len(up))])
            a = {k: auc_cols(y[r], v[r]) for k, v in P.items()}
            ap = {k: ap_cols(y[r], v[r]) for k, v in P.items()}
            for p in PAIRS:
                D[p].append(a[p[0]] - a[p[1]]); DA[p].append(ap[p[0]] - ap[p[1]])
        A = {k: auc_cols(y, v) for k, v in P.items()}
        AP = {k: ap_cols(y, v) for k, v in P.items()}
        for k in MODELS:
            macro.append(dict(split=split, kind="model", model=k, auroc=np.nanmean(A[k]), weak7=np.nanmean(A[k][weak]),
                              auprc=np.nanmean(AP[k]), weak7_ap=np.nanmean(AP[k][weak]), n=len(y)))
        for p in PAIRS:
            d = np.array(D[p]); lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0); m = np.nanmean(d, 1); w = np.nanmean(d[:, weak], 1)
            da = np.array(DA[p]); alo, ahi = np.nanpercentile(da, [2.5, 97.5], axis=0); ma = np.nanmean(da, 1)
            wa = np.nanmean(da[:, weak], 1)
            dd = A[p[0]] - A[p[1]]; dap = AP[p[0]] - AP[p[1]]
            macro.append(dict(split=split, kind="pair", model=f"{p[0]} vs {p[1]}", auroc=np.nanmean(dd), lo=np.percentile(m, 2.5),
                              hi=np.percentile(m, 97.5), weak7=np.nanmean(dd[weak]), wlo=np.percentile(w, 2.5), whi=np.percentile(w, 97.5),
                              up=int((lo > 0).sum()), down=int((hi < 0).sum()),
                              up_names=", ".join(labs[i] for i in np.nonzero(lo > 0)[0]),
                              down_names=", ".join(labs[i] for i in np.nonzero(hi < 0)[0]),
                              auprc=np.nanmean(dap), aplo=np.percentile(ma, 2.5), aphi=np.percentile(ma, 97.5),
                              weak7_ap=np.nanmean(dap[weak]), wap_lo=np.percentile(wa, 2.5), wap_hi=np.percentile(wa, 97.5),
                              ap_up=int((alo > 0).sum()), ap_down=int((ahi < 0).sum()),
                              ap_up_names=", ".join(labs[i] for i in np.nonzero(alo > 0)[0]),
                              ap_down_names=", ".join(labs[i] for i in np.nonzero(ahi < 0)[0])))
            for i, l in enumerate(labs):
                per.append(dict(split=split, pair=f"{p[0]} vs {p[1]}", finding=l, new=A[p[0]][i], old=A[p[1]][i], d=dd[i], lo=lo[i], hi=hi[i],
                                new_ap=AP[p[0]][i], old_ap=AP[p[1]][i], dap=dap[i], aplo=alo[i], aphi=ahi[i]))
    m = pd.DataFrame(macro); m.to_csv(OUT / "final_macro.csv", index=False); pd.DataFrame(per).to_csv(OUT / "final_per_finding.csv", index=False)
    lines = ["# Phase 5 step 3: final comparison (val, then CT-RATE test scored once; 1,000 patient bootstraps)", ""]
    for split in ("val", "test"):
        s = m[m.split == split]
        lines += [f"## {split} ({int(s.n.dropna().iloc[0])} scans)", "", "| Model | macro AUROC | weak-7 AUROC | macro AUPRC | weak-7 AUPRC |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r.model} | {r.auroc:.4f} | {r.weak7:.4f} | {r.auprc:.4f} | {r.weak7_ap:.4f} |" for r in s[s.kind == "model"].itertuples()]
        lines += ["", "| Pair | Δ macro AUROC [CI] | Δ weak-7 AUROC [CI] | AUROC up / down | Δ macro AUPRC [CI] | Δ weak-7 AUPRC [CI] | AUPRC up / down |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.model} | {r.auroc:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | {r.weak7:+.4f} [{r.wlo:+.4f}, {r.whi:+.4f}] | {r.up:.0f} / {r.down:.0f} "
                  f"| {r.auprc:+.4f} [{r.aplo:+.4f}, {r.aphi:+.4f}] | {r.weak7_ap:+.4f} [{r.wap_lo:+.4f}, {r.wap_hi:+.4f}] | {r.ap_up:.0f} / {r.ap_down:.0f} |"
                  for r in s[s.kind == "pair"].itertuples()]
        lines += [""]
    (OUT / "final.md").write_text("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
