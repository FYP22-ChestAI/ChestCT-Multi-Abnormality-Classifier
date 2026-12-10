"""Phase 5 step 7: every aggregator with full slices and with LASS slices, the primary method, and the two 4-aggregator ensembles
(plan: outputs/phase5/step7_plan.md). Validation and CT-RATE test (each model scored once), AUROC and AUPRC, paired patient
bootstrap (1,000 resamples, the same resamples for every pair).

    python scripts/phase5/step7_grid.py

Writes outputs/phase5/step7/grid_models.csv, grid_pairs.csv, grid_per_finding.csv and grid.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4")); sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C  # noqa: E402
from compare_lass import run_dir  # noqa: E402
from step0b_lass_rootcause import WEAK, auc_cols  # noqa: E402
from step3_test import ap_cols  # noqa: E402

OUT = ROOT / "outputs/phase5/step7"
AGG = {  # key -> (label, full-slice run, LASS run, head MFLOPs per scan on 22 slices, slice vector)
    "abmil": ("ABMIL (CLS)", "p5x_p2", "p5x_lass", 14.7, "1024-d"),
    "qmil": ("Query MIL (CLS)", "p5x_full_qmil_tf_q4", "p5x_qmil_tf_q4", 18.3, "1024-d"),
    "cmm_abmil": ("ABMIL (CLS+mean+max)", "p5x_full_cmm_abmil", "p5x_cmm_abmil", 37.8, "3072-d"),
    "cmm_qmil": ("Query MIL (CLS+mean+max)", "p5x_full_cmm_qmil_tf_q4", "p5x_cmm_qmil_tf_q4", 41.4, "3072-d"),
}
PRIMARY = "qmil"
COMPUTE = {"full": 100.0, "lass": 10.0}   # encoder compute, % of Phase 2 (Phase-3 LASS selection: 22.1 of ~226 slices)
SLICES = {"full": "all (~226)", "lass": "22.1"}


def models() -> dict[str, dict]:
    m = {}
    for k, (lab, full, lass, fl, vec) in AGG.items():
        m[f"full_{k}"] = dict(label=f"Full slices + {lab}", slices="full", agg=k, runs=[full], heads=1, flops=fl, vec=vec)
        m[f"lass_{k}"] = dict(label=f"LASS + {lab}" + (" ★ primary" if k == PRIMARY else ""), slices="lass", agg=k, runs=[lass],
                              heads=1, flops=fl, vec=vec)
    tot = sum(v[3] for v in AGG.values())
    m["full_ens"] = dict(label="Full slices + 4-aggregator ensemble", slices="full", agg="ens", runs=[v[1] for v in AGG.values()],
                         heads=4, flops=tot, vec="1024-d + 3072-d")
    m["lass_ens"] = dict(label="LASS + 4-aggregator ensemble", slices="lass", agg="ens", runs=[v[2] for v in AGG.values()],
                         heads=4, flops=tot, vec="1024-d + 3072-d")
    return m


PAIRS = [  # (group, new, old)
    ("main", f"lass_{PRIMARY}", "full_abmil"),
    ("selection cost", "lass_abmil", "full_abmil"), ("selection cost", "lass_qmil", "full_qmil"),
    ("selection cost", "lass_cmm_abmil", "full_cmm_abmil"), ("selection cost", "lass_cmm_qmil", "full_cmm_qmil"),
    ("selection cost", "lass_ens", "full_ens"),
    ("aggregator on LASS", "lass_qmil", "lass_abmil"), ("aggregator on LASS", "lass_cmm_abmil", "lass_abmil"),
    ("aggregator on LASS", "lass_cmm_qmil", "lass_abmil"),
    ("aggregator on full", "full_qmil", "full_abmil"), ("aggregator on full", "full_cmm_abmil", "full_abmil"),
    ("aggregator on full", "full_cmm_qmil", "full_abmil"),
    ("ensemble benefit", "lass_ens", f"lass_{PRIMARY}"), ("ensemble benefit", "full_ens", "full_abmil"),
    ("ensemble benefit", "lass_ens", "full_abmil"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = models()
    labs = C.labels(); weak = [labs.index(w) for w in WEAK]
    mrows, prows, frows = [], [], []
    for split in ("val", "test"):
        ref = C.ensemble(split).set_index("volume_id").sort_index()
        vids, pat = ref.index.to_numpy(), ref["patient_id"].to_numpy()
        y = ref[[f"true_{l}" for l in labs]].to_numpy(float)
        P = {}
        for k, m in M.items():
            parts = []
            for r in m["runs"]:
                e = C.ensemble(split, run_dir(r))
                assert e.attrs["seeds"] == 5, f"{r}: {e.attrs['seeds']} seeds on {split}"
                a = e.set_index("volume_id").reindex(vids)[[f"prob_{l}" for l in labs]].to_numpy(float)
                assert not np.isnan(a).any(), f"{r}: missing {split} scans"
                parts.append(a)
            P[k] = np.mean(parts, axis=0)
        A = {k: auc_cols(y, p) for k, p in P.items()}; AP = {k: ap_cols(y, p) for k, p in P.items()}
        for k, m in M.items():
            mrows.append(dict(split=split, key=k, label=m["label"], slices=SLICES[m["slices"]], compute=COMPUTE[m["slices"]],
                              heads=m["heads"], networks=5 * m["heads"], head_mflops=m["flops"], vec=m["vec"],
                              auroc=np.nanmean(A[k]), auprc=np.nanmean(AP[k]), weak7=np.nanmean(A[k][weak]),
                              weak7_ap=np.nanmean(AP[k][weak])))
        rng = np.random.default_rng(0); up = np.unique(pat); rows = {p: np.nonzero(pat == p)[0] for p in up}
        need = sorted({x for _, a, b in PAIRS for x in (a, b)})
        D = {p: ([], []) for p in PAIRS}
        for _ in range(1000):
            r = np.concatenate([rows[p] for p in rng.choice(up, len(up))])
            a = {k: auc_cols(y[r], P[k][r]) for k in need}; ap = {k: ap_cols(y[r], P[k][r]) for k in need}
            for p in PAIRS:
                D[p][0].append(a[p[1]] - a[p[2]]); D[p][1].append(ap[p[1]] - ap[p[2]])
        for p in PAIRS:
            g, n, o = p
            row = dict(split=split, group=g, new=n, old=o, label=f"{M[n]['label']} vs {M[o]['label']}")
            for tag, (cur, base), boot in (("auroc", (A[n], A[o]), D[p][0]), ("auprc", (AP[n], AP[o]), D[p][1])):
                b = np.array(boot); lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
                m_, w_ = np.nanmean(b, 1), np.nanmean(b[:, weak], 1); d = cur - base
                row.update({tag: np.nanmean(d), f"{tag}_lo": np.percentile(m_, 2.5), f"{tag}_hi": np.percentile(m_, 97.5),
                            f"{tag}_weak7": np.nanmean(d[weak]), f"{tag}_wlo": np.percentile(w_, 2.5), f"{tag}_whi": np.percentile(w_, 97.5),
                            f"{tag}_up": int((lo > 0).sum()), f"{tag}_down": int((hi < 0).sum()),
                            f"{tag}_up_names": ", ".join(labs[i] for i in np.nonzero(lo > 0)[0]),
                            f"{tag}_down_names": ", ".join(labs[i] for i in np.nonzero(hi < 0)[0])})
                for i, l in enumerate(labs):
                    frows.append(dict(split=split, group=g, new=n, old=o, metric=tag, finding=l, old_value=base[i],
                                      new_value=cur[i], d=d[i], lo=lo[i], hi=hi[i]))
            prows.append(row)
    mm, pp = pd.DataFrame(mrows), pd.DataFrame(prows)
    mm.to_csv(OUT / "grid_models.csv", index=False); pp.to_csv(OUT / "grid_pairs.csv", index=False)
    pd.DataFrame(frows).to_csv(OUT / "grid_per_finding.csv", index=False)
    lines = ["# Phase 5 step 7: full slices vs LASS for every aggregator (12,775 train scans; 5 seeds per aggregator)", "",
             "Plan: `outputs/phase5/step7_plan.md`. Primary = LASS + query MIL (CLS), chosen on validation before these runs.", ""]
    for split in ("val", "test"):
        s = mm[mm.split == split]
        lines += [f"## {split}", "", "| Model | slices | encoder % | networks | AUROC | AUPRC | weak-7 AUROC | weak-7 AUPRC |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.label} | {r.slices} | {r.compute:.0f} | {r.networks} | {r.auroc:.4f} | {r.auprc:.4f} | {r.weak7:.4f} | {r.weak7_ap:.4f} |"
                  for r in s.itertuples()]
        lines += ["", "| Group | Pair | Δ AUROC [CI] | Δ AUPRC [CI] | Δ weak-7 AUROC | AUROC up/down | AUPRC up/down |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.group} | {r.label} | {r.auroc:+.4f} [{r.auroc_lo:+.4f}, {r.auroc_hi:+.4f}] | {r.auprc:+.4f} [{r.auprc_lo:+.4f}, "
                  f"{r.auprc_hi:+.4f}] | {r.auroc_weak7:+.4f} | {r.auroc_up}/{r.auroc_down} | {r.auprc_up}/{r.auprc_down} |"
                  for r in pp[pp.split == split].itertuples()]
        lines += [""]
    (OUT / "grid.md").write_text("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
