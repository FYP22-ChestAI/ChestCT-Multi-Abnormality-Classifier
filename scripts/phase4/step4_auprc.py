"""Phase 4, step 4: the full AUPRC view of the fixes and the aggregator ensembles (added in Phase 5).

step4_compare.py / step4_control.py reported only the macro AUPRC change; this adds the absolute macro AUPRC, the weak-7
AUPRC and the per-finding AUPRC changes with intervals, from the same saved predictions (no retraining, no new test
scoring: test rows only for the runs that were already scored on test).

    python scripts/phase4/step4_auprc.py

Single fixes are compared with Phase 2 (5 seeds), ensembles with the seed-matched 10-seed Phase 2, as in step 4.
Paired patient bootstrap, 1,000 resamples. Writes outputs/phase4/step4/auprc_macro.csv and auprc_per_finding.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4")); sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C  # noqa: E402
import step4_compare as S  # noqa: E402
from step3_test import ap_cols  # noqa: E402

OUT = ROOT / "outputs/phase4/step4"
FIXES = ["p4_qmil_none", "p4_qmil_conv", "p4_qmil_tf", "p4_qmil_tf_q4", "p4_cmm_abmil", "p4_cmm_qmil_tf_q4", "p4_win_abmil"]
ENSEMBLES = [["p4_qmil_tf_q4"], ["p4_cmm_qmil_tf_q4"], ["p4_qmil_tf_q4", "p4_cmm_qmil_tf_q4"],
             ["p4_qmil_tf_q4", "p4_cmm_abmil", "p4_cmm_qmil_tf_q4"]]


def main():
    labs = C.labels(); weak = [labs.index(l) for l in S.WEAK]
    macro, per = [], []
    for split in ("val", "test"):
        ref = C.ensemble(split).set_index("volume_id").sort_index()
        vids = ref.index.to_numpy(); pat = ref["patient_id"].to_numpy()
        y = ref[[f"true_{l}" for l in labs]].to_numpy(float)
        P = {"P2": ref[[f"prob_{l}" for l in labs]].to_numpy(float)}
        for n in FIXES + ["p4_p2_more_seeds"]:
            try:
                e = C.ensemble(split, S.run_dir(n)).set_index("volume_id").reindex(vids)
            except FileNotFoundError:
                continue  # not scored on this split
            P[n] = e[[f"prob_{l}" for l in labs]].to_numpy(float)
        cmp = [(n, "single fix", P[n], "P2") for n in FIXES if n in P]
        if "p4_p2_more_seeds" in P:
            P["P2 10 seeds"] = (P["P2"] + P["p4_p2_more_seeds"]) / 2
            cmp.append(("P2 10 seeds  vs  P2 5 seeds", "seed control", P["P2 10 seeds"], "P2"))
            for c in ENSEMBLES:
                if all(k in P for k in c):
                    cmp.append(("P2 + " + " + ".join(c) + "  vs  P2 10 seeds", "ensemble",
                                np.mean([P["P2"]] + [P[k] for k in c], 0), "P2 10 seeds"))
        rng = np.random.default_rng(0); up = np.unique(pat); rows = {p: np.nonzero(pat == p)[0] for p in up}
        boots = [np.concatenate([rows[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
        base_cache = {}
        for tag, kind, p, base in cmp:
            b = P[base]
            D = []
            for r in boots:
                if (base, id(r)) not in base_cache:
                    base_cache[(base, id(r))] = ap_cols(y[r], b[r])
                D.append(ap_cols(y[r], p[r]) - base_cache[(base, id(r))])
            D = np.array(D); lo, hi = np.nanpercentile(D, [2.5, 97.5], axis=0)
            a, a0 = ap_cols(y, p), ap_cols(y, b); d = a - a0
            m, w = np.nanmean(D, 1), np.nanmean(D[:, weak], 1)
            macro.append(dict(split=split, kind=kind, tag=tag, base=base, auprc=np.nanmean(a), base_auprc=np.nanmean(a0),
                              d=np.nanmean(d), lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5),
                              weak7=np.nanmean(a[weak]), d_weak7=np.nanmean(d[weak]), wlo=np.percentile(w, 2.5),
                              whi=np.percentile(w, 97.5), up=int((lo > 0).sum()), down=int((hi < 0).sum()),
                              up_names=", ".join(labs[i] for i in np.nonzero(lo > 0)[0]),
                              down_names=", ".join(labs[i] for i in np.nonzero(hi < 0)[0])))
            for i, l in enumerate(labs):
                per.append(dict(split=split, tag=tag, finding=l, base=a0[i], auprc=a[i], d=d[i], lo=lo[i], hi=hi[i]))
            print(f"{split:4s} {tag:60s} AUPRC {np.nanmean(a):.4f} d {np.nanmean(d):+.4f} [{np.percentile(m, 2.5):+.4f},"
                  f"{np.percentile(m, 97.5):+.4f}] weak7 {np.nanmean(d[weak]):+.4f} up/down {(lo > 0).sum()}/{(hi < 0).sum()}",
                  flush=True)
    pd.DataFrame(macro).to_csv(OUT / "auprc_macro.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / "auprc_per_finding.csv", index=False)
    print(f"wrote {OUT / 'auprc_macro.csv'} and auprc_per_finding.csv")


if __name__ == "__main__":
    main()
