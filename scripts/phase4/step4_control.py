"""Phase 4, step 4 control: cross-aggregator ensembles vs a SEED-MATCHED Phase 2.

    python scripts/phase4/step4_control.py val  p4_qmil_tf_q4 p4_cmm_abmil p4_cmm_qmil_tf_q4
    python scripts/phase4/step4_control.py test p4_qmil_tf_q4 p4_cmm_abmil p4_cmm_qmil_tf_q4   (once, see outputs/phase4/step4/test_plan.md)

The 10-seed Phase 2 is 0b5dffaa seeds 0-4 + p4_p2_more_seeds (same recipe, seeds 5-9). Each ensemble averages the
5-seed ensembles of its runs with equal weight. Paired patient bootstrap, 1,000 resamples.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, common as C, step4_compare as S
split = sys.argv[1] if len(sys.argv) > 1 else "val"
labs = C.labels(); ref = C.ensemble(split); y, p2a, pat = S.arrays(ref, labs)
def get(n):
    e = C.ensemble(split, S.run_dir(n)).set_index("volume_id").loc[ref["volume_id"]].reset_index(); return S.arrays(e, labs)[1]
P = {"p2": p2a, "p2more": get("p4_p2_more_seeds")}
for n in sys.argv[2:]: P[n] = get(n)
p2_10 = (P["p2"] + P["p2more"]) / 2
w = [labs.index(l) for l in S.WEAK]
def rep(tag, p, base):
    lab = np.asarray(S.M.auroc_per_label(y, p)); rl = np.asarray(S.M.auroc_per_label(y, base))
    (alo, ahi), (plo, phi), labci = S.boot(y, p, base, pat, 1000)
    dap = np.nanmean(S.M.auprc_per_label(y, p)) - np.nanmean(S.M.auprc_per_label(y, base))
    print(f"{tag:58s} auroc {np.nanmean(lab):.4f} d {np.nanmean(lab-rl):+.4f} [{alo:+.4f},{ahi:+.4f}]  d_auprc {dap:+.4f} [{plo:+.4f},{phi:+.4f}]  weak7 {np.mean((lab-rl)[w]):+.4f}  clear up/down {(labci[0]>0).sum()}/{(labci[1]<0).sum()}", flush=True)
    return lab - rl, labci
print(f"{split}: Phase 2 5 seeds {np.nanmean(S.M.auroc_per_label(y, p2a)):.4f}")
rep("P2 10 seeds  vs  P2 5 seeds", p2_10, p2a)
rep("P2 seeds 5-9 alone  vs  P2 seeds 0-4", P["p2more"], p2a)
for c in [["p4_win_abmil"], ["p4_qmil_tf_q4"], ["p4_cmm_qmil_tf_q4"], ["p4_qmil_tf_q4", "p4_cmm_qmil_tf_q4"], ["p4_qmil_tf_q4", "p4_cmm_abmil", "p4_cmm_qmil_tf_q4"]]:
    if not all(k in P for k in c): continue
    p = np.mean([P["p2"]] + [P[k] for k in c], 0)
    d, ci = rep("P2 + " + " + ".join(c) + "  vs  P2 10 seeds", p, p2_10)
    print("     clear:", {labs[i]: round(float(d[i]), 4) for i in range(len(labs)) if ci[0][i] > 0 or ci[1][i] < 0})
