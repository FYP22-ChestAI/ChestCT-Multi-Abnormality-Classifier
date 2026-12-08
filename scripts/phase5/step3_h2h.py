"""Step 3: paired patient-bootstrap head-to-head of the +5k-train ensemble vs step 1 (val)."""
import sys; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4")); sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C
from compare_lass import probs
from step0b_lass_rootcause import auc_cols, WEAK

S1 = "p3_ts_lass_fl_16%16_learned_exit+p5_lass_qmil_tf_q4+p5_lass_cmm_abmil+p5_lass_cmm_qmil_tf_q4"
NEW = "p5x_lass+p5x_qmil_tf_q4+p5x_cmm_abmil+p5x_cmm_qmil_tf_q4"
PAIRS = [("p5x_ens", S1), ("p5x_lass", "p3_ts_lass_fl_16%16_learned_exit"), ("p5x_qmil_tf_q4", "p5_lass_qmil_tf_q4"),
         ("p5x_cmm_abmil", "p5_lass_cmm_abmil"), ("p5x_cmm_qmil_tf_q4", "p5_lass_cmm_qmil_tf_q4")]
labs = C.labels(); base = C.ensemble("val").set_index("volume_id").sort_index()
vids = base.index.to_numpy(); y = base[[f"true_{l}" for l in labs]].to_numpy(float); pat = base["patient_id"].to_numpy()
spec = lambda k: NEW if k == "p5x_ens" else k
P = {k: probs(spec(k), vids, labs) for p in PAIRS for k in p}
weak = [labs.index(w) for w in WEAK]
rng = np.random.default_rng(0); up = np.unique(pat); rows = {p: np.nonzero(pat == p)[0] for p in up}
dl = {p: [] for p in PAIRS}
for _ in range(1000):
    r = np.concatenate([rows[p] for p in rng.choice(up, len(up))])
    a = {k: auc_cols(y[r], v[r]) for k, v in P.items()}
    for p in PAIRS: dl[p].append(a[p[0]] - a[p[1]])
A = {k: auc_cols(y, v) for k, v in P.items()}
out, per = [], []
for p in PAIRS:
    D = np.array(dl[p]); d = A[p[0]] - A[p[1]]
    mac = np.nanmean(D, 1); wk = np.nanmean(D[:, weak], 1); lo, hi = np.nanpercentile(D, [2.5, 97.5], axis=0)
    out.append(dict(new=p[0], old=p[1].replace("%", "+") if p[1] != S1 else "step1_ens", new_auc=np.nanmean(A[p[0]]), old_auc=np.nanmean(A[p[1]]),
                    d=np.nanmean(d), lo=np.percentile(mac, 2.5), hi=np.percentile(mac, 97.5),
                    weak7=np.nanmean(d[weak]), wlo=np.percentile(wk, 2.5), whi=np.percentile(wk, 97.5),
                    up=int((lo > 0).sum()), down=int((hi < 0).sum())))
    if p[0] == "p5x_ens":
        per = pd.DataFrame(dict(finding=labs, step1=A[p[1]], p5x=A[p[0]], d=d, lo=lo, hi=hi, weak=[l in WEAK for l in labs]))
o = pd.DataFrame(out); o.to_csv(ROOT / "outputs/phase5/step3/h2h.csv", index=False)
per.to_csv(ROOT / "outputs/phase5/step3/h2h_per_finding.csv", index=False)
pd.set_option("display.width", 200)
print(o.round(4).to_string(index=False)); print(per.round(4).sort_values("d").to_string(index=False))
