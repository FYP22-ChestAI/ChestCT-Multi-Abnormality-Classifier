"""Phase 4, step 2: look at the most confident mistakes.  VALIDATION only.

(a) Label audit against the report text. For each finding, a keyword + negation rule reads the Findings/Impressions
    of the report. We compare how often the report POSITIVELY mentions the finding in:
        top-FP  = the 50 label-negative scans the model is most sure are positive
        rand-TN = 200 random label-negative scans          (the rule's own false-mention rate)
        top-FN  = the 50 label-positive scans the model is most sure are negative
        rand-TP = 200 random label-positive scans          (the rule's own hit rate)
    top-FP >> rand-TN  -> many "false positives" are findings the report does describe (label noise, model right).
    top-FN << rand-TP  -> many "missed" positives are not clearly described (weak/ambiguous labels).
(b) Where the per-finding attention goes along z (Phase-2 ensemble attention, teacher.npz): centre of mass
    (0 = first slice, foot end; 1 = head end) and how concentrated it is, for TP vs FN.

    python scripts/phase4/step2_mistakes.py   -> outputs/phase4/step2/*.csv, examples.md, summary.md
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import common as C

OUT = C.OUT / "step2"
TEACHER = C.ROOT / "outputs/selection/teacher/teacher.npz"

KEYWORDS = {
    "lung_nodule": r"nodul",
    "bronchiectasis": r"bronchiecta",
    "pulmonary_fibrotic_sequela": r"fibro|sequela",
    "lymphadenopathy": r"lymphadenopath|lymph node",
    "hiatal_hernia": r"hiat\w* hernia",
    "atelectasis": r"atelecta",
    "peribronchial_thickening": r"peribronchial|bronchial wall thicken|thickening of the bronchial wall|bronchial wall",
    "emphysema": r"emphysem",
    "lung_opacity": r"opacit|ground[- ]glass|densit",
    "consolidation": r"consolidat",
    "interlobular_septal_thickening": r"septal thicken|interlobular sept|septal",
    "pericardial_effusion": r"pericardial effusion|pericardial fluid|pericardial thicken",
    "mosaic_attenuation_pattern": r"mosaic",
    "medical_material": r"stent|catheter|pacemaker|prosthe|clip|port\b|tube|wire|sternotomy|valve",
    "coronary_artery_wall_calcification": r"coronar\w* .*calcif|calcif\w* .*coronar",
    "arterial_wall_calcification": r"calcif\w* (plaque|atheroma)|atherosclero|(aort\w*|arter\w*).*calcif",
    "cardiomegaly": r"cardiomegal|heart (size|dimensions?) (is |was )?(increased|enlarged)|enlarged heart",
    "pleural_effusion": r"pleural effusion|pleural fluid",
}
NEG = re.compile(r"\b(no|not|without|absence|absent|neither|nor|negative|free of|ruled out|unremarkable)\b", re.I)


def positive_mention(text: str, kw: str) -> bool:
    pat = re.compile(kw, re.I)
    for sent in re.split(r"(?<=[.;])\s+", str(text)):
        if pat.search(sent) and not NEG.search(sent):
            return True
    return False


def attention_stats(vids: list[str], labs: list[str]) -> pd.DataFrame:
    z = np.load(TEACHER, allow_pickle=False)
    ids = z["val_volume_ids"].astype(str)
    pos = {v: i for i, v in enumerate(ids)}
    off, att = z["val_offsets"], z["val_att"]
    rows = []
    for v in vids:
        i = pos[v]
        a = att[:, off[i]:off[i + 1]].astype(np.float64)        # (C, n)
        n = a.shape[1]
        zz = np.linspace(0, 1, n)
        com = a @ zz
        # share of attention on the 10% most-attended slices = concentration
        k = max(1, n // 10)
        top = np.sort(a, axis=1)[:, -k:].sum(1)
        for c, l in enumerate(labs):
            rows.append({"volume_id": v, "finding": l, "z_com": com[c], "top10_share": top[c]})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, labs = C.joined("val")
    rng = np.random.default_rng(0)
    audit, examples = [], []
    for l in labs:
        y, s = df[f"true_{l}"].to_numpy(), df[f"prob_{l}"].to_numpy()
        ment = df["text"].map(lambda t: positive_mention(t, KEYWORDS[l])).to_numpy()
        neg, pos_ = np.nonzero(y == 0)[0], np.nonzero(y == 1)[0]
        top_fp = neg[np.argsort(-s[neg])[:50]]
        top_fn = pos_[np.argsort(s[pos_])[:50]]
        rtn = rng.choice(neg, min(200, len(neg)), replace=False)
        rtp = rng.choice(pos_, min(200, len(pos_)), replace=False)
        # agreement of the rule with the labels over all validation scans
        sens = ment[y == 1].mean()
        spec = 1 - ment[y == 0].mean()
        audit.append({"finding": l, "rule_sens_vs_label": sens, "rule_spec_vs_label": spec,
                      "mention_topFP": ment[top_fp].mean(), "mention_randTN": ment[rtn].mean(),
                      "mention_topFN": ment[top_fn].mean(), "mention_randTP": ment[rtp].mean(),
                      "topFP_min_prob": s[top_fp].min(), "topFN_max_prob": s[top_fn].max()})
        for kind, idx in (("FP", top_fp[:6]), ("FN", top_fn[:6])):
            for i in idx:
                sents = [x for x in re.split(r"(?<=[.;])\s+", str(df["text"].iat[i])) if re.search(KEYWORDS[l], x, re.I)]
                examples.append({"finding": l, "kind": kind, "volume_id": df["volume_id"].iat[i], "prob": s[i],
                                 "mentions": " | ".join(sents)[:600] or "(finding not mentioned)",
                                 "impression": str(df["Impressions_EN"].iat[i])[:400]})
    au = pd.DataFrame(audit)
    au["fp_excess"] = au["mention_topFP"] - au["mention_randTN"]
    au["fn_deficit"] = au["mention_randTP"] - au["mention_topFN"]
    au = au.sort_values("fp_excess", ascending=False)
    au.to_csv(OUT / "label_audit.csv", index=False)
    ex = pd.DataFrame(examples)
    ex.to_csv(OUT / "examples.csv", index=False)

    att = attention_stats(df["volume_id"].tolist(), labs)
    lab_long = df.melt(id_vars=["volume_id"], value_vars=[f"true_{l}" for l in labs], var_name="finding", value_name="y")
    lab_long["finding"] = lab_long["finding"].str[5:]
    prob_long = df.melt(id_vars=["volume_id"], value_vars=[f"prob_{l}" for l in labs], var_name="finding", value_name="p")
    prob_long["finding"] = prob_long["finding"].str[5:]
    att = att.merge(lab_long, on=["volume_id", "finding"]).merge(prob_long, on=["volume_id", "finding"])
    att.to_csv(OUT / "attention_per_scan.csv", index=False)
    # positives split at the median prob: confident hits vs low-scored positives
    rows = []
    for l in labs:
        a = att[att.finding == l]
        p = a[a.y == 1]
        med = p["p"].median()
        hit, miss, negs = p[p.p >= med], p[p.p < med], a[a.y == 0]
        rows.append({"finding": l, "z_com_hit": hit.z_com.mean(), "z_com_miss": miss.z_com.mean(), "z_com_neg": negs.z_com.mean(),
                     "z_com_sd_pos": p.z_com.std(), "top10_hit": hit.top10_share.mean(), "top10_miss": miss.top10_share.mean(),
                     "top10_neg": negs.top10_share.mean()})
    az = pd.DataFrame(rows)
    az.to_csv(OUT / "attention_summary.csv", index=False)

    with open(OUT / "summary.md", "w") as fh:
        fh.write("# Step 2 — confident mistakes (validation)\n\n## Label audit (positive mention of the finding in the report)\n\n")
        fh.write(au.round(3).to_string(index=False) + "\n\n## Attention along z (0 = foot, 1 = head)\n\n")
        fh.write(az.round(3).to_string(index=False) + "\n")
    with open(OUT / "examples.md", "w") as fh:
        for l in ["lung_nodule", "bronchiectasis", "pulmonary_fibrotic_sequela", "lymphadenopathy", "hiatal_hernia", "atelectasis"]:
            fh.write(f"\n## {l}\n")
            for _, r in ex[ex.finding == l].iterrows():
                fh.write(f"- **{r.kind}** p={r.prob:.2f} {r.volume_id}: {r.mentions}\n")
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
