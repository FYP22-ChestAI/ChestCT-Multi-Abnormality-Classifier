"""Collect the Phase-5 numbers for the demo app's Phase-5 page into outputs/phase5/app_data.json.

Reads the comparison outputs written by the Phase-5 scripts (outputs/phase5/compare/, step2/, step3/), so the page shows
exactly the numbers in outputs/phase5/results.md. Re-run after any new Phase-5 comparison:

    python scripts/phase5/make_app_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "outputs/phase5"
OUT = P5 / "app_data.json"

S1 = "p3_ts_lass_fl_16%16_learned_exit+p5_lass_qmil_tf_q4+p5_lass_cmm_abmil+p5_lass_cmm_qmil_tf_q4"
WEAK = ["lung_nodule", "lymphadenopathy", "pulmonary_fibrotic_sequela", "atelectasis", "hiatal_hernia",
        "bronchiectasis", "peribronchial_thickening"]

# Readable names for the comparison tags.
NAMES = {
    S1: "Step 1: LASS slices + 4 aggregator heads",
    "p5_lass_qmil_tf_q4": "Query MIL (transformer, 4 queries)",
    "p5_lass_cmm_abmil": "ABMIL on CLS+mean+max",
    "p5_lass_cmm_qmil_tf_q4": "Query MIL on CLS+mean+max",
    "p3_ts_lass_fl_16%16_learned_exit+p5_lass_qmil_tf_q4": "LASS head + query MIL",
    "p5_lass_qmil_tf_q4+p5_lass_cmm_qmil_tf_q4": "Query MIL + query MIL on CLS+mean+max",
    "p5_lass_qmil_tf_q4+p5_lass_cmm_abmil+p5_lass_cmm_qmil_tf_q4": "3 new heads (no LASS head)",
    "p5_lass_pfexit": "Per-finding exit rule",
    "p3_ts_lass_fl_16%16_learned": "No early exit (always 32 slices)",
    "p5_lass_pfexit_s128_local+p5_lass128_qmil_tf_q4+p5_lass128_cmm_abmil+p5_lass128_cmm_qmil_tf_q4":
        "Step-1 heads on the 128 px scout's slices",
    "p5_lass128_qmil_tf_q4": "Query MIL, 128 px scout slices",
    "p5_lass128_cmm_abmil": "ABMIL on CLS+mean+max, 128 px scout slices",
    "p5_lass128_cmm_qmil_tf_q4": "Query MIL on CLS+mean+max, 128 px scout slices",
}


def macro_rows(name: str) -> list[dict]:
    df = pd.read_csv(P5 / "compare" / f"{name}_macro.csv")
    df["label"] = df["model"].map(lambda m: NAMES.get(m, m))
    return json.loads(df.to_json(orient="records"))


def main():
    D: dict = {"weak": WEAK}

    # ------------------------------------------------------------------ headline: val + one-time test
    fm = pd.read_csv(P5 / "step3/final_macro.csv")
    fp = pd.read_csv(P5 / "step3/final_per_finding.csv")
    D["final_models"] = json.loads(fm[fm.kind == "model"][["split", "model", "auroc", "weak7", "auprc", "weak7_ap", "n"]].to_json(orient="records"))
    D["final_pairs"] = json.loads(fm[fm.kind == "pair"].drop(columns=["kind", "n"]).fillna("").to_json(orient="records"))
    D["final_per_finding"] = json.loads(fp.to_json(orient="records"))

    # ------------------------------------------------------------------ clinical use (step 6: scripts/phase5/step6_model.py)
    model = P5 / "model"
    if (model / "model.json").is_file():
        mj = json.loads((model / "model.json").read_text())
        cd = ROOT / mj["clinical_dir"]
        D["clinical_compare"] = json.loads(pd.read_csv(model / "clinical_compare.csv").to_json(orient="records"))
        pl = pd.read_csv(cd / "per_label.csv")
        pl = pl[pl.group_by == "all"][["label", "n_pos", "auroc", "auroc_ci_low", "auprc", "report_sens", "report_spec",
                                       "report_ppv", "ruleout_sens", "ruleout_npv", "uncertain_rate", "ece"]]
        gate = pd.read_csv(cd / "gate.csv")[["label", "status", "pass_auroc", "pass_sens", "pass_ece", "pass_flip",
                                             "pass_kernel_gap"]]
        ctrl = sorted((ROOT / "outputs/experiments/p5x_p2").glob("*/ensemble/clinical/*__test/gate.csv"))
        if ctrl:
            gate = gate.merge(pd.read_csv(ctrl[-1])[["label", "status"]].rename(columns={"status": "status_control"}),
                              on="label", how="left")
        D["clinical_per_label"] = json.loads(pl.merge(gate, on="label").to_json(orient="records"))
        D["model"] = {k: mj[k] for k in ("name", "description", "selection", "eval", "clinical_dir")}

    # ------------------------------------------------------------------ step by step (validation)
    D["step1"] = macro_rows("step1")
    D["step1b"] = macro_rows("step1b")
    D["step1c_heads128"] = macro_rows("step1c_heads128")
    D["step2_probe"] = json.loads(pd.read_csv(P5 / "step2/probe_summary.csv").fillna("").to_json(orient="records"))
    D["step3_h2h"] = json.loads(pd.read_csv(P5 / "step3/h2h.csv").to_json(orient="records"))
    D["step3_per_finding"] = json.loads(pd.read_csv(P5 / "step3/h2h_per_finding.csv").to_json(orient="records"))

    # Step 1c scout table (one-pass LASS at K = 16; scout quality from scoutq on the val attention maps), as in results.md.
    D["step1c_scouts"] = [
        dict(scout="Phase-3 scout (64 px)", auroc=0.8243, d=-0.0010, peak_hit=0.420, focal6=0.669, cost=0.023),
        dict(scout="64 px, within-stratum loss", auroc=0.8246, d=-0.0007, peak_hit=0.442, focal6=0.669, cost=0.023),
        dict(scout="64 px, sharpened loss", auroc=0.8242, d=-0.0012, peak_hit=0.414, focal6=0.666, cost=0.023),
        dict(scout="96 px", auroc=0.8254, d=0.0001, peak_hit=0.461, focal6=0.709, cost=0.050),
        dict(scout="128 px", auroc=0.8260, d=0.0007, peak_hit=0.470, focal6=0.745, cost=0.089),
        dict(scout="Uniform K = 16 (no scout)", auroc=0.8255, d=0.0002, peak_hit=None, focal6=None, cost=0.0),
        dict(scout="Stratified oracle (upper bound)", auroc=0.8287, d=0.0034, peak_hit=1.0, focal6=1.0, cost=None),
    ]

    # ------------------------------------------------------------------ the journey (one row per step)
    s1 = next(r for r in D["step1"] if r["model"] == S1)
    h3 = next(r for r in D["step3_h2h"] if r["new"] == "p5x_ens")
    probe = next(r for r in D["step2_probe"] if r["pair"] == "grid vs cls")
    pf = next(r for r in D["step1b"] if r["model"] == "p5_lass_pfexit")
    h128 = D["step1c_heads128"][1]
    D["journey"] = [
        dict(step="0b", title="Root cause", question="Why does LASS lose 0.003 AUROC against reading every slice?",
             answer="The slice budget is not the limit (a stratified oracle at 16 slices matches Phase 2). The 64 px "
                    "scout learns only the anatomy prior, so LASS is about as good as uniform sampling; early exit "
                    "costs a little on lung opacity and atelectasis.",
             verdict="diagnosis", val=None, d=None, lo=None, hi=None),
        dict(step="1", title="Stronger heads on LASS slices",
             question="Do the Phase-4 aggregator heads help when they only see LASS's ~22 slices?",
             answer="Yes. Three new heads plus the Phase-3 LASS head, averaged, beat LASS and reach Phase 2 at 10% "
                    "of the encoder compute.",
             verdict="kept", val=s1["val_auroc"], d=s1["d_vs_lass"], lo=s1["lass_lo"], hi=s1["lass_hi"]),
        dict(step="1b", title="Per-finding early exit",
             question="Should each finding decide for itself whether to read more slices?",
             answer="No gain; slightly worse than the single exit rule.", verdict="rejected",
             val=pf["val_auroc"], d=pf["d_vs_lass"], lo=pf["lass_lo"], hi=pf["lass_hi"]),
        dict(step="1c", title="A better scout",
             question="Does a sharper or higher-resolution scout pick better slices?",
             answer="Resolution helps the scout (focal mass 0.67 to 0.75), but with the step-1 heads on top the "
                    "128 px selection only ties the 64 px one, so the cheaper scout stays.",
             verdict="tie", val=h128["val_auroc"], d=h128["d_vs_lass"], lo=h128["lass_lo"], hi=h128["lass_hi"]),
        dict(step="2", title="Patch-grid features",
             question="Does adding a 4x4 grid of patch features per slice help the weak, focal findings?",
             answer="No. A probe on the same LASS slices is worse than CLS alone, even at equal width, so no heads "
                    "were trained.", verdict="failed",
             val=None, d=probe["macro"], lo=probe["macro_lo"], hi=probe["macro_hi"]),
        dict(step="3", title="+5,000 training patients",
             question="With LASS frozen, do 5,000 more CT-RATE patients (6.8k to 12.8k train scans) help?",
             answer="Yes, the largest gain of Phase 5, and it holds on test. A Phase-2 control on the same data "
                    "shows that full-slice reading gains about as much, so this is a data effect; LASS keeps "
                    "full-slice accuracy at 10% of the compute and is better on the weak findings.",
             verdict="kept", val=h3["new_auc"], d=h3["d"], lo=h3["lo"], hi=h3["hi"]),
    ]

    # ------------------------------------------------------------------ data growth (step 3)
    D["data"] = dict(train_before=6826, train_after=12775, new_scans=5949, new_patients=5000, val=1411, test=3037,
                     kept_mb_per_scan=2.8, kept_gb=16.6, slices_new_train=22.8, slices_val=22.1)

    OUT.write_text(json.dumps(D, indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
