"""Phase 5, step 6: make the Phase-5 LASS model usable -- one model folder with its calibration, thresholds and clinical report.

The model is the equal-weight average of 4 heads x 5 seeds, all trained on 12,775 scans and reading only the slices the
frozen Phase-3 LASS selector picks (ts_lass_fl_16+16_learned_exit, extended to the new train scans):

    p5x_lass            ABMIL per-label on CLS            (the Phase-3 LASS head)
    p5x_qmil_tf_q4      query MIL, transformer, 4 queries on CLS
    p5x_cmm_abmil       ABMIL per-label on CLS+mean+max
    p5x_cmm_qmil_tf_q4  query MIL on CLS+mean+max

Calibration (Platt, per finding) and the two operating points (present: 95 % specificity; absent: 90 % sensitivity) are
fitted on VALIDATION and applied unchanged to test, with configs/model/clinical.yaml -- the same yardstick as every
phase (ct_model.clinical). Only saved predictions are read: nothing new is scored on test.

    python scripts/phase5/step6_model.py

Writes outputs/phase5/model/ (model.json, ensemble/clinical/<eval>/...) and outputs/phase5/model/clinical_compare.{csv,md}
(the clinical headline of Phase 2, Phase-3 LASS, the equal-data Phase-2 control and the Phase-5 model).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/phase5"))
from ct_model.clinical import clinical_report, load_clinical_config  # noqa: E402
from ct_model.clinical.report import _report_one, eval_name, seed_dirs  # noqa: E402
from compare_lass import run_dir  # noqa: E402

OUT = ROOT / "outputs/phase5/model"
MEMBERS = ["p5x_lass", "p5x_qmil_tf_q4", "p5x_cmm_abmil", "p5x_cmm_qmil_tf_q4"]
SELECTION = "outputs/selection/selections/ts_lass_fl_16+16_learned_exit_x10800.npz"
REFERENCES = {  # name -> config folder whose seed ensemble already has (or gets) a clinical report on test
    "Phase 2 (6.8k train, all slices)": "outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa",
    "Phase-3 LASS (6.8k)": None,  # resolved below
    "Phase 2 control (12.8k train, all slices)": None,
}
HEADLINE = ["macro_auroc", "macro_auprc", "labels_supported", "labels_review", "labels_not_supported", "report_fp_per_scan",
            "report_fn_per_scan", "report_scans_with_fp", "report_normal_flag_rate", "report_macro_sens", "report_macro_spec",
            "report_macro_ppv", "uncertain_per_scan", "macro_ece_raw", "macro_ece", "paired_scans_with_flip",
            "kernel_sens_gap_mean_abs"]


def main():
    cfg = load_clinical_config(ROOT / "configs/model/clinical.yaml")
    seeds = [d for m in MEMBERS for d in seed_dirs(run_dir(m))]
    assert len(seeds) == 20, f"expected 4 x 5 seeds, found {len(seeds)}"
    name = eval_name(seeds[0], "test")
    assert all(eval_name(d, "test") == name for d in seeds), "members were trained on different data runs"
    rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()  # noqa: E731

    info = {"run_id": "phase5/p5x_lass_ensemble", "name": "phase5_lass", "config_hash": "phase5-lass-x10800",
            "seed": "ensemble", "members": len(seeds), "member_runs": [rel(d) for d in seeds], "eval": name}
    out = OUT / "ensemble" / "clinical" / name
    res = _report_one(seeds, out, name, cfg, info, None, print)

    model = {
        "name": "Phase-5 LASS model",
        "description": "4 aggregator heads x 5 seeds on the Phase-3 LASS slice selection (about 22 of ~230 slices, "
                       "10% of the encoder compute), trained on 12,775 CT-RATE scans. Equal-weight average of the "
                       "20 runs' probabilities; Platt calibration and operating points chosen on validation.",
        "members": {m: [rel(d) for d in seed_dirs(run_dir(m))] for m in MEMBERS},
        "selection": SELECTION,
        "eval": name,
        "clinical_dir": rel(out),
        "ensemble_dir": rel(OUT / "ensemble"),
        "headline": {k: res.scorecard["headline"].get(k) for k in HEADLINE},
        "labels": res.scorecard["labels"],
    }
    (OUT / "model.json").write_text(json.dumps(model, indent=1))

    # the references' clinical reports on test, from their saved predictions (same yardstick)
    REFERENCES["Phase-3 LASS (6.8k)"] = rel(run_dir("p3_ts_lass_fl_16+16_learned_exit"))
    REFERENCES["Phase 2 control (12.8k train, all slices)"] = rel(run_dir("p5x_p2"))
    rows = []
    for label, folder in REFERENCES.items():
        folder = ROOT / folder
        cards = sorted(folder.glob("ensemble/clinical/*__test/scorecard.json"), key=lambda p: p.stat().st_mtime)
        if not cards:
            clinical_report(folder, split="test", config=cfg, ledger=False, log=print)
            cards = sorted(folder.glob("ensemble/clinical/*__test/scorecard.json"), key=lambda p: p.stat().st_mtime)
        card = json.loads(cards[-1].read_text())
        rows.append({"model": label, **{k: card["headline"].get(k) for k in HEADLINE}})
    rows.append({"model": "Phase-5 LASS (12.8k, 4-head ensemble)", **model["headline"]})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "clinical_compare.csv", index=False)
    show = comp.set_index("model").T
    (OUT / "clinical_compare.md").write_text("# Clinical headline on CT-RATE test (operating points chosen on validation)\n\n"
                                             + show.to_string(float_format=lambda v: f"{v:.4f}") + "\n")
    print(show.to_string(float_format=lambda v: f"{v:.4f}"))
    print("labels:", {k: len(v) for k, v in model["labels"].items()}, model["labels"].get("supported"))
    print(f"wrote {OUT / 'model.json'}")


if __name__ == "__main__":
    main()
