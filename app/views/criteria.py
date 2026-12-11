"""The evaluation criteria of the project and which models meet them:
the per-finding clinical gate, the Phase-2 gate (against Phase 1) and the Phase-3 targets (against Phase 2)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import names, ui
from app.phase3 import PHASE1_BASELINE, targets_table
from app.scan import readable

ui.page_header("Evaluation criteria", "The yardsticks set before each phase, and which models meet them. All are "
                                      "scored on the test set with the seed ensemble; thresholds are chosen on "
                                      "validation.")
r = ui.results()
models = ui.models()
if r is None or not models:
    st.stop()
label_of = {m.hash8: m.label for m in models}

tab_finding, tab_p2, tab_p3 = st.tabs(["Per-finding clinical gate", "Phase-2 gate (vs Phase 1)",
                                       "Phase-3 targets (vs Phase 2)"])

with tab_finding:
    rules = ui.gate_rules()
    st.markdown("A finding is **supported** when it passes every rule. Failing a discrimination rule (AUROC, "
                "sensitivity) makes it **not supported**; failing only calibration or kernel robustness makes it "
                "**review**.")
    spec = [("auroc_ci_low", "AUROC, 95 % CI low", "≥", "pass_auroc", "{:.3f}"),
            ("report_sens", "Sensitivity at 'present'", "≥", "pass_sens", "{:.3f}"),
            ("ece", "Calibration error (ECE)", "≤", "pass_ece", "{:.3f}"),
            ("paired_flip_rate", "Sharp/soft decision flips", "≤", "pass_flip", "{:.1%}"),
            ("kernel_sens_gap", "|soft − sharp| sensitivity", "≤", "pass_kernel_gap", "{:+.3f}")]
    limits = {"auroc_ci_low": rules.get("auroc_ci_low"), "report_sens": rules.get("report_sensitivity"),
              "ece": rules.get("ece"), "paired_flip_rate": rules.get("paired_flip_rate"),
              "kernel_sens_gap": rules.get("kernel_sensitivity_gap")}
    st.dataframe(pd.DataFrame([{"Rule": name, "Required": f"{op} {limits[col]}" if limits[col] is not None else "–"}
                               for col, name, op, _, _ in spec]), hide_index=True, width="content")

    gated = [m for m in models if not ui.clinical_gate(m).empty]
    if not gated:
        st.info("No clinical report with a gate on test yet.")
    else:
        ens = ui.ensemble_reports(r)
        summary = pd.DataFrame([{"model": m.label, "supported": int(ens.loc[m.config_hash, "labels_supported"]),
                                 "review": int(ens.loc[m.config_hash, "labels_review"]),
                                 "not supported": int(ens.loc[m.config_hash, "labels_not_supported"])}
                                for m in gated if m.config_hash in ens.index])
        model = {m.label: m for m in gated}[st.selectbox("Model", [m.label for m in gated], key="gate_model")]
        st.caption(names.LEGEND)
        gate = ui.clinical_gate(model)
        counts = gate["status"].value_counts()
        c = st.columns(3)
        c[0].metric("Supported", int(counts.get("supported", 0)), border=True)
        c[1].metric("Review", int(counts.get("review", 0)), border=True)
        c[2].metric("Not supported", int(counts.get("not_supported", 0)), border=True)
        table = pd.DataFrame({"Finding": gate["label"].map(readable)})
        for col, name, _, ok, fmt in spec:
            table[name] = [f"{fmt.format(v)}  {ui.check(p if pd.notna(p) else None)}" if pd.notna(v) else "–"
                           for v, p in zip(gate[col], gate[ok])]
        table["Status"] = gate["status"].str.replace("_", " ")
        order = {"supported": 0, "review": 1, "not supported": 2}
        table = table.assign(_o=table["Status"].map(order)).sort_values(["_o", "Finding"]).drop(columns="_o")
        st.dataframe(table.style.map(ui.colour_checks, subset=[s[1] for s in spec])
                     .map(lambda v: {"supported": "color:#15803d;font-weight:600", "review": "color:#b45309",
                                     "not supported": "color:#b91c1c"}.get(v, ""), subset=["Status"]),
                     hide_index=True, width="stretch", height=38 + 35 * len(table))
        st.caption("Seed ensemble on the test set. Sensitivity is at the **present** threshold (95 % specificity on "
                   "validation); flips and the kernel gap compare the sharp and soft reconstruction of the same scan.")
        with st.expander("Supported findings of every model"):
            st.dataframe(summary.sort_values(["supported", "review"], ascending=False), hide_index=True,
                         width="stretch")

with tab_p2:
    st.markdown("Before slice selection, one configuration had to pass **all four** rules against the Phase-1 "
                f"baseline (`{PHASE1_BASELINE}`, {label_of.get(PHASE1_BASELINE, 'frozen encoder, sharp kernel')}):")
    st.markdown("- no more **false findings per scan at the baseline's sensitivity** (each model's curve is read at "
                "the sensitivity the baseline reaches under the report rule);\n"
                "- sharp/soft pairs with a **hard contradiction** (present on one kernel, absent on the other) at most "
                "**half** the baseline's share;\n"
                "- **|soft − sharp| sensitivity** within 0.05;\n"
                "- **more findings supported** by the clinical gate.")
    gate = ui.phase_gate(PHASE1_BASELINE)
    if gate is None:
        st.info(f"The Phase-1 baseline ({PHASE1_BASELINE}) has no ensemble report on test.")
    else:
        rules = [c for c in gate.columns if gate[c].dtype == bool and c != "PASS"]
        values = {"FP/scan at matched sens <= baseline": ("FP/scan at matched sens", "{:.3f}"),
                  "hard contradictions <= half of baseline": ("hard contradictions", "{:.1%}"),
                  "|soft - sharp| sens <= 0.05": ("soft - sharp sens", "{:+.3f}"),
                  "more labels supported": ("supported", "{:.0f}")}
        names = {"FP/scan at matched sens <= baseline": "False findings / scan at matched sensitivity",
                 "hard contradictions <= half of baseline": "Hard sharp/soft contradictions",
                 "|soft - sharp| sens <= 0.05": "Soft − sharp sensitivity",
                 "more labels supported": "Findings supported"}
        table = pd.DataFrame(index=gate.index)
        table.insert(0, "Model", [label_of.get(h, h) + (" (baseline)" if h == PHASE1_BASELINE else "")
                                  for h in gate.index])
        for rule in rules:
            col, fmt = values.get(rule, (None, None))
            table[names.get(rule, rule)] = [
                (fmt.format(v) if col and pd.notna(v) else "–") + "  " + ui.check(ok)
                for v, ok in zip(gate[col] if col else [None] * len(gate), gate[rule])]
        table["Passes"] = gate["PASS"].map(lambda ok: "✓ all four" if ok else "✗")
        table = table.assign(_p=gate["PASS"].to_numpy()).sort_values("_p", ascending=False).drop(columns="_p")
        st.dataframe(table.style.map(ui.colour_checks, subset=[c for c in table.columns if c != "Model"]),
                     hide_index=True, width="stretch")
        base = gate.attrs.get("baseline", {})
        if base:
            st.caption(f"The baseline reaches sensitivity {base['macro_sens']:.3f} at {base['fp_per_scan']:.3f} false "
                       "findings per scan under the report rule. Hard contradictions are a share of the sharp/soft "
                       "pairs of the test set; – = not measured (the model was evaluated without paired soft scans), "
                       "which fails the rule. LoRA v2 was chosen among the passing models on discrimination "
                       "(test macro AUROC).")

with tab_p3:
    p3 = ui.phase3()
    if p3 is None:
        st.info("No Phase-3 results found.")
    else:
        st.markdown("Set before the experiments, against Phase 2 (LoRA v2, every slice): macro AUROC and AUPRC no "
                    "worse than −0.005, no single finding worse than −0.010, encoder compute ≤ 10 % of Phase 2, "
                    "plus false / missed findings and sharp-vs-soft stability.")
        table = targets_table(p3)
        st.dataframe(table.style.map(ui.colour_checks, subset=list(table.columns[2:])), hide_index=True,
                     width="stretch")
        st.caption("Test set, seed ensemble. More on the **Slice selection** page.")
        st.page_link("views/selection.py", label="Slice selection (Phase 3) →", icon=":material/filter_list:")
