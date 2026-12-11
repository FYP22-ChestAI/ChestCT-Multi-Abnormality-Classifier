"""Phase 3: choosing which CT slices to encode (LASS and the comparators), against Phase 2, which encodes
every slice. Same numbers as the Phase-3 progress report (its data.json)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, ui
from app.phase3 import (FAMILIES, TARGET_AUPRC, TARGET_AUROC, TARGET_COMPUTE, TARGET_WORST, split_view,
                        targets_table)
from app.scan import readable

ui.page_header("Slice selection (Phase 3)",
               "Every method chooses K slices before the expensive encoder; only those are encoded, and the "
               "ABMIL heads are retrained on them (5 seeds averaged). Every number is a change against Phase 2 "
               "(LoRA v2 encoding every slice): negative = accuracy lost by encoding fewer slices.")
p3 = ui.phase3()
if p3 is None:
    st.info("No Phase-3 results found (outputs/reports/<version>/data.json, written by the Phase-3 report "
            "generator).")
    st.stop()

pick = p3.row(p3.pick)
ref = p3.ref["test"]
m = st.columns(4)
m[0].metric("Encoder compute (LASS)", f"{pick['flops']:.1f} % of Phase 2", border=True,
            help=f"{pick['slices']:.1f} of ~226 slices encoded per scan on average, scout included.")
m[1].metric("Test macro AUROC", f"{pick['auroc']:.4f}", delta=f"{pick['d_au']:+.4f} vs {ref.get('macro_auroc', 0):.4f}",
            delta_color="off", delta_arrow="off", border=True,
            help=f"95 % CI of the change: {pick['au_lo']:+.4f} to {pick['au_hi']:+.4f} (paired patient bootstrap).")
m[2].metric("Test macro AUPRC", f"{pick['auprc']:.4f}", border=True,
            delta=f"{pick['d_ap']:+.4f} vs {ref.get('macro_auprc', 0):.4f}", delta_color="off", delta_arrow="off")
m[3].metric("Weakest finding", f"{pick['worst']:+.4f}", delta=pick["worst_label"], delta_color="off",
            delta_arrow="off", border=True, help="The finding that loses most AUROC against Phase 2.")
st.caption(f"Carried forward: **{pick['method']}, budget {int(pick['k'])}** (chosen on validation). "
           f"{pick['exit_rate']:.0%} of scans stop after the first {int(pick['k']) // 2} slices. "
           f"Source: `{p3.path}`.")

c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
split = {"Test": "test", "Validation": "val"}[c1.segmented_control("Data split", ["Test", "Validation"],
                                                                   default="Test", key="p3_split") or "Test"]
families = c2.multiselect("Families", [n for n, _ in FAMILIES.values()], default=[n for n, _ in FAMILIES.values()],
                          help="LASS (ours) and other rules using the trained scout (family B); training-free "
                               "rules (family A: slice position, fixed image statistics, two passes).")
view = split_view(p3.rows, split)
view = view[view["family"].isin(families) | view["carried_forward"]]
shown_families = {k: v for k, v in FAMILIES.items() if v[0] in families}

tab_trade, tab_budget, tab_targets, tab_best, tab_all = st.tabs(
    ["Accuracy vs compute", "At one budget", "Phase-3 targets", "Best of each family", "All configurations"])

with tab_trade:
    metric = st.segmented_control("Change in", ["d_auroc", "d_auprc"], default="d_auroc", key="p3_metric",
                                  format_func={"d_auroc": "Macro AUROC", "d_auprc": "Macro AUPRC"}.get) or "d_auroc"
    st.altair_chart(charts.selection_tradeoff(view.dropna(subset=[metric, "compute"]), metric, shown_families,
                                              TARGET_AUROC if metric == "d_auroc" else TARGET_AUPRC, TARGET_COMPUTE),
                    width="stretch")
    st.caption("Each dot is one configuration (method × budget). Green area = within the Phase-3 targets: loss no "
               "worse than −0.005 at ≤ 10 % of the Phase-2 compute. Dashed line = Phase 2. Diamond = the chosen "
               "LASS configuration (P3 · LASS · ABMIL). All methods follow one curve: fewer slices, more loss. Scroll to zoom, drag to pan, "
               "double-click to reset.")

with tab_budget:
    budgets = sorted(view["k"].unique())
    k = st.segmented_control("Budget K (slices)", budgets, default=16 if 16 in budgets else budgets[0], key="p3_k") \
        or (16 if 16 in budgets else budgets[0])
    at = view[view["k"] == k].dropna(subset=["d_auroc", "lo", "hi"])
    if at.empty:
        st.info("No configuration with a confidence interval at this budget.")
    else:
        st.altair_chart(charts.selection_forest(at, shown_families, TARGET_AUROC), width="stretch")
        clear = int(at["clear_loss"].sum())
        st.caption(f"{len(at)} configurations at K = {k} on {split}. Line = 95 % CI of the change (paired bootstrap "
                   f"over patients). {clear} of {len(at)} lose AUROC clearly (the whole interval is below 0); "
                   "green dotted line = −0.005 target.")

with tab_targets:
    table = targets_table(p3)
    if not table.empty:
        st.dataframe(table.style.map(ui.colour_checks, subset=list(table.columns[2:])), hide_index=True,
                     width="stretch")
        st.caption("Set before the experiments. False / missed findings use the same 95 %-specificity rule as Phase 2; "
                   "the sharp-vs-soft row counts decisions per scan that change between the two reconstructions of "
                   "the same scan.")
    if p3.per_label:
        rows = [{"finding": readable(f), "method": name, "change": v}
                for name, d in p3.per_label.items() for f, v in d.items()]
        st.markdown("**Change in AUROC per finding (test)**")
        st.altair_chart(charts.finding_change(pd.DataFrame(rows), TARGET_WORST), width="stretch")
        st.caption("Bars: the chosen LASS configuration, P3 · LASS · ABMIL (green = within the −0.010 single-finding target, red = beyond). "
                   "Rings: uniform 16 slices.")

with tab_best:
    names = {"A1": "Uniform (A1)", "A2": "Best image statistics (A2)", "A3": "Best two-pass (A3)",
             "B": "Best other trained scout (B)", "L": "Best LASS"}
    allv = split_view(p3.rows, split)

    def _delta(name: str, value: float, limit: float) -> str:
        colour = "#15803d" if value >= limit else "#b91c1c"
        return f"{name} <span style='color:{colour};font-weight:600'>{value:+.4f} {ui.check(value >= limit)}</span>"

    head = "".join(f"<th style='text-align:left;padding:6px 10px'>{n}</th>" for n in ["K", *names.values()])
    body = ""
    for k, best in sorted(p3.best.items(), key=lambda kv: int(kv[0])):
        cells = [f"<td style='padding:6px 10px;font-weight:600'>{int(k)}</td>"]
        for fam in names:
            tag = f"uniform_k{k}" if fam == "A1" else best.get(fam)
            if tag and tag in allv.index:
                r = allv.loc[tag]
                cells.append(f"<td style='padding:6px 10px;vertical-align:top'>{r['method']}<br>"
                             f"<span style='opacity:.65'>{r['slices']:.1f} slices · {r['compute']:.1f} %</span><br>"
                             f"{_delta('AUROC', r['d_auroc'], TARGET_AUROC)}<br>"
                             f"{_delta('AUPRC', r['d_auprc'], TARGET_AUPRC)}</td>")
            else:
                cells.append("<td style='padding:6px 10px;opacity:.5'>–</td>")
        body += "<tr style='border-top:1px solid rgba(128,128,128,.25)'>" + "".join(cells) + "</tr>"
    st.markdown(f"<table style='width:100%;border-collapse:collapse;font-size:0.88rem'><thead><tr>{head}</tr></thead>"
                f"<tbody>{body}</tbody></table>", unsafe_allow_html=True)
    st.caption(f"The best configuration of each family at each budget, chosen on validation; changes shown on "
               f"{'test' if split == 'test' else 'validation'}. ✓ = within the −0.005 target.")

with tab_all:
    cols = {"family": "Family", "method": "Method", "k": "K", "slices": "Slices", "compute": "Compute %",
            "auroc": "Macro AUROC", "d_auroc": "Δ AUROC", "lo": "CI low", "hi": "CI high", "d_auprc": "Δ AUPRC",
            "worst_finding": "Weakest finding", "worst": "Δ weakest", "d_uniform": "Δ vs uniform", "meets": "Targets met"}
    table = view.sort_values(["k", "d_auroc"], ascending=[True, False])[[c for c in cols if c in view]].rename(columns=cols)

    def _target(col, limit):
        return lambda v: ("color: #15803d" if v >= limit else "color: #b91c1c") if pd.notna(v) else ""

    st.dataframe(table.style.format({"Slices": "{:.1f}", "Compute %": "{:.1f}", "Macro AUROC": "{:.4f}",
                                     "Δ AUROC": "{:+.4f}", "CI low": "{:+.4f}", "CI high": "{:+.4f}",
                                     "Δ AUPRC": "{:+.4f}", "Δ weakest": "{:+.4f}", "Δ vs uniform": "{:+.4f}"},
                                    na_rep="–")
                 .map(_target("Δ AUROC", TARGET_AUROC), subset=["Δ AUROC"])
                 .map(_target("Δ AUPRC", TARGET_AUPRC), subset=["Δ AUPRC"])
                 .map(_target("Δ weakest", TARGET_WORST), subset=["Δ weakest"]),
                 hide_index=True, width="stretch", height=560)
    st.caption(f"{len(table)} configurations on {'test' if split == 'test' else 'validation'}. Targets met = of macro "
               "AUROC (≥ −0.005), macro AUPRC (≥ −0.005) and the weakest finding (≥ −0.010). Δ vs uniform = against "
               "evenly spaced slices at the same budget.")
