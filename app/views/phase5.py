"""Phase 5: a more accurate LASS model. What each step tried, what was kept, and the one-time test result.

Reads outputs/phase5/app_data.json (scripts/phase5/make_app_data.py), which collects the numbers of
outputs/phase5/results.md. Everything is validation unless it says test; test was scored once, for models named in advance.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui

ui.page_header("Phase 5 · a more accurate LASS model",
               "LASS (Phase 3) reads about 22 of ~230 slices per scan, a tenth of the encoder compute, but lost 0.003 "
               "AUROC against reading every slice. Phase 5 tried to close that gap without changing the 2D encoder. "
               "Every choice was made on validation (1,411 scans); CT-RATE test (3,037 scans) was scored once at the end. "
               "Changes have 95% patient-bootstrap intervals.")
D = ui.phase5()
if D is None:
    st.info("No Phase-5 results yet (run scripts/phase5/make_app_data.py).")
    st.stop()

GREEN, RED, GREY, BLUE, VIOLET, TEAL, INK = "#15803d", "#b91c1c", "#c9c8c3", "#2a78d6", "#6250d6", "#1baf7a", "#0f172a"
WEAK = D["weak"]
P2, P3, CTRL, P5, P5H = ("Phase 2 (6.8k train, all slices)", "Phase-3 LASS (6.8k)", "Phase 2 control (12.8k train, all slices)",
                         "Phase-5 LASS (12.8k, 4-head ensemble)", "Phase-5 LASS, LASS head only (12.8k)")
SHORT = {P2: "Phase 2", P3: "Phase-3 LASS", CTRL: "Phase 2, retrained on 12.8k", P5: "Phase-5 LASS (ours)",
         P5H: "Phase-5 LASS, one head"}
SLICES = {P2: "all (~230)", P3: "22", CTRL: "all (~230)", P5: "22", P5H: "22"}
p3 = ui.phase3()
flops = float(p3.row(p3.pick)["flops"]) if p3 is not None else 10.0
COMPUTE = {P2: 100.0, P3: flops, CTRL: 100.0, P5: flops, P5H: flops}


def nice(s: str) -> str:
    return (s.replace("_", " ").replace("coronary artery wall calcification", "coronary calcification")
            .replace("arterial wall calcification", "arterial calcification")
            .replace("interlobular septal thickening", "septal thickening")
            .replace("mosaic attenuation pattern", "mosaic attenuation").replace("pulmonary fibrotic sequela", "fibrotic sequela"))


def ci(d, lo, hi, nd: int = 4) -> str:
    return "–" if d is None else f"{d:+.{nd}f} ({lo:+.{nd}f} to {hi:+.{nd}f})"


def colour_ci(value) -> str:
    """Green when the whole interval is above 0, red when below."""
    try:
        lo, hi = (float(x) for x in str(value).split("(")[1].rstrip(")").split(" to "))
    except (IndexError, ValueError):
        return ""
    return f"color: {GREEN}; font-weight: 600" if lo > 0 else f"color: {RED}; font-weight: 600" if hi < 0 else ""


models = pd.DataFrame(D["final_models"])
pairs = pd.DataFrame(D["final_pairs"])
score = {(r.split, r.model): r for r in models.itertuples()}
pair = {(r.split, r.model): r for r in pairs.itertuples()}
vs_p2, vs_ctrl = pair[("test", f"{P5} vs {P2}")], pair[("test", f"{P5} vs {CTRL}")]

m = st.columns(5)
m[0].metric("Test macro AUROC, Phase-5 LASS", f"{score[('test', P5)].auroc:.4f}", border=True,
            help=f"4 aggregator heads x 5 seeds on LASS's ~22 slices, trained on 12,775 scans. "
                 f"Phase 2: {score[('test', P2)].auroc:.4f}; Phase-3 LASS: {score[('test', P3)].auroc:.4f}.")
m[1].metric("vs Phase 2 (test)", f"{vs_p2.auroc:+.4f}", border=True,
            help=f"95% CI {vs_p2.lo:+.4f} to {vs_p2.hi:+.4f}. Phase 2 reads every slice and was trained on 6.8k scans.")
m[2].metric("vs Phase 2 on the same data (test)", f"{vs_ctrl.auroc:+.4f}", border=True,
            help=f"95% CI {vs_ctrl.lo:+.4f} to {vs_ctrl.hi:+.4f}: a tie. The Phase-2 recipe retrained on the same "
                 f"12,775 scans. Weak findings: {vs_ctrl.weak7:+.4f} ({vs_ctrl.wlo:+.4f} to {vs_ctrl.whi:+.4f}).")
m[3].metric("AUPRC vs Phase 2, same data (test)", f"{vs_ctrl.auprc:+.4f}", border=True,
            help=f"95% CI {vs_ctrl.aplo:+.4f} to {vs_ctrl.aphi:+.4f}: above 0. Macro AUPRC "
                 f"{score[('test', P5)].auprc:.4f} vs {score[('test', CTRL)].auprc:.4f}; weak findings "
                 f"{vs_ctrl.weak7_ap:+.4f} ({vs_ctrl.wap_lo:+.4f} to {vs_ctrl.wap_hi:+.4f}).")
m[4].metric("Encoder compute", f"{flops:.1f} %", border=True,
            help="Of Phase 2, which encodes every slice. Same LASS selection as Phase 3; the four heads are tiny next "
                 "to the encoder.")

st.info("**In short.** Two things worked. **Step 1:** averaging four different aggregator heads on LASS's slices recovered "
        "the Phase-3 loss. **Step 3:** 5,000 more training patients gave the biggest gain. The final LASS model beats "
        "Phase 2 on test and, at a tenth of the compute, matches Phase 2 retrained on the same data, with better scores "
        "on the weak findings; on AUPRC it is clearly better (+0.006 on test). A better scout, a per-finding exit rule and patch-grid features did not help.",
        icon=":material/lightbulb:")

tabs = st.tabs(["What we did", "Final result (test)", "Per finding", "Clinical use", "Step details"])

# ------------------------------------------------------------------ the journey
with tabs[0]:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Validation AUROC along the kept path**")
        path = pd.DataFrame([
            dict(stage="Phase-3 LASS|(start)", auroc=score[("val", P3)].auroc, kind="start"),
            dict(stage="Step 1|4 heads on LASS slices", auroc=next(j for j in D["journey"] if j["step"] == "1")["val"], kind="kept"),
            dict(stage="Step 3|+5,000 patients", auroc=score[("val", P5)].auroc, kind="kept")])
        order = path["stage"].tolist()
        lo = round(float(path["auroc"].min()) - 0.006, 3)
        y = alt.Y("auroc:Q", title="Validation macro AUROC", scale=alt.Scale(domain=[lo, 0.841]))
        x = alt.X("stage:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')"))
        bars = alt.Chart(path.assign(floor=lo)).mark_bar(size=54, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=x, y=y, y2="floor:Q", color=alt.Color("kind:N", legend=None,
                                                    scale=alt.Scale(domain=["start", "kept"], range=[VIOLET, TEAL])),
            tooltip=[alt.Tooltip("stage:N"), alt.Tooltip("auroc:Q", format=".4f")])
        text = alt.Chart(path).mark_text(dy=-8, fontWeight="bold", color="#334155").encode(
            x=x, y=y, text=alt.Text("auroc:Q", format=".4f"))
        refs = pd.DataFrame([dict(y=score[("val", P2)].auroc, name="Phase 2 (6.8k)"),
                             dict(y=score[("val", CTRL)].auroc, name="Phase 2 retrained on 12.8k")])
        rules = alt.Chart(refs).mark_rule(strokeDash=[6, 4], color=INK).encode(y="y:Q")
        labels = alt.Chart(refs).mark_text(align="left", dx=4, dy=-6, fontSize=11, color="#475569").encode(
            y="y:Q", x=alt.value(0), text="name:N")
        st.altair_chart(alt.layer(bars, text, rules, labels).properties(height=360), width="stretch")
        st.caption("Dashed lines: reading every slice (Phase 2) on the old and on the enlarged training set. Each step "
                   "keeps LASS's selection, so the compute stays at a tenth of Phase 2.")
    with right:
        st.markdown("**Each step: the question, the answer, the decision**")
        tone = {"kept": ("kept", GREEN), "rejected": ("rejected", RED), "failed": ("failed the gate", RED),
                "tie": ("tie, not adopted", "#64748b"), "diagnosis": ("diagnosis", BLUE)}
        base = {"1": "vs Phase-3 LASS", "1b": "vs Phase-3 LASS", "1c": "vs Phase-3 LASS", "2": "probe, grid vs CLS",
                "3": "vs step 1"}
        for j in D["journey"]:
            word, col = tone[j["verdict"]]
            with st.container(border=True):
                st.markdown(f"**Step {j['step']} · {j['title']}** &nbsp; "
                            f"<span style='color:{col};font-weight:600'>{word}</span>", unsafe_allow_html=True)
                st.markdown(f"*{j['question']}*  \n{j['answer']}")
                if j["d"] is not None:
                    st.caption(f"Validation {base[j['step']]}: {ci(j['d'], j['lo'], j['hi'])}"
                               + (f" · AUROC {j['val']:.4f}" if j["val"] else ""))

# ------------------------------------------------------------------ final result
with tabs[1]:
    rows = [dict(model=SHORT[k], slices=SLICES[k], compute=COMPUTE[k], val=score[("val", k)].auroc,
                 test=score[("test", k)].auroc, weak7=score[("test", k)].weak7, val_ap=score[("val", k)].auprc,
                 test_ap=score[("test", k)].auprc, weak7_ap=score[("test", k)].weak7_ap) for k in (P2, P3, CTRL, P5, P5H)]
    metric = st.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p5_metric") or "AUROC"
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown(f"**Macro {metric}, validation and test** (5-seed ensembles; the same 3,037 test scans as every phase)")
        cols = ["val", "test"] if metric == "AUROC" else ["val_ap", "test_ap"]
        long = (pd.DataFrame(rows).melt(id_vars=["model"], value_vars=cols, var_name="split", value_name="auroc")
                .replace({"split": {"val_ap": "val", "test_ap": "test"}}))
        dom = [0.82, 0.84] if metric == "AUROC" else [0.50, 0.58]
        order = [SHORT[k] for k in (P2, P3, CTRL, P5, P5H)]
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("model:N", sort=order, title=None), x=alt.X("auroc:Q", title=f"Macro {metric}", scale=alt.Scale(domain=dom)),
            yOffset=alt.YOffset("split:N", sort=["val", "test"]),
            color=alt.Color("split:N", sort=["val", "test"], scale=alt.Scale(range=[GREY, INK]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", "split", alt.Tooltip("auroc:Q", format=".4f")])
        st.altair_chart(chart.properties(height=330), width="stretch")
    with b:
        st.markdown("**The models**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"compute": st.column_config.NumberColumn("compute %", format="%.1f"),
                                    "val": st.column_config.NumberColumn(format="%.4f"),
                                    "test": st.column_config.NumberColumn(format="%.4f"),
                                    "weak7": st.column_config.NumberColumn("test weak-7", format="%.4f"),
                                    "val_ap": st.column_config.NumberColumn("val AUPRC", format="%.4f"),
                                    "test_ap": st.column_config.NumberColumn("test AUPRC", format="%.4f"),
                                    "weak7_ap": st.column_config.NumberColumn("test weak-7 AUPRC", format="%.4f")})
        st.caption("AUROC columns first, then AUPRC (average precision, which weighs the positives and suits rare "
                   "findings). **Weak-7**: mean of the seven findings Phase 4 found hardest (nodule, lymphadenopathy, "
                   "fibrotic sequela, atelectasis, hiatal hernia, bronchiectasis, peribronchial thickening).")

    st.markdown("**Paired comparisons** (green = whole interval above 0, red = below)")
    split = st.segmented_control("Split", ["test", "val"], default="test", key="p5_split") or "test"
    show = pairs[pairs.split == split]
    st.dataframe(pd.DataFrame([{
        "comparison": " vs ".join(SHORT[x] for x in r.model.split(" vs ")),
        "Δ macro AUROC (95% CI)": ci(r.auroc, r.lo, r.hi), "Δ weak-7 AUROC (95% CI)": ci(r.weak7, r.wlo, r.whi),
        "AUROC better / worse": f"{int(r.up)} / {int(r.down)}", "AUROC worse": nice(r.down_names) or "–",
        "Δ macro AUPRC (95% CI)": ci(r.auprc, r.aplo, r.aphi), "Δ weak-7 AUPRC (95% CI)": ci(r.weak7_ap, r.wap_lo, r.wap_hi),
        "AUPRC better / worse": f"{int(r.ap_up)} / {int(r.ap_down)}"}
        for r in show.itertuples()]).style.map(colour_ci, subset=["Δ macro AUROC (95% CI)", "Δ weak-7 AUROC (95% CI)",
                                                                   "Δ macro AUPRC (95% CI)", "Δ weak-7 AUPRC (95% CI)"]),
        hide_index=True, width="stretch")
    st.markdown(
        "- **Against Phase 2**, the LASS model is better on test with a tenth of the compute.\n"
        "- **Against Phase 2 retrained on the same 12.8k scans**, it ties on macro AUROC, is better on macro AUPRC "
        "(+0.006, interval above 0) and better on the weak findings in both metrics. Lung opacity and arterial calcification, which are spread through the lung, are worse: they benefit "
        "from reading every slice.\n"
        "- **Most of the step-3 gain is the data, not LASS:** Phase 2 gains about as much from the same scans. "
        "Validation overstated it: +0.009 on validation, +0.003 on test for Phase 2.\n"
        "- **The head ensemble closes the gap.** One LASS head is still 0.003 behind full slices. A 4-head ensemble "
        "is cheap because LASS encodes a tenth of the slices. A 4-head full-slice ensemble was not trained, so "
        "LASS is not claimed to beat full slices at equal head capacity.")

# ------------------------------------------------------------------ per finding
with tabs[2]:
    pf = pd.DataFrame(D["final_per_finding"])
    c1, c3, c2 = st.columns([1, 1, 2])
    split = c1.segmented_control("Split", ["test", "val"], default="test", key="p5_pf_split") or "test"
    pmetric = c3.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p5_pf_metric") or "AUROC"
    names = {f"{SHORT[a]} vs {SHORT[b]}": f"{a} vs {b}" for a, b in
             [(P5, CTRL), (P5, P2), (P5, P3), (CTRL, P2), (P5H, CTRL)]}
    choice = c2.selectbox("Comparison", list(names), index=0)
    v = pf[(pf.split == split) & (pf.pair == names[choice])].copy()
    if pmetric == "AUPRC":
        v = v.assign(old=v["old_ap"], new=v["new_ap"], d=v["dap"], lo=v["aplo"], hi=v["aphi"])
    v["name"] = v["finding"].map(nice)
    v["result"] = ["better" if lo > 0 else "worse" if hi < 0 else "no clear change" for lo, hi in zip(v["lo"], v["hi"])]
    v["group"] = v["finding"].isin(WEAK).map({True: "weak finding", False: ""})
    order = v.sort_values("d", ascending=False)["name"].tolist()
    yy = alt.Y("name:N", sort=order, title=None)
    err = alt.Chart(v).mark_rule(strokeWidth=2, color="#94a3b8").encode(y=yy, x=alt.X("lo:Q", title=f"Change in {pmetric} (95% CI)"), x2="hi:Q")
    pts = alt.Chart(v).mark_circle(size=90, opacity=1).encode(
        y=yy, x="d:Q",
        color=alt.Color("result:N", scale=alt.Scale(domain=["better", "no clear change", "worse"], range=[GREEN, "#64748b", RED]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["name", "group", alt.Tooltip("old:Q", format=".4f", title="before"),
                 alt.Tooltip("new:Q", format=".4f", title="after"), alt.Tooltip("d:Q", format="+.4f", title="change"),
                 alt.Tooltip("lo:Q", format="+.4f"), alt.Tooltip("hi:Q", format="+.4f")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK).encode(x="x:Q")
    weakmark = alt.Chart(v[v.group != ""]).mark_text(align="right", dx=-8, text="●", color=RED, fontSize=9).encode(
        y=yy, x=alt.value(0))
    a, b = st.columns([3, 2], gap="large")
    a.altair_chart(alt.layer(zero, err, pts, weakmark).properties(height=480), width="stretch")
    a.caption("Red dot at the left edge = one of the seven weak findings.")
    b.dataframe(v.sort_values("d")[["name", "old", "new", "d", "lo", "hi"]], hide_index=True, width="stretch", height=480,
                column_config={"old": st.column_config.NumberColumn("before", format="%.4f"),
                               "new": st.column_config.NumberColumn("after", format="%.4f"),
                               "d": st.column_config.NumberColumn("change", format="%+.4f"),
                               "lo": st.column_config.NumberColumn(format="%+.4f"),
                               "hi": st.column_config.NumberColumn(format="%+.4f")})

# ------------------------------------------------------------------ clinical use
with tabs[3]:
    if "clinical_compare" not in D:
        st.info("No clinical report for the Phase-5 model yet (scripts/phase5/step6_model.py).")
    else:
        cc = pd.DataFrame(D["clinical_compare"]).set_index("model")
        st.markdown("**The model as it would be used: three answers per finding** (test; calibration and both cut-offs "
                    "chosen on validation, then applied unchanged)")
        st.caption("**Present** from the threshold with 95% specificity on validation; **absent** below the threshold with "
                   "90% sensitivity; in between **uncertain**, for a person to look at. Same rules "
                   "(configs/model/clinical.yaml) for every model. Try it on any scan in *Predict a scan*.")
        k = st.columns(5)
        h, c2 = cc.loc[P5], cc.loc[CTRL]
        k[0].metric("False alarms per scan", f"{h.report_fp_per_scan:.2f}", f"{h.report_fp_per_scan - c2.report_fp_per_scan:+.2f} vs same-data Phase 2",
                    delta_color="inverse", help="Findings called present that the report does not mention.")
        k[1].metric("Normal scans flagged", f"{h.report_normal_flag_rate:.1%}",
                    f"{(h.report_normal_flag_rate - c2.report_normal_flag_rate) * 100:+.1f} pts", delta_color="inverse",
                    help="Scans with no finding in the report that get at least one 'present'.")
        k[2].metric("Sensitivity of 'present'", f"{h.report_macro_sens:.3f}", f"{h.report_macro_sens - c2.report_macro_sens:+.3f}",
                    help="Mean over findings, at the 95%-specificity cut-off.")
        k[3].metric("Precision of 'present'", f"{h.report_macro_ppv:.3f}", f"{h.report_macro_ppv - c2.report_macro_ppv:+.3f}")
        k[4].metric("Calibration error (ECE)", f"{h.macro_ece:.4f}", f"{h.macro_ece - c2.macro_ece:+.4f}", delta_color="inverse")
        rows = {"labels_supported": "findings passing the clinical gate", "report_fp_per_scan": "false alarms per scan",
                "report_fn_per_scan": "missed findings per scan", "report_normal_flag_rate": "normal scans flagged",
                "report_macro_sens": "sensitivity of 'present'", "report_macro_spec": "specificity of 'present'",
                "report_macro_ppv": "precision of 'present'", "uncertain_per_scan": "'uncertain' per scan",
                "macro_ece": "calibration error (ECE)", "paired_scans_with_flip": "sharp/soft pairs with a changed call",
                "macro_auroc": "macro AUROC", "macro_auprc": "macro AUPRC"}
        t = cc[list(rows)].rename(columns=rows).T.rename(columns=SHORT)
        st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f") for c in t.columns})
        st.markdown("**Per finding** (test) · gate: AUROC CI low ≥ 0.80, sensitivity of 'present' ≥ 0.60, ECE ≤ 0.05, "
                    "sharp/soft flip rate ≤ 0.10, kernel sensitivity gap ≤ 0.10")
        pl = pd.DataFrame(D["clinical_per_label"]).assign(finding=lambda f: f["label"].map(nice))
        cols = ["finding", "status", "status_control", "auroc", "auprc", "report_sens", "report_spec", "report_ppv",
                "ruleout_sens", "uncertain_rate", "ece"]
        st.dataframe(pl.sort_values("auroc", ascending=False)[[c for c in cols if c in pl]].style.map(
            lambda v: f"color: {GREEN}; font-weight: 600" if v == "supported" else "", subset=["status", "status_control"]),
            hide_index=True, width="stretch",
            column_config={"status": "gate (Phase 5)", "status_control": "gate (same-data Phase 2)",
                           **{c: st.column_config.NumberColumn(format="%.3f") for c in
                              ["auroc", "auprc", "report_sens", "report_spec", "report_ppv", "ruleout_sens",
                               "uncertain_rate", "ece"]},
                           "report_sens": st.column_config.NumberColumn("sens. 'present'", format="%.3f"),
                           "report_spec": st.column_config.NumberColumn("spec. 'present'", format="%.3f"),
                           "report_ppv": st.column_config.NumberColumn("PPV 'present'", format="%.3f"),
                           "ruleout_sens": st.column_config.NumberColumn("sens. of not-'absent'", format="%.3f"),
                           "uncertain_rate": st.column_config.NumberColumn("uncertain share", format="%.3f")})
        st.caption("Most findings fail the strict gate on sensitivity at 95% specificity, as in every phase. The two "
                   "calcifications pass for the same-data Phase 2 and narrowly miss for the LASS model (arterial "
                   "calcification sensitivity 0.594 against 0.60); medical material passes only for the LASS model.")

# ------------------------------------------------------------------ step details
with tabs[4]:
    def macro_table(rows, base_lo="lass_lo", base_hi="lass_hi"):
        return pd.DataFrame([{
            "model": r["label"], "slices": r["mean_slices"], "val AUROC": r["val_auroc"],
            "Δ vs Phase-3 LASS (95% CI)": ci(r["d_vs_lass"], r[base_lo], r[base_hi]),
            "Δ vs Phase 2 (95% CI)": ci(r["d_vs_phase2"], r["p2_lo"], r["p2_hi"]),
            "Δ weak-7 vs LASS (95% CI)": ci(r["weak7_vs_lass"], r["weak_lo"], r["weak_hi"])} for r in rows]).style.map(
            colour_ci, subset=["Δ vs Phase-3 LASS (95% CI)", "Δ vs Phase 2 (95% CI)", "Δ weak-7 vs LASS (95% CI)"])

    cfg = {"slices": st.column_config.NumberColumn(format="%.1f"), "val AUROC": st.column_config.NumberColumn(format="%.4f")}
    with st.expander("**Step 1 · stronger heads on LASS slices (kept)**", expanded=True):
        st.dataframe(macro_table(D["step1"]), hide_index=True, width="stretch", column_config=cfg)
        st.caption("Each head is 5 seeds, trained on LASS's slices only. Different aggregators make different mistakes, "
                   "so averaging them helps; the 4-head average is the step-1 model.")
    with st.expander("**Step 1b · per-finding early exit (rejected)**"):
        st.dataframe(macro_table(D["step1b"]), hide_index=True, width="stretch", column_config=cfg)
        st.caption("LASS reads 16 slices, then stops or reads 16 more. Letting each finding decide does not help; "
                   "never stopping (32 slices) helps a little but costs 45% more compute.")
    with st.expander("**Step 1c · a better scout (tie, not adopted)**"):
        sc = pd.DataFrame(D["step1c_scouts"])
        st.dataframe(sc, hide_index=True, width="stretch", column_config={
            "auroc": st.column_config.NumberColumn("val AUROC (K = 16)", format="%.4f"),
            "d": st.column_config.NumberColumn("Δ vs LASS", format="%+.4f"),
            "peak_hit": st.column_config.NumberColumn("peak hit", format="%.3f"),
            "focal6": st.column_config.NumberColumn("focal-6 mass", format="%.3f"),
            "cost": st.column_config.NumberColumn("cost, % of encoder", format="%.3f")})
        st.caption("The scout is a tiny CNN on low-resolution thumbnails that predicts where the encoder's attention "
                   "will be. **Peak hit**: how often its top slice is the true attention peak. **Focal-6 mass**: how much "
                   "of the attention on six focal findings its picks cover. Higher resolution makes it better, "
                   "but once the step-1 heads are on top the 128 px selection only ties:")
        st.dataframe(macro_table(D["step1c_heads128"][:2]), hide_index=True, width="stretch", column_config=cfg)
    with st.expander("**Step 2 · patch-grid features (failed the gate)**"):
        pr = pd.DataFrame(D["step2_probe"])
        st.dataframe(pd.DataFrame([{"comparison": r.pair.replace("cmm", "CLS+mean+max").replace("cls", "CLS"),
                                    "Δ macro (95% CI)": ci(r.macro, r.macro_lo, r.macro_hi),
                                    "Δ weak-7 (95% CI)": ci(r.weak7, r.weak7_lo, r.weak7_hi),
                                    "findings worse": nice(r.down) or "–"} for r in pr.itertuples()])
                     .style.map(colour_ci, subset=["Δ macro (95% CI)", "Δ weak-7 (95% CI)"]), hide_index=True, width="stretch")
        st.caption("Each slice also described by a 4x4 grid of patch-token means (PCA to 128 per region). A linear "
                   "probe on the same LASS slices is worse than CLS alone, even at the same width, so the grid adds no "
                   "signal for the focal findings and no full heads were trained.")
    with st.expander("**Step 3 · +5,000 training patients (kept)**", expanded=True):
        d = D["data"]
        k = st.columns(4)
        k[0].metric("Train scans", f"{d['train_after']:,}", f"+{d['new_scans']:,}", delta_arrow="up")
        k[1].metric("New patients", f"{d['new_patients']:,}", help="All to train; val and test unchanged, no overlap.")
        k[2].metric("Kept per new scan", f"{d['kept_mb_per_scan']} MB",
                    help=f"Embeddings and scout thumbnails only; the CT volume is deleted after encoding "
                         f"({d['kept_gb']} GB in total).")
        k[3].metric("LASS slices, new scans", f"{d['slices_new_train']}", help="The Phase-3 LASS selector, frozen.")
        h = pd.DataFrame(D["step3_h2h"])
        st.dataframe(pd.DataFrame([{"head": r.new, "12.8k": r.new_auc, "6.8k": r.old_auc,
                                    "Δ val (95% CI)": ci(r.d, r.lo, r.hi), "Δ weak-7 (95% CI)": ci(r.weak7, r.wlo, r.whi),
                                    "better / worse": f"{r.up} / {r.down}"} for r in h.itertuples()])
                     .style.map(colour_ci, subset=["Δ val (95% CI)", "Δ weak-7 (95% CI)"]), hide_index=True, width="stretch",
                     column_config={"12.8k": st.column_config.NumberColumn(format="%.4f"),
                                    "6.8k": st.column_config.NumberColumn(format="%.4f")})
        st.caption("Same heads, same seeds, same LASS slices; only the training set grows. Every head gains about "
                   "+0.008 on validation. The gate (written before running: macro interval above 0, no finding clearly "
                   "worse) passed.")
