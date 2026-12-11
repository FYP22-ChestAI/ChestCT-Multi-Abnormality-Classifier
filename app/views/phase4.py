"""Phase 4: error analysis of the Phase-2 model, finding by finding, the fixes tried and what was kept.

Reads outputs/reports/phase4/data.json (the Phase-4 report's own data, from outputs/reports/phase4/make_data.py), so
the page shows exactly the report's numbers. Everything is validation unless a column says test.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import names, ui

ui.page_header("Phase 4 · error analysis", "Why do seven findings stay weak, and what fixes them? Every decision was "
                                          "made on validation; test was scored once, for models named in advance. "
                                          "Changes are against Phase 2 (LoRA v2, 5-seed ensemble) with 95% "
                                          "patient-bootstrap intervals.")
D = ui.phase4()
if D is None:
    st.info("No Phase-4 results yet (outputs/reports/phase4/data.json).")
    st.stop()

WEAK = D["weak"]
RED, GREY, BLUE, VIOLET, TEAL, AMBER, PINK = "#c4472f", "#c9c8c3", "#2a78d6", "#6250d6", "#1baf7a", "#d99a00", "#d55a9a"
E4 = "P2 + p4_qmil_tf_q4 + p4_cmm_abmil + p4_cmm_qmil_tf_q4  vs  P2 10 seeds"
CT = {r["tag"]: r for r in D["control_test"]}
CV = {r["tag"]: r for r in D["control_val"]}
K, RT, RV = CT[E4], D["ref"]["test"], D["ref"]["val"]


def nice(s: str) -> str:
    return (s.replace("_", " ").replace("coronary artery wall calcification", "coronary calcification")
            .replace("arterial wall calcification", "arterial calcification")
            .replace("interlobular septal thickening", "septal thickening")
            .replace("mosaic attenuation pattern", "mosaic attenuation").replace("pulmonary fibrotic sequela", "fibrotic sequela"))


def ci(d: float, lo: float, hi: float, nd: int = 4) -> str:
    return f"{d:+.{nd}f} ({lo:+.{nd}f} to {hi:+.{nd}f})"


def colour_ci(value) -> str:
    """Green when the whole interval is above 0, red when below."""
    try:
        lo, hi = (float(x) for x in str(value).split("(")[1].rstrip(")").split(" to "))
    except (IndexError, ValueError):
        return ""
    return "color: #15803d; font-weight: 600" if lo > 0 else "color: #b91c1c; font-weight: 600" if hi < 0 else ""


m = st.columns(4)
m[0].metric("Test macro AUROC, kept fix", f"{K['auroc']:.4f}", border=True,
            help=f"Aggregator ensemble: Phase 2 + three Phase-4 heads. Phase 2 alone: {RT['macro_auroc']:.4f}.")
m[1].metric("vs seed-matched Phase 2 (test)", f"{K['d']:+.4f}", border=True,
            help=f"95% CI {K['lo']:+.4f} to {K['hi']:+.4f}, against Phase 2 with 10 seeds, so extra seeds are not "
                 "counted as a gain.")
m[2].metric("Macro AUPRC change (test)", f"{K['dap']:+.4f}", border=True, help=f"95% CI {K['aplo']:+.4f} to {K['aphi']:+.4f}.")
m[3].metric("7 weak findings (test, mean)", f"{K['weak7']:+.3f}", border=True,
            help="Their cause sits in the slice encoder; no fix tested so far moves them on held-out data.")

st.info("**In short.** Labels, aggregator, hand-measured CT signals, the HU window and input resolution were each tested "
        "as the cause of the weak findings; none moves them on held-out data. They are small focal structures that the "
        "slice encoder does not describe. The one replicated gain is an ensemble of aggregators, which helps the strong "
        "findings. Full report: `outputs/reports/phase4/`.", icon=":material/lightbulb:")

tabs = st.tabs(["Weak findings", "Why each fails", "Fixes tried", "Per finding: verdict"])

# ------------------------------------------------------------------ weak findings
with tabs[0]:
    s1 = pd.DataFrame(D["step1"]).assign(name=lambda f: f["finding"].map(nice),
                                         group=lambda f: f["finding"].isin(WEAK).map({True: "weak", False: "other"}))
    bars = alt.Chart(s1).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("auroc:Q", title="Validation AUROC (Phase 2)", scale=alt.Scale(domain=[0.6, 1.0])),
        y=alt.Y("name:N", sort="x", title=None),
        color=alt.Color("group:N", scale=alt.Scale(domain=["weak", "other"], range=[RED, GREY]), legend=None),
        tooltip=["name", alt.Tooltip("auroc:Q", format=".3f"), alt.Tooltip("auprc:Q", format=".3f"),
                 alt.Tooltip("prevalence:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"x": [RV["macro_auroc"]]})).mark_rule(strokeDash=[6, 4], color="#0f172a").encode(x="x:Q")
    left, right = st.columns([3, 2], gap="large")
    left.markdown("**Phase 2 per finding** · red = the seven Phase-4 targets · dashed = macro AUROC")
    left.altair_chart(alt.layer(bars, rule).properties(height=430), width="stretch")
    cx = {r["finding"]: r for r in D["context"]}
    lc = {r["finding"]: r for r in D["learning"]}
    pr = {r["finding"]: r for r in D["probes"]}
    la = {r["finding"]: r for r in D["label_audit"]}
    right.markdown("**What steps 1–3 found for the weak findings**")
    right.dataframe(pd.DataFrame([{
        "finding": nice(l), "model": cx[l]["auroc_model"], "context only": cx[l]["auroc_context"],
        "mean-pool probe": pr[l]["probe_mean"], "label = report (sens.)": la[l]["rule_sens_vs_label"],
        "gain, last data doubling": lc[l]["gain_last_doubling"]} for l in WEAK]),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                       ["model", "context only", "mean-pool probe", "label = report (sens.)", "gain, last data doubling"]})
    right.caption("**Context only**: a model that sees just the other 17 predictions plus age and sex. "
                  "**Mean-pool probe**: a linear model on the average slice embedding (no attention). "
                  "**Label = report**: a keyword rule on the radiology report agrees with the label. "
                  "So the labels are sound, the attention head adds little, and much of each score is context.")

# ------------------------------------------------------------------ why each fails
with tabs[1]:
    st.markdown("**Step 5 · each finding's own imaging signal, measured from the HU volumes (81 features)**")
    ms = pd.DataFrame(D["measured"]).assign(name=lambda f: f["finding"].map(nice))
    long = ms.melt(id_vars=["name", "finding", "gain"], value_vars=["auroc_features_only", "auroc_model"],
                   var_name="what", value_name="auroc").replace(
        {"what": {"auroc_features_only": "measurements only", "auroc_model": "model"}})
    order = ms.sort_values("auroc_model", ascending=False)["name"].tolist()
    line = alt.Chart(ms).mark_rule(color="#d6d5d0", strokeWidth=3).encode(
        y=alt.Y("name:N", sort=order, title=None), x="auroc_features_only:Q", x2="auroc_model:Q")
    pts = alt.Chart(long).mark_circle(size=80, opacity=1).encode(
        y=alt.Y("name:N", sort=order, title=None),
        x=alt.X("auroc:Q", title="Validation AUROC", scale=alt.Scale(domain=[0.55, 1.0])),
        color=alt.Color("what:N", scale=alt.Scale(domain=["measurements only", "model"], range=[TEAL, "#0f172a"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["name", "what", alt.Tooltip("auroc:Q", format=".3f"),
                 alt.Tooltip("gain:Q", format="+.4f", title="model + measurements, change")])
    a, b = st.columns([3, 2], gap="large")
    a.altair_chart(alt.layer(line, pts).properties(height=440), width="stretch")
    b.markdown("Adding the measurements to the model changes no finding beyond noise: the model already uses every "
               "**global** signal (density, calcium, fluid, heart size). The weak findings are **small, focal** "
               "structures that no global measurement reaches.")
    b.markdown("**Cache pixel size, within each sex** (validation AUROC)")
    px = pd.DataFrame(D["pixel_by_sex"])
    px = px[px["finding"].isin(WEAK + ["coronary_artery_wall_calcification"])].assign(finding=lambda f: f["finding"].map(nice))
    b.dataframe(px.rename(columns={"F_fine": "women, small px", "F_coarse": "women, large px", "M_fine": "men, small px",
                                   "M_coarse": "men, large px"}), hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                               ["women, small px", "women, large px", "men, small px", "men, large px"]})
    lo, med, hi = D["pixel_range"]
    b.caption(f"Each scan is stretched to 224 px, so one pixel covers {lo:.2f}–{hi:.2f} mm (median {med:.2f}), set by "
              "body size. Larger pixels went with worse weak findings, which pointed at resolution.")

    st.markdown("**Step 6 · testing the two input-side causes**")
    c1, c2 = st.columns(2, gap="large")
    pf = pd.DataFrame(D["fix_pf_val"])
    win = pf[pf["experiment"] == "p4_win_abmil"].assign(name=lambda f: f["finding"].map(nice))
    wv = next(r for r in D["fix_val"] if r["experiment"] == "p4_win_abmil")
    c1.markdown(f"**6A · soft-tissue window (W400/L40)**: macro {ci(wv['d_auroc'], wv['auroc_lo'], wv['auroc_hi'], 3)} — rejected")
    c1.dataframe(win.assign(change=lambda f: [ci(d, l, h, 3) for d, l, h in zip(f["d"], f["lo"], f["hi"])])
                 .sort_values("d")[["name", "change"]].style.map(colour_ci, subset=["change"]),
                 hide_index=True, width="stretch", height=300)
    c1.caption("Worse on every finding, including its targets (lymphadenopathy, hiatal hernia, pericardial effusion). "
               "The encoder only knows the wide window.")
    res = pd.DataFrame(D["res448"]).assign(name=lambda f: f["finding"].map(nice))
    c2.markdown(f"**6B · 448 px instead of 224 px** (same 1,411 scans): macro {res['d'].mean():+.4f}")
    c2.dataframe(res.assign(change=lambda f: [ci(d, l, h, 3) for d, l, h in zip(f["d"], f["lo"], f["hi"])])
                 .sort_values("d")[["name", "probe_224", "probe_448", "change"]].style.map(colour_ci, subset=["change"]),
                 hide_index=True, width="stretch", height=300,
                 column_config={"probe_224": st.column_config.NumberColumn("224 px", format="%.3f"),
                                "probe_448": st.column_config.NumberColumn("448 px", format="%.3f")})
    c2.caption("Scans re-downloaded and encoded chunk by chunk, HU volumes deleted at once (only embeddings kept). "
               "Metal, calcium and mosaic pattern gain; the weak findings do not, and two get worse.")

# ------------------------------------------------------------------ fixes tried
with tabs[2]:
    FV = {r["experiment"]: r for r in D["fix_val"]}
    FT = {r["experiment"]: r for r in D["fix_test"]}
    rows = [("4a", "Query MIL, no context", "p4_qmil_none", VIOLET), ("4a", "Query MIL, conv z-context", "p4_qmil_conv", VIOLET),
            ("4a", "Query MIL, transformer z-context", "p4_qmil_tf", VIOLET),
            ("4a", "Query MIL, transformer, 4 queries", "p4_qmil_tf_q4", VIOLET),
            ("4b", "ABMIL on CLS+mean+max slice vector", "p4_cmm_abmil", TEAL),
            ("4b", "Query MIL on CLS+mean+max", "p4_cmm_qmil_tf_q4", TEAL),
            ("6A", "ABMIL on a soft-tissue window", "p4_win_abmil", AMBER)]
    AP = {(r["split"], r["tag"]): r for r in D.get("auprc_macro", [])}
    metric = st.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p4_metric") or "AUROC"
    single = []
    for step, lab, e, col in rows:
        v, t = FV.get(e), FT.get(e)
        if v and metric == "AUROC":
            single.append({"step": step, "model": names.model_name(e, False, 6826), "fix": lab, "val AUROC": v["macro_auroc"],
                           "Δ val (95% CI)": ci(v["d_auroc"], v["auroc_lo"], v["auroc_hi"]),
                           "Δ weak 7 (val)": v["d_auroc_weak7"],
                           "test AUROC": t["macro_auroc"] if t else None,
                           "Δ test (95% CI)": ci(t["d_auroc"], t["auroc_lo"], t["auroc_hi"]) if t else "not scored"})
        elif v:
            av, at = AP.get(("val", e)), AP.get(("test", e))
            single.append({"step": step, "model": names.model_name(e, False, 6826), "fix": lab, "val AUPRC": av["auprc"],
                           "Δ val (95% CI)": ci(av["d"], av["lo"], av["hi"]),
                           "Δ weak 7 (val)": av["d_weak7"],
                           "test AUPRC": at["auprc"] if at else None,
                           "Δ test (95% CI)": ci(at["d"], at["lo"], at["hi"]) if at else "not scored"})
    st.markdown(f"**Single fixes** (vs Phase 2, 5 seeds each; macro {metric})")
    st.caption(names.LEGEND)
    st.dataframe(pd.DataFrame(single).style.map(colour_ci, subset=["Δ val (95% CI)", "Δ test (95% CI)"]),
                 hide_index=True, width="stretch",
                 column_config={"val AUROC": st.column_config.NumberColumn(format="%.4f"),
                                "test AUROC": st.column_config.NumberColumn(format="%.4f"),
                                "val AUPRC": st.column_config.NumberColumn(format="%.4f"),
                                "test AUPRC": st.column_config.NumberColumn(format="%.4f"),
                                "Δ weak 7 (val)": st.column_config.NumberColumn(format="%+.4f")})
    st.caption("4a: a new aggregator (learnable queries per finding, context along z). 4b: each slice described by "
               "CLS + mean + max of its patch tokens. No single fix beats Phase 2; their validation gains on "
               "bronchiectasis and atelectasis did not replicate on test.")
    ens = [("P2 · Full · ABMIL · 6.8k, 10 seeds (seed control)", "P2 10 seeds  vs  P2 5 seeds"),
           ("P4 · Full · ABMIL + QMIL · 6.8k", "P2 + p4_qmil_tf_q4  vs  P2 10 seeds"),
           ("P4 · Full · ABMIL + CMM-QMIL · 6.8k", "P2 + p4_cmm_qmil_tf_q4  vs  P2 10 seeds"),
           ("P4 · Full · ABMIL + QMIL + CMM-QMIL · 6.8k", "P2 + p4_qmil_tf_q4 + p4_cmm_qmil_tf_q4  vs  P2 10 seeds"),
           ("P4 · Full · 4-head ensemble · 6.8k (kept)", E4)]
    st.markdown("**Aggregator ensembles** (vs a seed-matched 10-seed Phase 2)")
    st.dataframe(pd.DataFrame([{
        "ensemble": lab, "Δ val (95% CI)": ci(CV[t]["d"], CV[t]["lo"], CV[t]["hi"]), "test AUROC": CT[t]["auroc"],
        "Δ test (95% CI)": ci(CT[t]["d"], CT[t]["lo"], CT[t]["hi"]),
        "Δ test AUPRC (95% CI)": ci(CT[t]["dap"], CT[t]["aplo"], CT[t]["aphi"]),
        "test AUPRC": AP[("test", t)]["auprc"] if ("test", t) in AP else None,
        "Δ test weak-7 AUPRC (95% CI)": ci(AP[("test", t)]["d_weak7"], AP[("test", t)]["wlo"], AP[("test", t)]["whi"])
        if ("test", t) in AP else "–",
        "findings better / worse": f"{int(CT[t]['up'])} / {int(CT[t]['down'])}"} for lab, t in ens])
        .style.map(colour_ci, subset=["Δ val (95% CI)", "Δ test (95% CI)", "Δ test AUPRC (95% CI)", "Δ test weak-7 AUPRC (95% CI)"]),
        hide_index=True, width="stretch", column_config={"test AUROC": st.column_config.NumberColumn(format="%.4f"),
                                                         "test AUPRC": st.column_config.NumberColumn(format="%.4f")})
    pf_ap = pd.DataFrame([r for r in D.get("auprc_pf", []) if r["split"] == "test" and r["tag"] == E4])
    if len(pf_ap):
        with st.expander("Kept ensemble per finding, test AUPRC vs the 10-seed Phase 2"):
            st.dataframe(pf_ap.assign(finding=lambda f: f["finding"].map(nice),
                                      change=lambda f: [ci(d, l, h) for d, l, h in zip(f["d"], f["lo"], f["hi"])])
                         .sort_values("d")[["finding", "base", "auprc", "change"]].style.map(colour_ci, subset=["change"]),
                         hide_index=True, width="stretch",
                         column_config={"base": st.column_config.NumberColumn("10-seed Phase 2", format="%.3f"),
                                        "auprc": st.column_config.NumberColumn("kept ensemble", format="%.3f")})
    st.caption("Different heads on the same encoder make different mistakes, so their average is better. Ten Phase-2 "
               "seeds alone add almost nothing, so the gain is aggregator diversity. Cost: four heads per scan instead "
               "of one; the encoder pass is shared.")

# ------------------------------------------------------------------ verdict
with tabs[3]:
    s1 = {r["finding"]: r for r in D["step1"]}
    st.dataframe(pd.DataFrame([{"finding": nice(v["finding"]), "val AUROC": s1[v["finding"]]["auroc"],
                                "evidence for the cause": v["evidence"].replace("&gt;", ">"),
                                "fixes tested": v["tested"], "result": v["result"], "lever left": v["lever"]}
                               for v in D["verdict"]]),
                 hide_index=True, width="stretch", row_height=70,
                 column_config={"val AUROC": st.column_config.NumberColumn(format="%.3f", width="small"),
                                "evidence for the cause": st.column_config.TextColumn(width="large")})
    st.caption("Every lever around the encoder has been tested for these seven findings. What is left is the "
               "representation itself (a different or additional encoder, patch-level or 3D features, a nodule-aware "
               "branch) and more data, ideally proven on a second, independent dataset.")
