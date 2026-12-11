"""Phase 5: a more accurate LASS model. One primary method (LASS + query MIL, 5 seeds), every aggregator against its
full-slice twin, the 4-aggregator ensemble as a separate result, what each step tried, and the one-time test results.

Reads outputs/phase5/app_data.json (scripts/phase5/make_app_data.py), which collects the numbers of
outputs/phase5/results.md. Everything is validation unless it says test; test was scored once, for models named in advance.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import names, ui

ui.page_header("Phase 5 · a more accurate LASS model",
               "LASS (Phase 3) reads about 22 of ~230 slices per scan, a tenth of the encoder compute, but lost 0.003 "
               "AUROC against reading every slice. Phase 5 tried to close that gap without changing the 2D encoder. "
               "The method is one aggregation head (query MIL, 5 seeds) on LASS's slices; every aggregator is also "
               "compared with its full-slice twin on the same data. Choices were made on validation (1,411 scans); "
               "CT-RATE test (3,037 scans) was scored once per model. Changes have 95% patient-bootstrap intervals.")
D = ui.phase5()
if D is None or "grid_models" not in D:
    st.info("No Phase-5 results yet (run scripts/phase5/step7_grid.py, then scripts/phase5/make_app_data.py).")
    st.stop()

GREEN, RED, GREY, BLUE, VIOLET, TEAL, INK, AMBER = ("#15803d", "#b91c1c", "#c9c8c3", "#2a78d6", "#6250d6", "#1baf7a",
                                                   "#0f172a", "#b7791f")
WEAK = D["weak"]
P2, P3, CTRL, P5, P5H = ("Phase 2 (6.8k train, all slices)", "Phase-3 LASS (6.8k)", "Phase 2 control (12.8k train, all slices)",
                         "Phase-5 LASS (12.8k, 4-head ensemble)", "Phase-5 LASS, LASS head only (12.8k)")
PRIM, FQ, FENS = ("Phase-5 LASS primary (12.8k, QMIL)", "Full slices + QMIL (12.8k)",
                  "Full slices + 4-aggregator ensemble (12.8k)")
SHORT = {k: names.display(k) for k in (P2, P3, CTRL, P5, P5H, PRIM, FQ, FENS)}  # the app's naming convention
p3 = ui.phase3()
flops = float(p3.row(p3.pick)["flops"]) if p3 is not None else 10.0
AGG = {"abmil": "ABMIL", "qmil": "QMIL", "cmm_abmil": "CMM-ABMIL", "cmm_qmil": "CMM-QMIL", "ens": "4-head ensemble"}
PRIM_NAME, BASE_NAME, ENS_NAME = "P5 · LASS · QMIL · 12.8k ★", "P5 · Full · ABMIL · 12.8k", "P5 · LASS · 4-head ensemble · 12.8k"


def nice(s: str) -> str:
    return (s.replace("_", " ").replace("coronary artery wall calcification", "coronary calcification")
            .replace("arterial wall calcification", "arterial calcification")
            .replace("interlobular septal thickening", "septal thickening")
            .replace("mosaic attenuation pattern", "mosaic attenuation").replace("pulmonary fibrotic sequela", "fibrotic sequela"))


def ci(d, lo, hi, nd: int = 4) -> str:
    return "–" if d is None or d == "" else f"{d:+.{nd}f} ({lo:+.{nd}f} to {hi:+.{nd}f})"


def colour_ci(value) -> str:
    """Green when the whole interval is above 0, red when below."""
    try:
        lo, hi = (float(x) for x in str(value).split("(")[1].rstrip(")").split(" to "))
    except (IndexError, ValueError):
        return ""
    return f"color: {GREEN}; font-weight: 600" if lo > 0 else f"color: {RED}; font-weight: 600" if hi < 0 else ""


def short(label: str) -> str:
    """Grid model label -> the app's naming convention (app/names.py)."""
    return names.display(label)


def step_label(r: dict) -> str:
    """A step-1/1b/1c row -> the convention when it is one LASS experiment on 6.8k scans, else its own description."""
    if "+" in r["model"] or r["model"] not in names.EXPERIMENTS:
        return r["label"]
    return names.model_name(r["model"], True, 6826)


# step-3 results (Phase 2 / Phase-3 LASS on 6.8k) and the step-7 grid (every model on 12.8k)
old = pd.DataFrame(D["final_models"])
gm, gp = pd.DataFrame(D["grid_models"]), pd.DataFrame(D["grid_pairs"])
G = {(r.split, r.key): r for r in gm.itertuples()}
O = {(r.split, r.model): r for r in old.itertuples()}
GP = {(r.split, r.new, r.old): r for r in gp.itertuples()}
main_t = GP[("test", "lass_qmil", "full_abmil")]
twin_t = GP[("test", "lass_qmil", "full_qmil")]
ens_t = GP[("test", "lass_ens", "lass_qmil")]
prim_t, base_t = G[("test", "lass_qmil")], G[("test", "full_abmil")]

m = st.columns(5)
m[0].metric(f"Test macro AUROC · {PRIM_NAME}", f"{prim_t.auroc:.4f}", border=True,
            help=f"One aggregator (query MIL, transformer z-context, 4 queries per finding), 5 seeds, on LASS's ~22 "
                 f"slices, trained on 12,775 scans. Chosen on validation before any step-7 test scoring. P2 · Full · ABMIL · 6.8k: "
                 f"{O[('test', P2)].auroc:.4f}.")
m[1].metric(f"vs {BASE_NAME} (test)", f"{main_t.auroc:+.4f}", border=True,
            help=f"95% CI {main_t.auroc_lo:+.4f} to {main_t.auroc_hi:+.4f}. The baseline reads every slice with the "
                 f"Phase-2 head on the same 12,775 scans (test AUROC {base_t.auroc:.4f}).")
m[2].metric(f"AUPRC vs {BASE_NAME} (test)", f"{main_t.auprc:+.4f}", border=True,
            help=f"95% CI {main_t.auprc_lo:+.4f} to {main_t.auprc_hi:+.4f}. Macro AUPRC {prim_t.auprc:.4f} vs "
                 f"{base_t.auprc:.4f}.")
m[3].metric("Encoder compute", f"{flops:.1f} %", border=True,
            help="Of reading every slice. The aggregation head costs 18 M FLOPs per scan, next to 2.6 T for the encoder "
                 "on LASS's slices.")
m[4].metric("4-head ensemble (test)", f"{G[('test', 'lass_ens')].auroc:.4f}", f"{ens_t.auroc:+.4f} vs primary",
            border=True, help=f"A separate, performance-oriented result: 4 aggregators x 5 seeds averaged. 95% CI of the "
                              f"gain over the primary {ens_t.auroc_lo:+.4f} to {ens_t.auroc_hi:+.4f}.")

st.caption(names.LEGEND)
st.info(D.get("step7_summary", ""), icon=":material/lightbulb:")

tabs = st.tabs(["Main result (test)", "Full vs LASS, every aggregator", "Per finding", "Clinical use", "What we did",
                "Step details"])

# ------------------------------------------------------------------ main result
with tabs[0]:
    keys = ["full_abmil", "lass_qmil", "lass_abmil", "full_ens", "lass_ens"]
    rows = ([dict(model=SHORT[k], slices="all (~230)" if k == P2 else "22", compute=100.0 if k == P2 else flops,
                  networks=5, val=O[("val", k)].auroc, test=O[("test", k)].auroc, weak7=O[("test", k)].weak7,
                  val_ap=O[("val", k)].auprc, test_ap=O[("test", k)].auprc, weak7_ap=O[("test", k)].weak7_ap,
                  data="6.8k") for k in (P2, P3)]
            + [dict(model=short(G[("test", k)].label), slices="all (~230)" if k.startswith("full") else "22",
                    compute=100.0 if k.startswith("full") else flops, networks=int(G[("test", k)].networks),
                    val=G[("val", k)].auroc, test=G[("test", k)].auroc, weak7=G[("test", k)].weak7,
                    val_ap=G[("val", k)].auprc, test_ap=G[("test", k)].auprc, weak7_ap=G[("test", k)].weak7_ap,
                    data="12.8k") for k in keys])
    metric = st.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p5_metric") or "AUROC"
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown(f"**Macro {metric}, validation and test** (5 seeds per aggregator; the same 3,037 test scans as every phase)")
        cols = ["val", "test"] if metric == "AUROC" else ["val_ap", "test_ap"]
        long = (pd.DataFrame(rows).melt(id_vars=["model"], value_vars=cols, var_name="split", value_name="score")
                .replace({"split": {"val_ap": "val", "test_ap": "test"}}))
        dom = [0.82, 0.845] if metric == "AUROC" else [0.50, 0.585]
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("model:N", sort=[r["model"] for r in rows], title=None),
            x=alt.X("score:Q", title=f"Macro {metric}", scale=alt.Scale(domain=dom, clamp=True)),
            yOffset=alt.YOffset("split:N", sort=["val", "test"]),
            color=alt.Color("split:N", sort=["val", "test"], scale=alt.Scale(range=[GREY, INK]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", "split", alt.Tooltip("score:Q", format=".4f")])
        st.altair_chart(chart.properties(height=380), width="stretch")
    with b:
        st.markdown("**The models**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"compute": st.column_config.NumberColumn("compute %", format="%.1f"),
                                    "networks": st.column_config.NumberColumn("networks averaged"),
                                    "data": st.column_config.TextColumn("train"),
                                    "val": st.column_config.NumberColumn(format="%.4f"),
                                    "test": st.column_config.NumberColumn(format="%.4f"),
                                    "weak7": st.column_config.NumberColumn("test weak-7", format="%.4f"),
                                    "val_ap": st.column_config.NumberColumn("val AUPRC", format="%.4f"),
                                    "test_ap": st.column_config.NumberColumn("test AUPRC", format="%.4f"),
                                    "weak7_ap": st.column_config.NumberColumn("test weak-7 AUPRC", format="%.4f")})
        st.caption("**Full** reads every slice; **LASS** reads ~22 slices chosen by the Phase-3 selector. **Networks "
                   "averaged**: 5 seeds per aggregator. **Weak-7**: mean of the seven findings Phase 4 found hardest "
                   "(nodule, lymphadenopathy, fibrotic sequela, atelectasis, hiatal hernia, bronchiectasis, peribronchial "
                   "thickening). AUPRC (average precision) weighs the positives and suits rare findings.")

    st.markdown("**Paired comparisons** (green = whole interval above 0, red = below)")
    c1, c2 = st.columns([1, 3])
    split = c1.segmented_control("Split", ["test", "val"], default="test", key="p5_split") or "test"
    groups = list(dict.fromkeys(gp["group"]))
    pick = c2.multiselect("Groups", groups, default=["main", "ensemble benefit"], key="p5_groups")
    show = gp[(gp.split == split) & gp.group.isin(pick)]
    st.dataframe(pd.DataFrame([{
        "group": r.group, "comparison": f"{short(G[(split, r.new)].label)} vs {short(G[(split, r.old)].label)}",
        "Δ macro AUROC (95% CI)": ci(r.auroc, r.auroc_lo, r.auroc_hi),
        "Δ weak-7 AUROC (95% CI)": ci(r.auroc_weak7, r.auroc_wlo, r.auroc_whi),
        "AUROC better / worse": f"{int(r.auroc_up)} / {int(r.auroc_down)}", "AUROC worse": nice(r.auroc_down_names) or "–",
        "Δ macro AUPRC (95% CI)": ci(r.auprc, r.auprc_lo, r.auprc_hi),
        "Δ weak-7 AUPRC (95% CI)": ci(r.auprc_weak7, r.auprc_wlo, r.auprc_whi),
        "AUPRC better / worse": f"{int(r.auprc_up)} / {int(r.auprc_down)}"}
        for r in show.itertuples()]).style.map(colour_ci, subset=["Δ macro AUROC (95% CI)", "Δ weak-7 AUROC (95% CI)",
                                                                   "Δ macro AUPRC (95% CI)", "Δ weak-7 AUPRC (95% CI)"]),
        hide_index=True, width="stretch")
    st.markdown(D.get("step7_bullets", ""))

# ------------------------------------------------------------------ the grid
with tabs[1]:
    st.markdown("**Every aggregator twice: reading every slice and reading LASS's ~22 slices** (same 12,775 train scans, "
                "same 5 seeds, same training recipe; only the slices differ)")
    c1, c2 = st.columns([1, 1])
    gsplit = c1.segmented_control("Split", ["test", "val"], default="test", key="p5_g_split") or "test"
    gmetric = c2.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p5_g_metric") or "AUROC"
    col = "auroc" if gmetric == "AUROC" else "auprc"
    g = gm[gm.split == gsplit].copy()
    g["aggregator"] = [AGG[k.split("_", 1)[1]] for k in g["key"]]
    g["slices "] = ["every slice (100% compute)" if k.startswith("full") else f"LASS, ~22 slices ({flops:.0f}% compute)"
                    for k in g["key"]]
    order = list(AGG.values())
    lo_ = float(g[col].min()) - (0.004 if col == "auroc" else 0.01)
    yy = alt.Y("aggregator:N", sort=order, title=None)
    bars = alt.Chart(g.assign(floor=lo_)).mark_bar(cornerRadiusEnd=3).encode(
        y=yy, x=alt.X(f"{col}:Q", title=f"{gsplit} macro {gmetric}", scale=alt.Scale(domain=[lo_, float(g[col].max()) + 0.002])),
        x2="floor:Q", yOffset=alt.YOffset("slices :N"),
        color=alt.Color("slices :N", scale=alt.Scale(range=[INK, TEAL]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label", alt.Tooltip(f"{col}:Q", format=".4f"), "networks"])
    txt = alt.Chart(g).mark_text(align="left", dx=4, fontSize=11, color="#334155").encode(
        y=yy, yOffset=alt.YOffset("slices :N"), x=f"{col}:Q", text=alt.Text(f"{col}:Q", format=".4f"))
    a, b = st.columns([3, 2], gap="large")
    a.altair_chart(alt.layer(bars, txt).properties(height=380), width="stretch")
    with b:
        st.markdown("**What LASS costs, per aggregator** (LASS minus full slices)")
        sc = gp[(gp.split == gsplit) & (gp.group == "selection cost")]
        st.dataframe(pd.DataFrame([{
            "aggregator": AGG[r.new.split("_", 1)[1]],
            f"Δ {gmetric} (95% CI)": ci(getattr(r, col), getattr(r, f"{col}_lo"), getattr(r, f"{col}_hi")),
            f"Δ weak-7 (95% CI)": ci(getattr(r, f"{col}_weak7"), getattr(r, f"{col}_wlo"), getattr(r, f"{col}_whi")),
            "findings better / worse": f"{int(getattr(r, f'{col}_up'))} / {int(getattr(r, f'{col}_down'))}"}
            for r in sc.itertuples()]).style.map(colour_ci, subset=[f"Δ {gmetric} (95% CI)", "Δ weak-7 (95% CI)"]),
            hide_index=True, width="stretch")
        st.caption("A negative change is the accuracy LASS gives up for reading a tenth of the slices. An interval "
                   "that crosses 0 is a tie.")
        st.markdown("**Aggregators against ABMIL** (same slices)")
        ag = gp[(gp.split == gsplit) & gp.group.isin(["aggregator on LASS", "aggregator on full"])]
        st.dataframe(pd.DataFrame([{
            "slices": "LASS" if r.group.endswith("LASS") else "full", "aggregator": AGG[r.new.split("_", 1)[1]],
            f"Δ {gmetric} vs ABMIL (95% CI)": ci(getattr(r, col), getattr(r, f"{col}_lo"), getattr(r, f"{col}_hi"))}
            for r in ag.itertuples()]).style.map(colour_ci, subset=[f"Δ {gmetric} vs ABMIL (95% CI)"]),
            hide_index=True, width="stretch")
    st.markdown(D.get("step7_grid_note", ""))

# ------------------------------------------------------------------ per finding
with tabs[2]:
    gf = pd.DataFrame(D["grid_per_finding"])
    pf_old = pd.DataFrame(D["final_per_finding"])
    c1, c3, c2 = st.columns([1, 1, 2])
    split = c1.segmented_control("Split", ["test", "val"], default="test", key="p5_pf_split") or "test"
    pmetric = c3.segmented_control("Metric", ["AUROC", "AUPRC"], default="AUROC", key="p5_pf_metric") or "AUROC"
    pairs = {f"{short(G[('test', r.new)].label)} vs {short(G[('test', r.old)].label)}": ("grid", r.new, r.old)
             for r in gp[gp.split == "test"].itertuples()}
    pairs.update({f"{SHORT[a]} vs {SHORT[b]}": ("old", f"{a} vs {b}", None) for a, b in [(P5, P2), (CTRL, P2)]})
    choice = c2.selectbox("Comparison", list(pairs), index=0)
    src, new, base = pairs[choice]
    if src == "grid":
        v = gf[(gf.split == split) & (gf.new == new) & (gf.old == base) & (gf.metric == pmetric.lower())].drop(
            columns=["old", "new"]).rename(columns={"old_value": "old", "new_value": "new"}).copy()
    else:
        v = pf_old[(pf_old.split == split) & (pf_old.pair == new)].copy()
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
    a.caption("Red dot at the left edge = one of the seven weak findings. 'Before' is the second model of the comparison.")
    b.dataframe(v.sort_values("d")[["name", "old", "new", "d", "lo", "hi"]], hide_index=True, width="stretch", height=480,
                column_config={"old": st.column_config.NumberColumn("before", format="%.4f"),
                               "new": st.column_config.NumberColumn("after", format="%.4f"),
                               "d": st.column_config.NumberColumn("change", format="%+.4f"),
                               "lo": st.column_config.NumberColumn(format="%+.4f"),
                               "hi": st.column_config.NumberColumn(format="%+.4f")})

# ------------------------------------------------------------------ clinical use
with tabs[3]:
    if "clinical_compare" not in D:
        st.info("No clinical report for the Phase-5 models yet (scripts/phase5/step6_model.py).")
    else:
        cc = pd.DataFrame(D["clinical_compare"]).set_index("model")
        st.markdown("**The primary model as it would be used: three answers per finding** (test; calibration and both "
                    "cut-offs chosen on validation, then applied unchanged)")
        st.caption("**Present** from the threshold with 95% specificity on validation; **absent** below the threshold with "
                   "90% sensitivity; in between **uncertain**, for a person to look at. Same rules "
                   "(configs/model/clinical.yaml) for every model. Try it on any scan in *Predict a scan*.")
        k = st.columns(5)
        h, c2 = cc.loc[PRIM if PRIM in cc.index else P5], cc.loc[CTRL]
        k[0].metric("False alarms per scan", f"{h.report_fp_per_scan:.2f}", f"{h.report_fp_per_scan - c2.report_fp_per_scan:+.2f} vs Full · ABMIL",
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
        order = [x for x in (P2, P3, CTRL, FQ, FENS, PRIM, P5) if x in cc.index]
        t = cc.loc[order, list(rows)].rename(columns=rows).T.rename(columns=SHORT)
        st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f") for c in t.columns})
        st.markdown("**Per finding** (test) · gate: AUROC CI low ≥ 0.80, sensitivity of 'present' ≥ 0.60, ECE ≤ 0.05, "
                    "sharp/soft flip rate ≤ 0.10, kernel sensitivity gap ≤ 0.10")
        pl = pd.DataFrame(D["clinical_per_label"]).assign(finding=lambda f: f["label"].map(nice))
        cols = ["finding", "status_primary", "status_ensemble", "status_control", "auroc", "auprc", "report_sens", "report_spec", "report_ppv",
                "ruleout_sens", "uncertain_rate", "ece"]
        st.dataframe(pl.sort_values("auroc", ascending=False)[[c for c in cols if c in pl]].style.map(
            lambda v: f"color: {GREEN}; font-weight: 600" if v == "supported" else "", subset=[c for c in ("status_primary", "status_ensemble", "status_control") if c in pl]),
            hide_index=True, width="stretch",
            column_config={"status_primary": "gate: P5 · LASS · QMIL ★", "status_ensemble": "gate: P5 · LASS · 4-head ens.",
                           "status_control": "gate: P5 · Full · ABMIL",
                           **{c: st.column_config.NumberColumn(format="%.3f") for c in
                              ["auroc", "auprc", "report_sens", "report_spec", "report_ppv", "ruleout_sens",
                               "uncertain_rate", "ece"]},
                           "report_sens": st.column_config.NumberColumn("sens. 'present'", format="%.3f"),
                           "report_spec": st.column_config.NumberColumn("spec. 'present'", format="%.3f"),
                           "report_ppv": st.column_config.NumberColumn("PPV 'present'", format="%.3f"),
                           "ruleout_sens": st.column_config.NumberColumn("sens. of not-'absent'", format="%.3f"),
                           "uncertain_rate": st.column_config.NumberColumn("uncertain share", format="%.3f")})
        st.caption(D.get("clinical_note", ""))

# ------------------------------------------------------------------ the journey
with tabs[4]:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Validation AUROC along the kept path**")
        path = pd.DataFrame([
            dict(stage="P3 · LASS · ABMIL|(start)", auroc=O[("val", P3)].auroc, kind="start"),
            dict(stage="Step 1|4 heads on LASS slices", auroc=next(j for j in D["journey"] if j["step"] == "1")["val"], kind="kept"),
            dict(stage="Step 3|+5,000 patients (4 heads)", auroc=G[("val", "lass_ens")].auroc, kind="kept"),
            dict(stage="Step 7|P5 · LASS · QMIL ★", auroc=G[("val", "lass_qmil")].auroc, kind="primary")])
        order = path["stage"].tolist()
        lo = round(float(path["auroc"].min()) - 0.006, 3)
        y = alt.Y("auroc:Q", title="Validation macro AUROC", scale=alt.Scale(domain=[lo, 0.841]))
        x = alt.X("stage:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')"))
        bars = alt.Chart(path.assign(floor=lo)).mark_bar(size=54, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=x, y=y, y2="floor:Q", color=alt.Color("kind:N", legend=None,
                                                    scale=alt.Scale(domain=["start", "kept", "primary"], range=[VIOLET, TEAL, AMBER])),
            tooltip=[alt.Tooltip("stage:N"), alt.Tooltip("auroc:Q", format=".4f")])
        text = alt.Chart(path).mark_text(dy=-8, fontWeight="bold", color="#334155").encode(
            x=x, y=y, text=alt.Text("auroc:Q", format=".4f"))
        refs = pd.DataFrame([dict(y=O[("val", P2)].auroc, name="P2 · Full · ABMIL · 6.8k"),
                             dict(y=G[("val", "full_abmil")].auroc, name="P5 · Full · ABMIL · 12.8k (baseline)")])
        rules = alt.Chart(refs).mark_rule(strokeDash=[6, 4], color=INK).encode(y="y:Q")
        labels = alt.Chart(refs).mark_text(align="left", dx=4, dy=-6, fontSize=11, color="#475569").encode(
            y="y:Q", x=alt.value(0), text="name:N")
        st.altair_chart(alt.layer(bars, text, rules, labels).properties(height=360), width="stretch")
        st.caption("Dashed lines: reading every slice with the Phase-2 head, on the old and on the enlarged training "
                   "set. Every bar keeps LASS's selection, so the compute stays at a tenth. Amber: the primary method "
                   "(one aggregator), the model the thesis reports; the 4-head ensemble is the separate, "
                   "performance-oriented result.")
    with right:
        st.markdown("**Each step: the question, the answer, the decision**")
        tone = {"kept": ("kept", GREEN), "rejected": ("rejected", RED), "failed": ("failed the gate", RED),
                "tie": ("tie, not adopted", "#64748b"), "diagnosis": ("diagnosis", BLUE)}
        base = {"1": "vs P3 · LASS · ABMIL", "1b": "vs P3 · LASS · ABMIL", "1c": "vs P3 · LASS · ABMIL", "2": "probe, grid vs CLS",
                "3": "vs step 1", "7": "P5 · LASS · QMIL ★ vs P5 · Full · ABMIL"}
        for j in D["journey"]:
            word, col = tone[j["verdict"]]
            with st.container(border=True):
                st.markdown(f"**Step {j['step']} · {j['title']}** &nbsp; "
                            f"<span style='color:{col};font-weight:600'>{word}</span>", unsafe_allow_html=True)
                st.markdown(f"*{j['question']}*  \n{j['answer']}")
                if j["d"] is not None:
                    st.caption(f"Validation {base[j['step']]}: {ci(j['d'], j['lo'], j['hi'])}"
                               + (f" · AUROC {j['val']:.4f}" if j["val"] else ""))

# ------------------------------------------------------------------ step details
with tabs[5]:
    def macro_table(rows, base_lo="lass_lo", base_hi="lass_hi"):
        return pd.DataFrame([{
            "model": step_label(r), "slices": r["mean_slices"], "val AUROC": r["val_auroc"],
            "Δ vs P3 · LASS · ABMIL (95% CI)": ci(r["d_vs_lass"], r[base_lo], r[base_hi]),
            "Δ vs P2 · Full · ABMIL (95% CI)": ci(r["d_vs_phase2"], r["p2_lo"], r["p2_hi"]),
            "Δ weak-7 vs LASS (95% CI)": ci(r["weak7_vs_lass"], r["weak_lo"], r["weak_hi"])} for r in rows]).style.map(
            colour_ci, subset=["Δ vs P3 · LASS · ABMIL (95% CI)", "Δ vs P2 · Full · ABMIL (95% CI)", "Δ weak-7 vs LASS (95% CI)"])

    cfg = {"slices": st.column_config.NumberColumn(format="%.1f"), "val AUROC": st.column_config.NumberColumn(format="%.4f")}
    with st.expander("**Step 7 · one primary method, every aggregator against full slices**", expanded=True):
        st.markdown(D.get("step7_plan_note", ""))
    with st.expander("**Step 1 · stronger heads on LASS slices (kept)**"):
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
    with st.expander("**Step 3 · +5,000 training patients (kept)**"):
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
