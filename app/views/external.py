"""RAD-ChestCT: the external evaluation. How the CT-RATE models do on another hospital's scans without any change (A5), and
how much RAD training data and which adaptation recover the loss (A6).

Reads outputs/rad_chestct/app_data.json (scripts/rad_chestct/make_app_data.py): aggregate numbers only. RAD-ChestCT may not be
passed on, so this page shows no scan, no per-scan prediction and offers no RAD scan in "Predict a scan".
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app import ui

ui.page_header("External test · RAD-ChestCT",
               "Every model so far was trained and tested on CT-RATE (Turkey). RAD-ChestCT (Duke, USA) is a different hospital, "
               "scanner mix and label extractor. The question: do the models, and LASS's slice selection, still work there, and "
               "how much local data do they need? Scores are macro AUROC over the 14 findings that map from one label set to the other. "
               "Both label sets are extracted from reports, not checked by a clinician.")
D = ui.rad_chestct()
if D is None:
    st.info("No RAD-ChestCT results yet (run scripts/rad_chestct/make_app_data.py).")
    st.stop()

MODEL = {"full": "Full (every slice)", "lass": "LASS ★ (~26 slices)"}
STRAT = {"A": "A · head only", "B": "B · aggregator + head", "C": "C · LoRA encoder + B"}
COLOUR = {"A": "#8a8984", "B": "#2a78d6", "C": "#d55e00"}
SHAPE = {"A": "circle", "B": "square", "C": "diamond"}
ORDER = ["5%", "10%", "25%", "50%", "100%"]


def nice(name: str) -> str:
    return name.replace("_", " ").capitalize()


def ci(v, lo, hi, nd=3) -> str:
    return f"{v:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


Z, T = D["zero_shot"], D["test"]
zs, ref = Z["summary"], pd.DataFrame(Z["reference"])
zm = zs["models"]
diff = zs["lass_minus_full"]["auroc"]
ct = ref[(ref.dataset == "CT-RATE test") & (ref.group == "all")].set_index("model").macro_auroc

m = st.columns(4)
m[0].metric("LASS, zero-shot on RAD test", f"{zm['lass']['macro_auroc']['value']:.3f}",
            f"{zm['lass']['macro_auroc']['value'] - ct['lass']:+.3f} vs CT-RATE test", border=True,
            help=f"No RAD training. CT-RATE test, same 14 findings: {ct['lass']:.3f}. 95% CI on RAD "
                 f"{zm['lass']['macro_auroc']['lo']:.3f} to {zm['lass']['macro_auroc']['hi']:.3f}.")
m[1].metric("LASS − Full, zero-shot", f"{diff['value']:+.3f}", border=True,
            help=f"RAD test, paired 95% CI {diff['lo']:+.4f} to {diff['hi']:+.4f}: not shown to differ.")
m[2].metric("Slices LASS reads on RAD", f"{zm['lass']['slices_read_mean']:.1f} of {zm['lass']['n_slices_mean']:.0f}", border=True,
            help="About 12% of the encoder compute. The selector was used unchanged.")
if T:
    G = pd.DataFrame(T["gains"])
    rec = T["summary"]["recommended"]["strategy"]
    g = G[(G.model == "lass") & (G.strategy == rec) & (G.fraction == 100)].iloc[0]
    m[3].metric(f"LASS adapted ({rec}, 100% of train)", f"{g.auroc:.3f}", f"{g.gain_auroc:+.3f} vs zero-shot", border=True,
                help=f"RAD test, paired 95% CI of the gain {g.gain_auroc_lo:+.4f} to {g.gain_auroc_hi:+.4f}.")
else:
    m[3].metric("LASS adapted", "test pending", border=True,
                help="Adaptation is still running. RAD test is read once, when every run is finished.")

tab_zs, tab_adapt, tab_compute, tab_limits = st.tabs(["Without adaptation", "With adaptation", "Compute", "Limits"])

with tab_zs:
    left, right = st.columns([3, 2], gap="large")
    pl = pd.DataFrame(Z["per_label"])
    pl = pl[(pl.model == "lass") & (pl.tier == "primary")].copy()
    pl["finding"] = pl.label.map(nice)
    pl["ctrate"] = pl.label.map(Z["ctrate_per_label"]["lass"])
    pl["change"] = pl.auroc - pl.ctrate
    with left:
        st.markdown("**AUROC per finding: CT-RATE test → RAD test (LASS, no adaptation)**")
        order = pl.sort_values("change").finding.tolist()
        long = pl.melt(["finding", "change", "n_pos"], ["ctrate", "auroc"], "dataset", "value")
        long["dataset"] = long.dataset.map({"ctrate": "CT-RATE test", "auroc": "RAD-ChestCT test"})
        y = alt.Y("finding:N", sort=order, title=None, axis=alt.Axis(labelLimit=240))
        xs = alt.Scale(domain=[0.6, 1.0], zero=False)
        line = alt.Chart(pl).mark_rule(strokeWidth=2, color="#c9c8c3").encode(y=y, x=alt.X("ctrate:Q", scale=xs), x2="auroc:Q")
        dots = alt.Chart(long).mark_point(size=85, filled=True, opacity=1).encode(
            y=y, x=alt.X("value:Q", scale=xs, title="AUROC"),
            color=alt.Color("dataset:N", scale=alt.Scale(domain=["CT-RATE test", "RAD-ChestCT test"], range=["#2a78d6", "#d55e00"]),
                            legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("dataset:N", scale=alt.Scale(domain=["CT-RATE test", "RAD-ChestCT test"], range=["circle", "diamond"]), legend=None),
            tooltip=["finding", "dataset", alt.Tooltip("value:Q", format=".3f", title="AUROC"),
                     alt.Tooltip("change:Q", format="+.3f", title="RAD − CT-RATE"), alt.Tooltip("n_pos:Q", title="RAD positives")])
        st.altair_chart((line + dots).properties(height=410), width="stretch")
        st.caption("The drop is uneven. Arterial calcification falls most; RAD's label covers the aorta only, so a label mismatch is "
                   "the leading explanation there, though not proven. Cardiomegaly, emphysema and hiatal hernia hold up.")
    with right:
        st.markdown("**Macro AUROC**")
        t = ref.assign(model=ref.model.map({"full": "Full", "lass": "LASS ★"}),
                       AUROC=[f"{v:.3f} [{a:.3f}, {b:.3f}]" for v, a, b in zip(ref.macro_auroc, ref.lo, ref.hi)])
        t["test set"] = t.dataset + t.group.map({"all": "", "sharp": ", sharp kernel", "soft": ", soft kernel"})
        st.dataframe(t[["model", "test set", "n_scans", "AUROC"]], hide_index=True, width="stretch",
                     column_config={"n_scans": st.column_config.NumberColumn("scans"),
                                    "AUROC": st.column_config.TextColumn("AUROC [95% CI]")})
        st.caption("RAD scans look like CT-RATE's soft-kernel scans, which score as well as sharp ones, so the reconstruction "
                   "kernel does not explain the drop.")
        st.markdown("**Subgroups: LASS − Full**")
        sub = pd.DataFrame(Z["subgroups"]).query("reported == True")
        names = {("kernel_class", "soft"): "Soft kernel", ("thick_slices", "False"): "Slices under 1 mm",
                 ("long_scan", "False"): "Scans up to 450 mm"}
        st.dataframe(pd.DataFrame({"group": [names.get((a, str(b)), str(b)) for a, b in zip(sub.group_by, sub.group)],
                                   "scans": sub.n_scans, "LASS − Full": [ci(a, b, c) for a, b, c in
                                                                         zip(sub.lass_minus_full, sub.diff_lo, sub.diff_hi)]}),
                     hide_index=True, width="stretch")
        st.caption("Groups under 30 scans are not shown. Not corrected for multiple comparisons.")

with tab_adapt:
    V = pd.DataFrame(D["adapt_val"])
    source = "RAD test" if T else "validation (300 scans)"
    if T:
        frame = G[G.fraction > 0].copy()
        zero = G[G.fraction == 0].set_index("model").auroc.to_dict()
    else:
        frame = V.copy()
        zero = V.groupby("model").zs_auroc.first().to_dict()
        st.warning("Validation numbers, and optimistic: the same 300 scans chose when each run stopped. RAD test has not been read "
                   "for adaptation yet; it is scored once, when every run is finished.", icon=":material/hourglass_top:")
    if T:
        PR = pd.DataFrame(T["pairs"])
        cb = PR[(PR.new == "a6_lass_C_f100d0") & (PR.old == "a6_lass_B_f100d0")].iloc[0]
        ab = PR[(PR.new == "a6_lass_B_f100d0") & (PR.old == "a6_full_B_f100d0")].iloc[0]
        q = G[(G.model == "lass") & (G.strategy == "B")].groupby("fraction").gain_auroc.mean()
        st.info(f"Training on RAD recovers part of the drop, and LASS keeps up with reading every slice (B: {ci(ab.auroc, ab.auroc_lo, ab.auroc_hi)}). "
                f"A quarter of the data (566 scans) gives {q[25]:+.3f} of the {q[100]:+.3f} gained with all of it. For LASS, fine-tuning the "
                f"encoder (C) adds nothing measurable over B: {ci(cb.auroc, cb.auroc_lo, cb.auroc_hi, 4)}.", icon=":material/lightbulb:")
    shown = [k for k in STRAT if k in set(frame.strategy)]   # C appears once it is trained
    STRAT_COLOUR = alt.Scale(domain=[STRAT[k] for k in shown], range=[COLOUR[k] for k in shown])
    STRAT_SHAPE = alt.Scale(domain=[STRAT[k] for k in shown], range=[SHAPE[k] for k in shown])
    frame["train"] = frame.fraction.astype(int).astype(str) + "%"
    frame["strategy"] = frame.strategy.map(STRAT)
    agg = frame.groupby(["model", "strategy", "train"], as_index=False).agg(auroc=("auroc", "mean"), low=("auroc", "min"),
                                                                           high=("auroc", "max"), draws=("draw", "size"))
    st.markdown(f"**Macro AUROC by share of RAD training patients, {source}**")
    cols = st.columns(2, gap="large")
    lo_y = min(agg.low.min(), *zero.values()) - 0.004
    hi_y = agg.high.max() + 0.004
    for col, mod in zip(cols, ("full", "lass")):
        a = agg[agg.model == mod]
        x = alt.X("train:O", sort=ORDER, title="RAD training patients used", axis=alt.Axis(labelAngle=0))
        ys = alt.Scale(domain=[lo_y, hi_y], zero=False, nice=False)
        colour = alt.Color("strategy:N", scale=STRAT_COLOUR, legend=alt.Legend(orient="top", title=None, labelLimit=220))
        tip = ["strategy", "train", alt.Tooltip("auroc:Q", format=".4f"), alt.Tooltip("draws:Q", title="random draws"),
               alt.Tooltip("low:Q", format=".4f"), alt.Tooltip("high:Q", format=".4f")]
        base = alt.Chart(a).encode(x=x, color=colour, tooltip=tip)
        rule = alt.Chart(pd.DataFrame({"y": [zero[mod]], "t": [f"no adaptation {zero[mod]:.3f}"]}))
        chart = (rule.mark_rule(strokeDash=[5, 4], color="#8a8984").encode(y=alt.Y("y:Q", scale=ys))
                 + rule.mark_text(align="right", dy=9, color="#8a8984").encode(y=alt.Y("y:Q", scale=ys), x=alt.value("width"), text="t:N")
                 + base.mark_rule(strokeWidth=1.5, opacity=0.55).encode(y=alt.Y("low:Q", scale=ys), y2="high:Q")
                 + base.mark_line(strokeWidth=2).encode(y=alt.Y("auroc:Q", scale=ys, title="Macro AUROC"))
                 + base.mark_point(size=75, filled=True, opacity=1).encode(
                     y=alt.Y("auroc:Q", scale=ys), shape=alt.Shape("strategy:N", scale=STRAT_SHAPE, legend=None)))
        col.markdown(MODEL[mod])
        col.altair_chart(chart.properties(height=330), width="stretch")
    st.caption("5-seed ensembles. At 5, 10 and 25% strategies A and B use three random patient samples (the line is their mean, the bar "
               "their range); every other point is one sample. 100% = 2,286 scans of 2,114 patients. A retrains only the final "
               "classifier, B also the aggregator, C also fine-tunes the slice encoder.")
    if T:
        label = lambda k: f"{'LASS' if 'lass' in k else 'Full'} {'zero-shot' if k.startswith('zs_') else k.split('_')[2]}"
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Gain over no adaptation, 100% of train (RAD test)**")
            h = G[G.fraction == 100]
            st.dataframe(pd.DataFrame({"model": h.model.map(MODEL), "strategy": h.strategy.map(STRAT), "AUROC": h.auroc.round(3),
                                       "AUROC gain": [ci(*v) for v in zip(h.gain_auroc, h.gain_auroc_lo, h.gain_auroc_hi)],
                                       "AUPRC gain": [ci(*v) for v in zip(h.gain_auprc, h.gain_auprc_lo, h.gain_auprc_hi)]}),
                         hide_index=True, width="stretch")
        with b:
            st.markdown("**Head-to-head, 100% of train (RAD test)**")
            st.dataframe(pd.DataFrame({"comparison": [f"{label(n)} − {label(o)}" for n, o in zip(PR.new, PR.old)],
                                       "AUROC": [ci(*v) for v in zip(PR.auroc, PR.auroc_lo, PR.auroc_hi)],
                                       "AUPRC": [ci(*v) for v in zip(PR.auprc, PR.auprc_lo, PR.auprc_hi)]}),
                         hide_index=True, width="stretch")
        st.caption("Paired patient bootstrap, 95% intervals; an interval that includes 0 does not show a difference. "
                   f"Strategy {rec} was named as the recommendation from validation, before the test read, by a margin of 0.0007; "
                   "on test it does not separate from B for LASS, and B is cheaper.")
        st.markdown(f"**Change per finding: LASS, strategy {rec} − zero-shot (RAD test)**")
        L = pd.DataFrame(T["per_label"])
        L = L[(L.model == "lass") & (L.tier == "primary")].pivot(index="label", columns="strategy", values="auroc")
        ch = pd.DataFrame(T["label_gains"])
        ch = ch[(ch.model == "lass") & (ch.strategy == rec) & (ch.tier == "primary")].copy()
        ch["finding"], ch["zero"], ch["new"] = ch.label.map(nice), ch.label.map(L["zero-shot"]), ch.label.map(L[rec])
        ch["shown"] = ["higher" if a > 0 else "lower" if b < 0 else "not shown to differ" for a, b in zip(ch.lo, ch.hi)]
        y = alt.Y("finding:N", sort=ch.sort_values("gain", ascending=False).finding.tolist(), title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False))
        base = alt.Chart(ch).encode(
            y=y, color=alt.Color("shown:N", scale=alt.Scale(domain=["higher", "not shown to differ", "lower"], range=["#15803d", "#8a8984", "#b91c1c"]),
                                 legend=alt.Legend(orient="top", title=None)),
            tooltip=["finding", alt.Tooltip("gain:Q", format="+.3f", title="change"), alt.Tooltip("lo:Q", format="+.3f"),
                     alt.Tooltip("hi:Q", format="+.3f"), alt.Tooltip("zero:Q", format=".3f", title="zero-shot"),
                     alt.Tooltip("new:Q", format=".3f", title="adapted")])
        zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a8984", strokeDash=[4, 3]).encode(x="x:Q")
        st.altair_chart((zero_line + base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title="Change in AUROC (95% CI)"), x2="hi:Q")
                         + base.mark_point(size=80, filled=True, opacity=1).encode(x="gain:Q")).properties(height=430), width="stretch")
        st.caption("Single findings have 21 to 279 positive scans, so most intervals are wide. Not corrected for 14 findings.")

    st.markdown("**Probabilities and thresholds**")
    if T:
        o = pd.DataFrame(T["operating"])
        st.dataframe(pd.DataFrame({"model": o.model.map(MODEL), "strategy": o.strategy.map(lambda s: STRAT.get(s, "No adaptation")),
                                   "calibration error, raw": o.ece_raw.round(3), "after local calibration": o.ece_platt.round(3),
                                   "sensitivity at 95% specificity target": o.spec95_sens.round(3), "specificity reached": o.spec95_spec.round(3)}),
                     hide_index=True, width="stretch")
    e = zm["lass"]["ece"]
    st.caption(f"Without adaptation, CT-RATE thresholds call too many findings on RAD. Calibrating on 300 local scans brings LASS's "
               f"calibration error from {e['raw']:.3f} to {e['rad_val_platt']:.3f}, but does not change the ranking (AUROC).")

with tab_compute:
    GF = 119.3
    fs, ls = zm["full"]["slices_read_mean"], zm["lass"]["slices_read_mean"]
    c = pd.DataFrame([{"setup": "Full, any strategy", "slices": fs, "gflops": fs * GF},
                      {"setup": "LASS, zero-shot / A / B", "slices": ls, "gflops": ls * GF + 5.76},
                      {"setup": "LASS, C (LoRA)", "slices": ls + 8, "gflops": (ls + 8) * GF + 5.76}])
    c["share"] = 100 * c.gflops / c.gflops.iloc[0]
    st.dataframe(c, hide_index=True, width="stretch", column_config={
        "setup": "Model", "slices": st.column_config.NumberColumn("Slice-encoder passes per scan", format="%.1f"),
        "gflops": st.column_config.NumberColumn("GFLOPs per scan", format="%.0f"),
        "share": st.column_config.ProgressColumn("Share of Full", format="%.1f%%", min_value=0, max_value=100)})
    st.caption("ViT-L/16 at 224 px, 119.3 GFLOPs per slice. With C, LASS still picks slices using the CT-RATE encoder, so its first 16 "
               "slices pass the encoder's upper half twice; that adds 8 slice-passes.")

with tab_limits:
    st.markdown("""
- **Labels:** both datasets' labels come from automatic report extraction. Of the 14 findings, 9 match exactly and 5 only under
  conditions (arterial and coronary calcification, lung nodule, hiatal hernia, peribronchial thickening).
- **Size:** RAD test has 360 scans from one centre. Differences under about 0.01 AUROC cannot be resolved.
- **Validation:** the 300 validation scans choose when training stops as well as the settings, so validation scores run high.
- **LoRA:** one adapter per data share; only the heads are repeated over 5 seeds.
- **Scope:** these results are for public-to-public transfer. They do not predict how the model does on local hospital data.
- **Data use:** RAD-ChestCT is licensed CC BY-NC-ND and may not be passed on. This page shows aggregate results only.
""")
