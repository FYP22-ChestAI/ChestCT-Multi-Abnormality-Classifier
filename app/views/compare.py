"""Compare any trained models: overall metrics, per finding, per scanner kernel, clinical operating point,
and training curves. Seeds of a configuration are averaged (mean ± std)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, names, ui
from app.scan import readable

METRICS = {"macro_auroc": "Macro AUROC", "macro_auprc": "Macro AUPRC", "micro_auroc": "Micro AUROC",
           "macro_f1": "Macro F1"}
PER_FINDING = {"auroc": "AUROC", "auprc": "AUPRC", "f1": "F1", "sensitivity": "Sensitivity",
               "specificity": "Specificity"}

ui.page_header("Compare models", "Pick the models to compare. On test, scores are those of the seed ensemble (the "
                                 "seeds' probabilities averaged), as in the progress reports; ± and whiskers show "
                                 "the spread between single seeds.")
r = ui.results()
models = ui.models()
if r is None or not models:
    st.stop()
by_label = {m.label: m for m in models}
label_of = {m.config_hash: m.label for m in models}
# the models the progress reports compare: the Phase-5 primary, its full-slice twin, the equal-data baseline,
# the Phase-2 model and the Phase-3 LASS model
DEFAULT = ["P5 · LASS · QMIL · 12.8k ★", "P5 · Full · QMIL · 12.8k", "P5 · Full · ABMIL · 12.8k",
           "P2 · Full · ABMIL · 6.8k", "P3 · LASS · ABMIL · 6.8k"]

st.caption(names.LEGEND)
f1, f2 = st.columns([3, 2])
phases = sorted({names.parts(m.label)["phase"] for m in models}, reverse=True)
pick_phase = f1.pills("Phase", phases, selection_mode="multi", default=phases, key="cmp_phase",
                      help="Which project phase trained the model.") or phases
pick_slices = f2.pills("Slices", ["Full", "LASS"], selection_mode="multi", default=["Full", "LASS"], key="cmp_slices",
                       help="Full: the model reads every slice (~226 per scan). LASS: only the ~22 slices LASS "
                            "selects (10% of the encoder compute).") or ["Full", "LASS"]
shown = sorted((m for m in models if names.parts(m.label)["phase"] in pick_phase
                and names.parts(m.label)["slices"] in pick_slices),
               key=lambda m: (names.parts(m.label)["phase"], m.score or 0.0), reverse=True)
options = [m.label for m in shown]

c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
chosen = c1.multiselect("Models", options, default=[d for d in DEFAULT if d in options] or options[:5],
                        placeholder="Choose models…",
                        help="Newest phase first, then by test macro AUROC (seed ensemble). The default is the "
                             "Phase-5 primary model, its full-slice twin, the equal-data ABMIL baseline, the Phase-2 "
                             "model and the Phase-3 LASS model.")
split = c2.segmented_control("Data split", ["Test", "Validation"], default="Test",
                             help="Test: held-out scans, evaluated once per seed. Validation: used to pick the "
                                  "best epoch and the thresholds.") or "Test"
if not chosen:
    st.info("Choose at least one model.")
    st.stop()
hashes = [by_label[c].config_hash for c in chosen]


def _test_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    return frame[frame["config_hash"].isin(hashes) & (frame["eval_split"] == "test")].assign(
        model=lambda f: f["config_hash"].map(label_of))


if split == "Test":
    overall = _test_frame(r.test)
    overall = overall[overall["group_by"] == "all"] if not overall.empty else overall
    per_label = _test_frame(r.test_labels)
    per_label = per_label[per_label["group_by"] == "all"] if not per_label.empty else per_label
    prefix = ""
else:
    overall = r.runs[r.runs["config_hash"].isin(hashes) & (r.runs["status"] == "finished")].assign(
        model=lambda f: f["config_hash"].map(label_of))
    per_label = r.val_labels[r.val_labels["config_hash"].isin(hashes)].assign(
        model=lambda f: f["config_hash"].map(label_of))
    prefix = "val_"

missing = [c for c in chosen if c not in set(overall.get("model", []))]
if missing:
    st.caption("Not evaluated on this split: " + ", ".join(missing))

tab_overall, tab_finding, tab_kernel, tab_clinical, tab_curves = st.tabs(
    ["Overall", "Per finding", "By scanner kernel", "Clinical operating point", "Training curves"])

ENSEMBLE, SEED_MEAN = "Seed ensemble", "Mean of seeds"
ens = ui.ensemble_reports(r)
ens = ens[ens.index.isin(hashes)].assign(model=lambda f: f.index.map(label_of)) if not ens.empty else ens
score = ENSEMBLE if split == "Test" and not ens.empty else SEED_MEAN

with tab_overall:
    if overall.empty:
        st.info("None of the chosen models has results on this split.")
    else:
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        if split == "Test" and not ens.empty:
            score = b.segmented_control("Score", [ENSEMBLE, SEED_MEAN], default=ENSEMBLE, key="overall_score",
                                        help="Seed ensemble: the seeds' probabilities averaged per scan, then scored "
                                             "(the numbers in the progress reports). Mean of seeds: each seed scored "
                                             "on its own, then averaged (± = spread between seeds).") or ENSEMBLE
        names = [m for m in METRICS if prefix + m in overall and (score == SEED_MEAN or m in ens)]
        metric = a.segmented_control("Metric", names, default=names[0], format_func=METRICS.get,
                                     key="overall_metric") or names[0]
        if metric not in names:
            metric = names[0]
        seeds = overall[["model", prefix + metric]].rename(columns={prefix + metric: metric})
        if score == ENSEMBLE:
            stats = ens[["model", metric]].rename(columns={metric: "mean"}).assign(
                std=float("nan"), seeds=lambda f: f["model"].map(overall.groupby("model").size()))
            title = f"{METRICS[metric]} (test, seed ensemble)"
            chart = charts.metric_bars(stats, metric, title, points=seeds)
        else:
            stats = overall.groupby("model")[prefix + metric].agg(["mean", "std", "count"]).reset_index()
            stats = stats.rename(columns={"count": "seeds"})
            chart = charts.metric_bars(stats, metric, f"{METRICS[metric]} ({split.lower()}, mean of seeds)")
        st.altair_chart(chart, width="stretch")
        st.caption("Bar = the seed ensemble; small ticks = single seeds." if score == ENSEMBLE else
                   "Bar = mean over seeds; whisker = ± 1 standard deviation between seeds.")
        table = overall.groupby("model")[[prefix + m for m in names]].agg(["mean", "std"])
        shown = pd.DataFrame({f"{METRICS[m]} (seeds)": [f"{a:.4f} ± {b:.4f}" if pd.notna(b) else f"{a:.4f}"
                                                        for a, b in zip(table[(prefix + m, "mean")],
                                                                        table[(prefix + m, "std")])]
                              for m in names}, index=table.index)
        if split == "Test" and not ens.empty:
            for m in ("macro_auprc", "macro_auroc"):
                if m in ens:
                    shown.insert(0, f"{METRICS[m]} (ensemble)", ens.set_index("model")[m].reindex(shown.index)
                                 .map(lambda v: f"{v:.4f}" if pd.notna(v) else "–"))
        shown.insert(0, "Seeds", overall.groupby("model").size())
        st.dataframe(shown.sort_values(shown.columns[1], ascending=False), width="stretch")

with tab_finding:
    if score == ENSEMBLE:  # the seed ensemble's clinical report has the per-finding metrics too
        frames = [ui.ensemble_per_label(by_label[c]).assign(model=c) for c in chosen]
        frames = [f for f in frames if not f.empty]
        if frames:
            per_label = (pd.concat(frames).rename(columns={"label": "finding", "report_sens": "sensitivity",
                                                           "report_spec": "specificity"}))
            st.caption("Seed ensemble on test. Sensitivity and specificity are at the clinical report's "
                       "**present** threshold (95 % specificity on validation).")
    if per_label.empty:
        st.info("No per-finding results for the chosen models on this split.")
    else:
        a, b, c = st.columns([2, 2, 1])
        names = [m for m in PER_FINDING if m in per_label]
        metric = a.segmented_control("Metric", names, default=names[0], format_func=PER_FINDING.get,
                                     key="finding_metric") or names[0]
        pivot = per_label.groupby(["finding", "model"])[metric].mean().unstack("model")
        pivot.index = [readable(f) for f in pivot.index]
        view = c.segmented_control("View", ["Dots", "Grid"], default="Dots", key="finding_view") or "Dots"
        if view == "Dots":
            sort_by = b.selectbox("Order findings by", ["Mean of the chosen models"] + list(pivot.columns))
            st.altair_chart(charts.per_finding_chart(pivot, metric, None if sort_by.startswith("Mean") else sort_by),
                            width="stretch")
            st.caption("Each dot is a model (seeds averaged). The grey bar spans the lowest to the highest model, "
                       "so a long bar is a finding where the models disagree."
                       + (" Dashed line: AUROC 0.80, the clinical gate." if metric == "auroc" else ""))
        else:
            st.altair_chart(charts.finding_heatmap(pivot, metric), width="stretch")

with tab_kernel:
    test = _test_frame(r.test)
    test = test[test["group_by"] == "kernel_class"] if not test.empty else test
    test = test[test["group"].isin(["sharp", "soft"])] if not test.empty else test
    if test.empty:
        st.info("Breakdown by reconstruction kernel exists only for test evaluations of the chosen models.")
    else:
        names = [m for m in METRICS if m in test]
        metric = st.segmented_control("Metric", names, default=names[0], format_func=METRICS.get,
                                      key="kernel_metric") or names[0]
        frame = test.groupby(["model", "group"])[metric].mean().reset_index().rename(columns={"group": "kernel"})
        st.altair_chart(charts.kernel_dumbbell(frame, metric, f"{METRICS[metric]} (test)"), width="stretch")
        gap = frame.pivot(index="model", columns="kernel", values=metric)
        if {"sharp", "soft"} <= set(gap.columns):
            gap["gap (sharp − soft)"] = gap["sharp"] - gap["soft"]
            st.dataframe(gap.style.format("{:.4f}"), width="stretch")
        st.caption("Sharp and soft are the two reconstruction kernels of the same scans. A small gap means the "
                   "model behaves the same whichever kernel the scanner used.")

with tab_clinical:
    clin = r.clinical
    clin = clin[clin["config_hash"].isin(hashes) & clin["ensemble"] & (clin["eval_split"] == "test")] \
        if not clin.empty else clin
    if clin.empty:
        st.info("No clinical report for the chosen models (it is made from the test evaluation of all seeds).")
    else:
        clin = clin.sort_values("reported").drop_duplicates("config_hash", keep="last").assign(
            model=lambda f: f["config_hash"].map(label_of))
        frame = clin.rename(columns={"report_fp_per_scan": "fp", "report_macro_sens": "sens"})
        st.altair_chart(charts.trade_off(frame[["model", "fp", "sens"]]), width="stretch", height=480)
        st.caption("Top left is best: more findings caught, fewer false alarms.")
        cols = {"labels_supported": "Findings passing the gate", "report_macro_sens": "Sensitivity (present)",
                "report_macro_spec": "Specificity (present)", "report_fp_per_scan": "False alarms / scan",
                "uncertain_per_scan": "Uncertain / scan", "macro_ece": "Calibration error (ECE)"}
        table = clin.set_index("model")[[c for c in cols if c in clin]].rename(columns=cols)
        st.dataframe(table.style.format(precision=3), width="stretch")
        st.caption("Seed ensemble on the test set. **Present** is called above the threshold with 95 % specificity "
                   "on validation, **absent** below the one with 90 % sensitivity, **uncertain** in between. "
                   "A finding passes the gate when its AUROC interval, sensitivity, calibration and kernel "
                   "stability all reach the clinical targets.")

with tab_curves:
    cur = r.curves[r.curves["config_hash"].isin(hashes)] if not r.curves.empty else r.curves
    if cur.empty:
        st.info("No training curves for the chosen models.")
    else:
        numeric = [c for c in ("val_macro_auroc", "val_macro_auprc", "val_micro_auroc", "val_loss", "train_loss")
                   if c in cur]
        metric = st.segmented_control("Metric", numeric, default=numeric[0], key="curve_metric",
                                      format_func=lambda c: c.replace("_", " ")) or numeric[0]
        frame = (cur.assign(model=lambda f: f["config_hash"].map(label_of))
                 .groupby(["model", "epoch"])[metric].mean().reset_index())
        st.altair_chart(charts.curves(frame, metric), width="stretch")
        st.caption("Mean over seeds. Training stops at the best epoch + patience (early stopping), so a longer "
                   "line means a later best epoch.")

with st.expander("All training runs"):
    runs = r.runs[r.runs["config_hash"].isin(hashes)].assign(model=lambda f: f["config_hash"].map(label_of))
    keep = ["model", "seed", "status", "best_epoch", "epochs_run", "val_macro_auroc", "val_macro_auprc", "run_id"]
    st.dataframe(runs[[c for c in keep if c in runs]], hide_index=True, width="stretch")
