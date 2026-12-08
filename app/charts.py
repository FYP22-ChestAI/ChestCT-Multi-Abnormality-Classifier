"""Altair charts of the app. Pure functions of data frames, so they can be tested without Streamlit."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

# one fixed colour per model output, used on every page
STATE_COLOURS = {"present": "#dc2626", "uncertain": "#d97706", "absent": "#64748b", "n/a": "#cbd5e1"}
GATE_AUROC = 0.80  # the clinical gate asks the lower end of a finding's AUROC interval to reach this


def metric_bars(frame: pd.DataFrame, metric: str, title: str, points: pd.DataFrame | None = None) -> alt.LayerChart:
    """One horizontal bar per model (``frame``: model, mean, std, seeds), best on top, with a ±1 std whisker.
    ``points`` (model, <metric>) adds a small tick per single seed."""
    frame = frame.sort_values("mean", ascending=False).assign(lo=lambda f: f["mean"] - f["std"].fillna(0),
                                                              hi=lambda f: f["mean"] + f["std"].fillna(0))
    points = points[points["model"].isin(frame["model"])] if points is not None else pd.DataFrame()
    if not points.empty:  # the value label goes right of the highest seed too
        frame["hi_label"] = np.fmax(frame["hi"], frame["model"].map(points.groupby("model")[metric].max()))
    else:
        frame["hi_label"] = frame["hi"]
    order = frame["model"].tolist()
    lo = max(0.0, min(float(frame["lo"].min()), float(points[metric].min()) if not points.empty else 1.0) - 0.02)
    hi = min(1.0, float(frame["hi_label"].max()) + 0.01)
    scale = alt.Scale(domain=[lo, hi], clamp=True)
    y = alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelLimit=360))
    x = alt.X("mean:Q", title=title, scale=scale)
    tip = ["model", alt.Tooltip("mean:Q", title=title, format=".4f"), alt.Tooltip("std:Q", format=".4f"), "seeds"]
    layers = [
        alt.Chart(frame).mark_bar(cornerRadiusEnd=3, height={"band": 0.7}).encode(
            y=y, x=x, tooltip=tip,
            color=alt.condition(alt.datum.model == order[0], alt.value("#2563eb"), alt.value("#93c5fd"))),
        alt.Chart(frame).mark_rule(color="#1e293b").encode(y=y, x="lo:Q", x2="hi:Q"),
        alt.Chart(frame).mark_text(align="left", dx=6, fontSize=11, color="#475569").encode(
            y=y, x="hi_label:Q", text=alt.Text("mean:Q", format=".4f")),
    ]
    if not points.empty:
        layers.append(alt.Chart(points).mark_tick(color="#1e293b", thickness=2, size=14, opacity=0.55).encode(
            y=y, x=alt.X(f"{metric}:Q", scale=scale),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".4f", title="single seed")]))
    return alt.layer(*layers).properties(height=alt.Step(34))


def kernel_dumbbell(frame: pd.DataFrame, value: str, title: str) -> alt.LayerChart:
    """One row per model: a dot per reconstruction kernel (``frame``: model, kernel, <value>), joined by a
    line, so the gap between kernels is visible at a glance."""
    y = alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=360),
              sort=frame.groupby("model")[value].mean().sort_values(ascending=False).index.tolist())
    x = alt.X(f"{value}:Q", title=title, scale=alt.Scale(zero=False))
    span = frame.groupby("model")[value].agg(lo="min", hi="max").reset_index()
    line = alt.Chart(span).mark_rule(color="#cbd5e1", size=5).encode(
        y=y, x=alt.X("lo:Q", scale=alt.Scale(zero=False)), x2="hi:Q")
    dots = alt.Chart(frame).mark_circle(size=160, opacity=1).encode(
        y=y, x=x, color=alt.Color("kernel:N", title="Kernel", scale=alt.Scale(domain=["sharp", "soft"],
                                                                             range=["#1d4ed8", "#f59e0b"]),
                                  legend=alt.Legend(orient="top")),
        tooltip=["model", "kernel", alt.Tooltip(f"{value}:Q", format=".4f")])
    return alt.layer(line, dots).properties(height=alt.Step(34))


def per_finding_chart(pivot: pd.DataFrame, metric: str, sort_by: str | None = None) -> alt.LayerChart:
    """One row per finding, one dot per model, a grey bar from the lowest to the highest dot.
    ``pivot``: findings x models. Rows are ordered by ``sort_by`` (a model) or by the mean of all."""
    key = pivot[sort_by] if sort_by in pivot else pivot.mean(axis=1)
    order = key.sort_values(ascending=False).index.tolist()
    long = (pivot.assign(finding=pivot.index).melt(id_vars="finding", var_name="model", value_name=metric)
            .dropna(subset=[metric]))
    y = alt.Y("finding:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    x = alt.X(f"{metric}:Q", scale=alt.Scale(zero=False), title=metric.upper() if len(metric) <= 5 else metric)
    span = long.groupby("finding")[metric].agg(lo="min", hi="max").reset_index()
    layers = [
        alt.Chart(span).mark_rule(color="#cbd5e1", size=6).encode(
            y=y, x=alt.X("lo:Q", scale=alt.Scale(zero=False)), x2="hi:Q"),
        alt.Chart(long).mark_circle(size=120, opacity=0.95).encode(
            y=y, x=x, color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", columns=1,
                                                                               labelLimit=420)),
            tooltip=["finding", "model", alt.Tooltip(f"{metric}:Q", format=".3f")]),
    ]
    if metric == "auroc":
        layers.insert(0, alt.Chart(pd.DataFrame({"x": [GATE_AUROC]})).mark_rule(strokeDash=[4, 3], color="gray")
                      .encode(x="x:Q"))
    return alt.layer(*layers).properties(height=alt.Step(26))


def finding_heatmap(pivot: pd.DataFrame, metric: str) -> alt.LayerChart:
    """Findings x models grid, coloured by the metric, with the value written in each cell."""
    long = pivot.assign(finding=pivot.index).melt(id_vars="finding", var_name="model", value_name=metric)
    order = pivot.mean(axis=1).sort_values(ascending=False).index.tolist()
    base = alt.Chart(long).encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=-30, labelLimit=240, orient="top")),
        y=alt.Y("finding:N", sort=order, title=None))
    rect = base.mark_rect().encode(color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                   tooltip=["finding", "model", alt.Tooltip(f"{metric}:Q", format=".3f")])
    text = base.mark_text(fontSize=11).encode(
        text=alt.Text(f"{metric}:Q", format=".3f"),
        color=alt.condition(f"datum['{metric}'] > {float(long[metric].quantile(0.6))}", alt.value("white"),
                            alt.value("#0f172a")))
    return alt.layer(rect, text).properties(height=alt.Step(26))


def trade_off(frame: pd.DataFrame) -> alt.LayerChart:
    """Clinical operating point of each model (``frame``: model, fp, sens): false alarms per scan (x, lower is
    better) against the sensitivity of the ``present`` call (y, higher is better). Top left is best."""
    base = alt.Chart(frame).encode(
        x=alt.X("fp:Q", title="False alarms per scan (lower is better)", scale=alt.Scale(zero=False, padding=30)),
        y=alt.Y("sens:Q", title="Sensitivity (higher is better)", scale=alt.Scale(zero=False, padding=30)))
    dots = base.mark_circle(size=220, opacity=0.95).encode(
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", columns=1, labelLimit=420)),
        tooltip=["model", alt.Tooltip("fp:Q", format=".3f", title="false alarms / scan"),
                 alt.Tooltip("sens:Q", format=".3f", title="sensitivity")])
    return alt.layer(dots).properties(height=340)


def curves(frame: pd.DataFrame, metric: str) -> alt.Chart:
    """``frame``: epoch, model, <metric> (mean over seeds)."""
    return alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("epoch:Q", title="Epoch"), y=alt.Y(f"{metric}:Q", title=metric, scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", columns=1, labelLimit=420)),
        tooltip=["model", "epoch", alt.Tooltip(f"{metric}:Q", format=".4f")],
    ).properties(height=380)


def metric_points(frame: pd.DataFrame, value: str) -> alt.Chart:
    """Small ticks for single seeds (``frame``: model, <value>), to lay over ``metric_bars``."""
    return alt.Chart(frame).mark_tick(color="#1e293b", thickness=2, size=14, opacity=0.6).encode(
        y=alt.Y("model:N"), x=alt.X(f"{value}:Q"), tooltip=["model", alt.Tooltip(f"{value}:Q", format=".4f")])


# ------------------------------------------------------------------ project progress
def phase_progress(frame: pd.DataFrame) -> alt.LayerChart:
    """Test macro AUROC of the main model of each phase (``frame``: step, phase, auroc, compute, current)."""
    frame = frame.assign(step=frame["step"] + "|(" + frame["compute"] + ")")
    order = frame["step"].tolist()
    lo = round(max(0.0, float(frame["auroc"].min()) - 0.02), 2)
    frame = frame.assign(floor=lo)
    y = alt.Y("auroc:Q", title="Test macro AUROC", scale=alt.Scale(domain=[lo, float(frame["auroc"].max()) + 0.006]))
    base = alt.Chart(frame).encode(x=alt.X("step:N", sort=order, title=None,
                                           axis=alt.Axis(labelAngle=0, labelLimit=200, labelPadding=8,
                                                         labelExpr="split(datum.label, '|')")))
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=56).encode(
        y=y, y2="floor:Q",
        color=alt.Color("phase:N", legend=None, scale=alt.Scale(domain=["Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5"],
                                                                range=["#94a3b8", "#0f172a", "#6250d6", "#2a78d6", "#1baf7a"])),
        tooltip=["phase", alt.Tooltip("auroc:Q", format=".4f"), "compute"])
    text = base.mark_text(dy=-8, fontSize=12, fontWeight="bold", color="#334155").encode(
        y=y, text=alt.Text("auroc:Q", format=".4f"))
    return alt.layer(bars, text).properties(height=320)


# ------------------------------------------------------------------ Phase 3: slice selection
def _family_scale(families: dict) -> alt.Scale:
    return alt.Scale(domain=[n for n, _ in families.values()], range=[c for _, c in families.values()])


def selection_tradeoff(view: pd.DataFrame, value: str, families: dict, target: float, max_compute: float) -> alt.LayerChart:
    """Every configuration: compute (% of Phase 2) against its change vs Phase 2 (``value``), coloured by family.
    Green band = within the target; dashed line = Phase 2; the configuration carried forward is a star."""
    lo = min(float(view[value].min()), target) - 0.002
    y = alt.Y(f"{value}:Q", title="Change vs Phase 2 (0 = no loss)", scale=alt.Scale(domain=[lo, 0.004], clamp=True))
    x = alt.X("compute:Q", title="Encoder compute per scan (% of Phase 2, selection included)",
              scale=alt.Scale(domain=[0, max(25.0, float(view["compute"].max()) + 1)]))
    band = alt.Chart(pd.DataFrame({"y": [target], "y2": [0.004], "x": [0], "x2": [max_compute]})).mark_rect(
        color="#16a34a", opacity=0.08).encode(y="y:Q", y2="y2:Q", x="x:Q", x2="x2:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[6, 4], color="#0f172a").encode(y="y:Q")
    tgt = alt.Chart(pd.DataFrame({"y": [target]})).mark_rule(strokeDash=[2, 3], color="#16a34a").encode(y="y:Q")
    cap = alt.Chart(pd.DataFrame({"x": [max_compute]})).mark_rule(strokeDash=[2, 3], color="#16a34a").encode(x="x:Q")
    tip = ["method", "family", "k", alt.Tooltip("slices:Q", format=".1f"), alt.Tooltip("compute:Q", format=".1f"),
           alt.Tooltip("auroc:Q", format=".4f", title="macro AUROC"), alt.Tooltip("d_auroc:Q", format="+.4f"),
           alt.Tooltip("d_auprc:Q", format="+.4f"), "worst_finding", alt.Tooltip("worst:Q", format="+.4f")]
    dots = alt.Chart(view[~view["carried_forward"]]).mark_circle(size=70, opacity=0.8).encode(
        x=x, y=y, color=alt.Color("family:N", title=None, scale=_family_scale(families),
                                  legend=alt.Legend(orient="top", columns=3, labelLimit=260)), tooltip=tip)
    star = alt.Chart(view[view["carried_forward"]]).mark_point(shape="diamond", size=320, filled=True,
                                                                 color="#6250d6", stroke="#0f172a", strokeWidth=1.5) \
        .encode(x=x, y=y, tooltip=tip)
    return alt.layer(band, zero, tgt, cap, dots, star).properties(height=440).interactive()


def selection_forest(view: pd.DataFrame, families: dict, target: float) -> alt.LayerChart:
    """Change in macro AUROC vs Phase 2 with its 95 % CI, one row per configuration, best first."""
    order = view.sort_values("d_auroc", ascending=False)["method"].tolist()
    y = alt.Y("method:N", sort=order, title=None, axis=alt.Axis(labelLimit=320))
    x_scale = alt.Scale(domain=[min(float(view["lo"].min()), target) - 0.002, max(0.002, float(view["hi"].max()) + 0.001)])
    colour = alt.Color("family:N", title=None, scale=_family_scale(families), legend=alt.Legend(orient="top", columns=3))
    tip = ["method", "family", alt.Tooltip("d_auroc:Q", format="+.4f"), alt.Tooltip("lo:Q", format="+.4f"),
           alt.Tooltip("hi:Q", format="+.4f"), alt.Tooltip("compute:Q", format=".1f")]
    rule = alt.Chart(view).mark_rule(size=2).encode(y=y, x=alt.X("lo:Q", scale=x_scale), x2="hi:Q", color=colour)
    dot = alt.Chart(view).mark_point(size=90, filled=True).encode(
        y=y, x=alt.X("d_auroc:Q", scale=x_scale, title="Change in test macro AUROC vs Phase 2 (95 % CI)"),
        color=colour, tooltip=tip)
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[6, 4], color="#0f172a").encode(x="x:Q")
    tgt = alt.Chart(pd.DataFrame({"x": [target]})).mark_rule(strokeDash=[2, 3], color="#16a34a").encode(x="x:Q")
    return alt.layer(tgt, zero, rule, dot).properties(height=alt.Step(24))


def finding_change(frame: pd.DataFrame, target: float) -> alt.LayerChart:
    """Per finding, the change in AUROC vs Phase 2 (``frame``: finding, method, change). The first method is
    drawn as bars (green within the target, red beyond), the others as rings."""
    methods = frame["method"].unique().tolist()
    main = frame[frame["method"] == methods[0]].assign(ok=lambda f: np.where(f["change"] >= target, "within target",
                                                                               "beyond target"))
    order = main.sort_values("change", ascending=False)["finding"].tolist()
    y = alt.Y("finding:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    bars = alt.Chart(main).mark_bar(height={"band": 0.65}).encode(
        y=y, x=alt.X("change:Q", title=f"Change in test AUROC vs Phase 2 (bars: {methods[0]})"),
        color=alt.Color("ok:N", title=None, scale=alt.Scale(domain=["within target", "beyond target"],
                                                            range=["#16a34a", "#dc2626"]),
                        legend=alt.Legend(orient="top")),
        tooltip=["finding", "method", alt.Tooltip("change:Q", format="+.4f")])
    layers = [bars, alt.Chart(pd.DataFrame({"x": [target]})).mark_rule(strokeDash=[2, 3], color="#dc2626")
              .encode(x="x:Q")]
    if len(methods) > 1:
        layers.append(alt.Chart(frame[frame["method"] != methods[0]]).mark_point(size=70, filled=False, strokeWidth=2)
                      .encode(y=y, x="change:Q", shape=alt.Shape("method:N", title=None, legend=alt.Legend(orient="top")),
                              color=alt.value("#2563eb"),
                              tooltip=["finding", "method", alt.Tooltip("change:Q", format="+.4f")]))
    return alt.layer(*layers).properties(height=alt.Step(24))


# ------------------------------------------------------------------ dataset
SPLIT_COLOURS = {"train": "#94a3b8", "val": "#f59e0b", "test": "#2563eb"}
KERNEL_COLOURS = {"sharp": "#1d4ed8", "soft": "#f59e0b", "other": "#cbd5e1"}


def stacked_counts(frame: pd.DataFrame, category: str, colours: dict, title: str) -> alt.Chart:
    """Scans per split, stacked by ``category`` (``frame``: split, <category>, scans)."""
    return alt.Chart(frame).mark_bar(height={"band": 0.6}).encode(
        y=alt.Y("split:N", sort=["train", "val", "test"], title=None),
        x=alt.X("scans:Q", title=title, stack="zero"),
        color=alt.Color(f"{category}:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(colours), range=list(colours.values()))),
        order=alt.Order(f"{category}:N"),
        tooltip=["split", f"{category}:N", "scans:Q", alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=alt.Step(40))


def prevalence_chart(frame: pd.DataFrame, value: str = "prevalence") -> alt.Chart:
    """Share (or number) of scans with each finding, per split (``frame``: finding, split, prevalence, scans)."""
    order = (frame[frame["split"] == "train"].sort_values(value, ascending=False)["finding"].tolist()
             or frame.sort_values(value, ascending=False)["finding"].unique().tolist())
    y = alt.Y("finding:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    x = alt.X(f"{value}:Q", title="Share of scans with the finding" if value == "prevalence" else "Scans",
              axis=alt.Axis(format="%" if value == "prevalence" else "d"), scale=alt.Scale(zero=True))
    span = frame.groupby("finding")[value].agg(lo="min", hi="max").reset_index()
    line = alt.Chart(span).mark_rule(color="#cbd5e1", size=6).encode(y=y, x=alt.X("lo:Q"), x2="hi:Q")
    dots = alt.Chart(frame).mark_circle(size=130, opacity=0.95).encode(
        y=y, x=x,
        color=alt.Color("split:N", title=None, sort=["train", "val", "test"], legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(SPLIT_COLOURS), range=list(SPLIT_COLOURS.values()))),
        tooltip=["finding", "split", alt.Tooltip("prevalence:Q", format=".1%"), "scans:Q"])
    return alt.layer(line, dots).properties(height=alt.Step(28))


def count_histogram(frame: pd.DataFrame, field: str, title: str, step: float | None = None) -> alt.Chart:
    """Share of each split's scans by ``field`` (``frame``: split, <field>), one line per split."""
    x = alt.X(f"{field}:Q", title=title, bin=alt.Bin(step=step) if step else alt.Bin(maxbins=40),
              axis=alt.Axis(format="d"))
    return alt.Chart(frame).transform_joinaggregate(total="count()", groupby=["split"]).transform_calculate(
        w="1 / datum.total").mark_bar(opacity=0.55, binSpacing=0).encode(
        x=x, y=alt.Y("sum(w):Q", title="Share of the split's scans", stack=None, axis=alt.Axis(format="%")),
        color=alt.Color("split:N", title=None, sort=["train", "val", "test"], legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(SPLIT_COLOURS), range=list(SPLIT_COLOURS.values()))),
        tooltip=["split", alt.Tooltip("sum(w):Q", format=".1%", title="share")],
    ).properties(height=240)


def cooccurrence(matrix: pd.DataFrame) -> alt.LayerChart:
    """``matrix``: findings x findings, P(column | row) -- of the scans with the row finding, the share that
    also have the column finding."""
    long = matrix.rename_axis("given").reset_index().melt(id_vars="given", var_name="also", value_name="share")
    order = matrix.index.tolist()
    base = alt.Chart(long).encode(x=alt.X("also:N", sort=order, title="… also has",
                                          axis=alt.Axis(labelAngle=-50, labelLimit=200, labelOverlap=False,
                                                        labelFontSize=10)),
                                  y=alt.Y("given:N", sort=order, title="Scans with …", axis=alt.Axis(labelLimit=220)))
    rect = base.mark_rect().encode(color=alt.Color("share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]),
                                                   legend=alt.Legend(format="%", title=None)),
                                   tooltip=["given", "also", alt.Tooltip("share:Q", format=".1%")])
    return alt.layer(rect).properties(height=alt.Step(24))


def gpu_history(frame: pd.DataFrame) -> alt.Chart:
    """GPU busy % and memory used % over the last minutes (``frame``: time, series, value)."""
    return alt.Chart(frame).mark_line(interpolate="monotone", strokeWidth=2).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M:%S", labelOverlap=True)),
        y=alt.Y("value:Q", title="%", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["GPU busy", "Memory used"],
                                                                range=["#2563eb", "#f59e0b"]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time:T", format="%H:%M:%S"), "series", alt.Tooltip("value:Q", format=".0f")],
    ).properties(height=220)


def prediction_chart(table: pd.DataFrame) -> alt.LayerChart:
    """One row per finding (``ScanResult.table()``): the probability as a bar coloured by the model's call,
    the uncertain band between the two cut-offs in light grey, and a ring where the report says present."""
    t = table.copy()
    t["truth"] = np.where(t["report"] == "present", "in the report", "")
    order = t.sort_values("probability", ascending=False)["label"].tolist()
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    x_scale = alt.Scale(domain=[0, 1])
    band = alt.Chart(t).mark_bar(color="#e2e8f0", height={"band": 0.8}).encode(
        y=y, x=alt.X("absent below:Q", scale=x_scale), x2="present from:Q")
    bars = alt.Chart(t).mark_bar(cornerRadiusEnd=3, height={"band": 0.45}).encode(
        y=y, x=alt.X("probability:Q", scale=x_scale, title="Probability"),
        color=alt.Color("model:N", title="Model says", scale=alt.Scale(domain=list(STATE_COLOURS),
                                                                       range=list(STATE_COLOURS.values())),
                        legend=alt.Legend(orient="top")),
        tooltip=["label", "model", alt.Tooltip("probability:Q", format=".3f"),
                 alt.Tooltip("absent below:Q", format=".3f"), alt.Tooltip("present from:Q", format=".3f"),
                 alt.Tooltip("report:N", title="report label"), "outcome"])
    ring = alt.Chart(t[t["truth"] != ""]).mark_point(shape="circle", size=150, filled=False, strokeWidth=2,
                                                     color="#0f172a").encode(y=y, x=alt.X("probability:Q"))
    return alt.layer(band, bars, ring).properties(height=alt.Step(26))


def contribution_chart(contrib: np.ndarray, selected: int | None = None, top: list[int] | None = None) -> alt.LayerChart:
    """Each slice's contribution to one finding (red: towards present, blue: away), foot -> head."""
    frame = pd.DataFrame({"slice": np.arange(len(contrib)), "contribution": contrib})
    frame["direction"] = np.where(frame["contribution"] >= 0, "towards present", "towards absent")
    bars = alt.Chart(frame).mark_bar(width={"band": 1}).encode(
        x=alt.X("slice:Q", title="Slice (foot → head)", scale=alt.Scale(domain=[0, len(contrib) - 1], nice=False)),
        y=alt.Y("contribution:Q", title="Contribution"),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["towards present", "towards absent"],
                                                       range=["#dc2626", "#2563eb"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["slice", alt.Tooltip("contribution:Q", format="+.4f")])
    layers = [bars]
    if top:
        layers.append(alt.Chart(frame.iloc[list(top)]).mark_point(shape="triangle-down", size=70, filled=True,
                                                                  color="#0f172a", yOffset=-8)
                      .encode(x="slice:Q", y="contribution:Q"))
    if selected is not None:
        layers.append(alt.Chart(pd.DataFrame({"slice": [selected]})).mark_rule(color="#f59e0b", size=2)
                      .encode(x="slice:Q"))
    return alt.layer(*layers).properties(height=200)
