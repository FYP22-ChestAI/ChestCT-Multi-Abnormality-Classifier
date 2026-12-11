"""The dataset: how many scans in each split, sharp / soft kernels, scanners and patients, how often each
finding appears, and a viewer for any scan with its report labels."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from app import charts, ui
from app.dataset import SPLITS, VIEWS, cooccurrence, display_size, exists, findings_frame, plane, plane_count
from app.scan import WINDOWS, readable, window

ui.page_header("Dataset", "CT-RATE chest CT scans with 18 findings labelled from the radiology reports. Every scan "
                          "was reconstructed with a sharp and/or a soft kernel; splits are by patient, so no "
                          "patient is in two splits.")
loaded = ui.dataset()
if loaded is None:
    st.info("The dataset is read through a trained model's data run; no trained model was found.")
    st.stop()
data, findings, run = loaded
order = ["train", "val", "test"]

tab_counts, tab_findings, tab_viewer = st.tabs(["Scans and patients", "Findings", "View a scan"])

# ------------------------------------------------------------------ counts
with tab_counts:
    per = data.groupby("split").agg(scans=("volume_id", "size"), patients=("patient_id", "nunique")).reindex(order)
    m = st.columns(4)
    m[0].metric("Scans", f"{len(data):,}", delta=f"{data['patient_id'].nunique():,} patients", delta_color="off",
                delta_arrow="off", border=True)
    for col, s in zip(m[1:], order):
        col.metric(SPLITS[s], f"{int(per.loc[s, 'scans']):,} scans", delta=f"{int(per.loc[s, 'patients']):,} patients",
                   delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns(2, gap="large")
    with left:
        k = data.groupby(["split", "kernel"]).size().rename("scans").reset_index()
        k["share"] = k["scans"] / k.groupby("split")["scans"].transform("sum")
        st.markdown("**Reconstruction kernel**")
        st.altair_chart(charts.stacked_counts(k, "kernel", charts.KERNEL_COLOURS, "Scans"), width="stretch")
        table = k.pivot(index="split", columns="kernel", values="scans").reindex(order).fillna(0).astype(int)
        table.index = [SPLITS[s] for s in table.index]
        table["total"] = table.sum(axis=1)
        st.dataframe(table, width="stretch")
        st.caption("Sharp kernels show fine lung detail, soft kernels smooth noise. Validation and test hold both "
                   "reconstructions of the same scan where CT-RATE has them, so a model can be checked for "
                   "giving the same answer on both.")
    with right:
        man = data.assign(manufacturer=data["manufacturer"].replace({"SIEMENS": "Siemens Healthineers"}).fillna("unknown"))
        man = man.groupby(["split", "manufacturer"]).size().rename("scans").reset_index()
        man["share"] = man["scans"] / man.groupby("split")["scans"].transform("sum")
        colours = dict(zip(sorted(man["manufacturer"].unique()), ["#0ea5e9", "#a855f7", "#14b8a6", "#f43f5e", "#94a3b8"]))
        st.markdown("**Scanner manufacturer**")
        st.altair_chart(charts.stacked_counts(man, "manufacturer", colours, "Scans"), width="stretch")
        sex = data["sex"].map({"M": "male", "F": "female"}).fillna("unknown")
        s = pd.crosstab(data["split"], sex).reindex(order)
        s.index = [SPLITS[i] for i in s.index]
        ages = data.groupby("split")["age"].agg(["median", "min", "max"]).reindex(order).round(0)
        s["age (median, range)"] = [f"{a:.0f} ({lo:.0f}–{hi:.0f})" for a, lo, hi in ages.to_numpy()]
        st.markdown("**Patients (per scan)**")
        st.dataframe(s, width="stretch")

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Slices per scan**")
        st.altair_chart(charts.count_histogram(data[["split", "n_slices"]], "n_slices", "Axial slices (1.5 mm apart)",
                                               step=10), width="stretch")
    with b:
        st.markdown("**Patient age**")
        st.altair_chart(charts.count_histogram(data[["split", "age"]].dropna(), "age", "Age (years)", step=5),
                        width="stretch")
    st.caption(f"Data run `{run}` (the scans the models were trained and evaluated on; scans that failed quality "
               "control are left out). Each scan is resampled to 1.5 × 0.75 × 0.75 mm, cropped to the body and "
               "resized to 224 × 224 per slice.")

# ------------------------------------------------------------------ findings
with tab_findings:
    prev = findings_frame(data)
    prev["finding"] = prev["finding"].map(readable)
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    value = b.segmented_control("Show", ["prevalence", "scans"], default="prevalence", key="prev_value",
                                format_func={"prevalence": "Share", "scans": "Count"}.get) or "prevalence"
    a.markdown("**How often each finding is in the report**")
    st.altair_chart(charts.prevalence_chart(prev, value), width="stretch")
    pivot = prev.pivot(index="finding", columns="split", values="prevalence")[order]
    st.caption(f"Most common: {pivot['train'].idxmax().lower()} ({pivot['train'].max():.0%} of training scans); "
               f"rarest: {pivot['train'].idxmin().lower()} ({pivot['train'].min():.0%}). The splits have similar "
               "rates, so test scores are not skewed by a different mix of findings.")

    a, b = st.columns([2, 3], gap="large")
    with a:
        st.markdown("**Findings per scan**")
        st.altair_chart(charts.count_histogram(data[["split", "n_findings"]], "n_findings",
                                               "Findings in the report", step=1), width="stretch")
        normal = data.groupby("split")["n_findings"].apply(lambda s: (s == 0).mean()).reindex(order)
        st.caption("No finding at all: " + ", ".join(f"{SPLITS[s].lower()} {v:.0%}" for s, v in normal.items())
                   + f". On average {data['n_findings'].mean():.1f} findings per scan.")
    with b:
        st.markdown("**Findings that appear together**")
        co = cooccurrence(data)
        co.index = co.columns = [readable(f) for f in co.index]
        st.altair_chart(charts.cooccurrence(co), width="stretch")
        st.caption("Row = scans with that finding; colour = the share of them that also have the column's finding "
                   "(all splits).")

# ------------------------------------------------------------------ viewer
with tab_viewer:
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.6, 1.2, 2])
        split = c1.segmented_control("Split", list(SPLITS), default="test", format_func=SPLITS.get,
                                     key="ds_split") or "test"
        kernel = c2.segmented_control("Kernel", ["All", "sharp", "soft"], default="All", key="ds_kernel") or "All"
        wanted = c3.selectbox("Report mentions", ["Any finding", "No finding (normal)"] + [readable(f) for f in findings],
                              key="ds_finding")
        shown = data[data["split"] == split]
        if kernel != "All":
            shown = shown[shown["kernel"] == kernel]
        if wanted == "No finding (normal)":
            shown = shown[shown["n_findings"] == 0]
        elif wanted != "Any finding":
            shown = shown[shown[findings[[readable(f) for f in findings].index(wanted)]] == 1]
        options = shown["volume_id"].tolist()
        if not options:
            st.warning("No scan matches these filters.")
            st.stop()
        if st.session_state.get("ds_scan") not in options:
            st.session_state["ds_scan"] = options[0]
        f1, f2 = st.columns([5, 1], vertical_alignment="bottom")
        f2.button("Random", icon=":material/casino:", width="stretch", key="ds_random",
                  on_click=lambda: st.session_state.update(ds_scan=random.choice(options)))
        info = data.set_index("volume_id")
        vid = f1.selectbox(f"Scan ({len(options):,} match)", options, key="ds_scan",
                           format_func=lambda v: f"{v}  ·  {info.at[v, 'kernel']}  ·  {info.at[v, 'n_findings']} finding(s)")

    row = info.loc[vid]
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown(f"### {vid}")
        age = f"{row['age']:.0f} y" if pd.notna(row["age"]) else "age unknown"
        sex = {"M": "male", "F": "female"}.get(row["sex"], "sex unknown")
        st.caption(f"Patient `{row['patient_id']}` · {sex}, {age} · {SPLITS[row['split']].lower()} split")
        st.caption(f"{row['manufacturer']} {row['scanner'] if pd.notna(row['scanner']) else ''} · kernel "
                   f"{row['kernel_name']} ({row['kernel']}) · {int(row['n_slices'])} slices · "
                   f"{row['x_mm']:.0f} × {row['y_mm']:.0f} × {row['z_mm']:.0f} mm")
        present = [f for f in findings if row[f] == 1]
        absent = [f for f in findings if row[f] == 0]
        unknown = [f for f in findings if pd.isna(row[f])]
        with st.container(border=True):
            st.markdown(f"**In the report** · {len(present)}")
            st.markdown("<div class='finding-list'>" + (" ".join(ui.badge("present", readable(f)) for f in present)
                                                        or "<span style='opacity:.6'>no finding (normal scan)</span>")
                        + "</div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"**Not in the report** · {len(absent)}")
            st.markdown("<div class='finding-list'>" + " ".join(ui.badge("absent", readable(f)) for f in absent)
                        + "</div>", unsafe_allow_html=True)
            if unknown:
                st.caption("Not labelled: " + ", ".join(readable(f) for f in unknown))
        st.caption("Labels are extracted automatically from the radiology report, so a few may be wrong.")
        if row["split"] in ("val", "test"):
            def _to_predict(v=vid, s=row["split"]):
                st.session_state.update(split={"test": "Test", "val": "Validation"}[s], kernel="All", scan=v,
                                        predict_finding="Any finding")
            if st.button("Predict this scan", icon=":material/radiology:", on_click=_to_predict, type="primary"):
                st.switch_page("views/predict.py")
        else:
            st.caption("Training scans are not offered for prediction: the models learned from them.")

    with left:
        if not exists(row["npy_path"]):
            st.warning(f"The image cache of this scan is not on this machine ({row['npy_path']}).")
        else:
            hu = np.load(row["npy_path"], mmap_mode="r")
            v1, v2 = st.columns([3, 2])
            view = v1.segmented_control("View", VIEWS, default="Axial", key="ds_view") or "Axial"
            win = v2.segmented_control("Window", list(WINDOWS), default="Lung", key="ds_window") or "Lung"
            n = plane_count(hu.shape, view)
            key = f"ds_pos::{vid}::{view}"
            if key not in st.session_state:
                st.session_state[key] = n // 2
            label = {"Axial": "Slice (foot → head)", "Coronal": "Position (back → front)",
                     "Sagittal": "Position (patient's left → right)"}[view]
            k = st.slider(label, 0, n - 1, key=key)
            centre, width = WINDOWS[win]
            img = Image.fromarray(window(plane(hu, view, k), centre, width))
            st.image(img.resize(display_size(row, view), Image.Resampling.BICUBIC),
                     caption=f"{view} {k + 1} of {n} · {win.lower()} window · shown at the scan's real proportions")
