"""Predict the findings of one validation or test scan with any trained model, compare them with the
radiology report labels, and see which slices (and, on a GPU, which regions) drove each finding."""
from __future__ import annotations

import random

import streamlit as st
from PIL import Image

from app import charts, ui
from app.scan import STATES, WINDOWS, overlay, radiological, readable, window

ENSEMBLE = "All seeds (ensemble)"
SPLITS = {"Test": "test", "Validation": "val"}
CAM_GPU_MIB = 2560  # Grad-CAM peaks at ~1.4 GB plus the CUDA context; below this much free memory use the CPU

ui.page_header("Predict a scan", "Choose a model and a CT scan from the validation or test set. The model runs live "
                                 "on the scan's stored slice embeddings.")
# a model needs its seed ensemble's calibration and thresholds (<config>/ensemble) for the clinical states; the
# Phase-4 analysis runs have none and are shown on the Phase 4 page instead
models = [m for m in ui.models() if m.can_predict and (m.ensemble_dir.is_dir() or len(m.seeds) == 1)]
models = ui.phase5_models() + models  # the Phase-5 LASS models first: the primary, then the 4-aggregator ensemble
if not models:
    st.info("No model can predict on this machine: it needs the model's checkpoints and slice embeddings "
            "(data/embeddings/).")
    st.stop()
by_label = {m.label: m for m in models}

# ------------------------------------------------------------------ choose the model and the scan
with st.container(border=True):
    c1, c2, c3 = st.columns([3, 1.3, 1.2])
    model = by_label[c1.selectbox("Model", list(by_label), help="★ = the Phase-5 LASS primary model (one aggregator, "
                                  "query MIL, 5 seeds; reads about 22 of ~230 slices). Next is the Phase-5 4-aggregator "
                                  "ensemble (20 runs, slightly more accurate). The others are sorted by test macro AUROC, best first. "
                                  "Models whose slice embeddings are not on this machine are not listed.")]
    fixed = getattr(model, "fixed_ensemble", False)
    seeds = c2.selectbox("Seeds", [ENSEMBLE] if fixed else
                         [ENSEMBLE] + [f"Seed {d.name.removeprefix('seed')}" for d in model.seeds],
                         help="The ensemble averages the seeds' probabilities, as the clinical report does."
                              + (" A Phase-5 model is calibrated as one seed ensemble, so it is used whole."
                                 if fixed else ""))
    # no default when another page (Dataset -> "Predict this scan") already chose the value
    split = SPLITS[c3.segmented_control("Data split", list(SPLITS), key="split",
                                        default=None if "split" in st.session_state else "Test") or "Test"]
    seed_dirs = tuple(str(d) for d in model.seeds) if seeds == ENSEMBLE else \
        (str(model.seeds[[f"Seed {d.name.removeprefix('seed')}" for d in model.seeds].index(seeds)]),)
    predictor = ui.predictor(seed_dirs, str(model.ensemble_dir))
    vols = ui.volumes(seed_dirs, str(model.ensemble_dir), split)

    f1, f2, f3, f4 = st.columns([1.2, 2, 3, 0.8], vertical_alignment="bottom")
    kernel = f1.segmented_control("Kernel", ["All", "sharp", "soft"], key="kernel",
                                  default=None if "kernel" in st.session_state else "All") or "All"
    finding_filter = f2.selectbox("Report mentions", ["Any finding", "No finding (normal)"]
                                  + [readable(f) for f in predictor.findings],
                                  help="Only list scans whose report labels include this finding.",
                                  key="predict_finding")
    shown = vols if kernel == "All" else vols[vols["kernel"] == kernel]
    n_true = shown[predictor.findings].fillna(0).sum(axis=1)
    if finding_filter == "No finding (normal)":
        shown = shown[n_true == 0]
    elif finding_filter != "Any finding":
        shown = shown[shown[predictor.findings[[readable(f) for f in predictor.findings].index(finding_filter)]] == 1]
    options = shown["volume_id"].tolist()
    if not options:
        st.warning("No scan matches these filters.")
        st.stop()
    counts = dict(zip(vols["volume_id"], vols[predictor.findings].fillna(0).sum(axis=1).astype(int)))
    kernels = dict(zip(vols["volume_id"], vols["kernel"]))
    if st.session_state.get("scan") not in options:
        st.session_state["scan"] = options[0]
    f4.button("Random", icon=":material/casino:", width="stretch",
              on_click=lambda: st.session_state.update(scan=random.choice(options)))
    volume_id = f3.selectbox(f"Scan ({len(options):,} match)", options, key="scan",
                             format_func=lambda v: f"{v}  ·  {kernels[v]}  ·  {counts[v]} finding(s) in report")

# ------------------------------------------------------------------ the prediction
result = predictor.predict(volume_id)
table = result.table()
n = {s: int((table["model"] == s).sum()) for s in STATES}
outcomes = table["outcome"].value_counts()
labelled = table[table["report"].isin(["present", "absent"])]
confident = labelled[labelled["model"].isin(["present", "absent"])]
correct = int(confident["outcome"].isin(["found", "ruled out"]).sum())

st.markdown(f"### {volume_id}")
st.caption(f"Patient `{result.patient_id}` · {result.kernel} kernel · {result.n_slices} slices"
           + (f" (LASS read {len(result.read)} of them)" if result.read is not None else "")
           + f" · {split} split · {model.label} · {seeds.lower()}")
m = st.columns(5)
m[0].metric("Present", n["present"], border=True)
m[1].metric("Uncertain", n["uncertain"], border=True, help="Between the two cut-offs: a person should look.")
m[2].metric("Absent", n["absent"], border=True)
m[3].metric("In the report", int((table["report"] == "present").sum()), border=True,
            help="Findings the radiology report labels as present for this scan.")
m[4].metric("Confident calls correct", f"{correct} / {len(confident)}", border=True,
            help="Of the findings called present or absent (not uncertain), how many agree with the report label.")

left, right = st.columns([3, 2], gap="large")
with left:
    st.altair_chart(charts.prediction_chart(table), width="stretch")
    st.caption(("Bar = the model's calibrated probability. Light grey band = the uncertain zone between the "
                "*absent below* and *present from* cut-offs. " if result.three_state else
                "No clinical report for this model: one max-F1 threshold splits present from absent. ")
               + "Black ring = the report says the finding is present.")
with right:
    groups = [("found", "Found", "present", "Present in the model's output and in the report."),
              ("review", "Needs review", "uncertain", "The model is not sure: flagged for a person."),
              ("false alarm", "False alarms", "present", "Called present, but the report does not mention it."),
              ("missed", "Missed", "absent", "In the report, but the model called it absent.")]
    for key, title, state, help_text in groups:
        rows = table[table["outcome"] == key]
        if key == "review":
            rows = rows.assign(label=[f"{lab} {'✓' if rep == 'present' else ''}".strip()
                                      for lab, rep in zip(rows["label"], rows["report"])])
        with st.container(border=True):
            st.markdown(f"**{title}** · {len(rows)}", help=help_text)
            st.markdown("<div class='finding-list'>" + (" ".join(ui.badge(state, lab) for lab in rows["label"])
                                                        or "<span style='opacity:.55'>none</span>") + "</div>",
                        unsafe_allow_html=True)
    st.caption(f"Ruled out correctly: {int(outcomes.get('ruled out', 0))} finding(s). "
               "✓ under *Needs review* = the report says present. Report labels are extracted automatically from "
               "the radiology reports, so they are not a perfect reference.")

with st.expander("All findings as a table"):
    st.dataframe(table.drop(columns=["finding"]).rename(columns={"label": "finding"}).style
                 .format({"probability": "{:.3f}", "absent below": "{:.3f}", "present from": "{:.3f}"})
                 .map(lambda v: f"color: {charts.STATE_COLOURS.get(v, '')}; font-weight: 600"
                      if v in charts.STATE_COLOURS else "", subset=["model"]),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ evidence
st.divider()
st.markdown("### Where the model looked")
st.caption("Each slice's exact share of the finding's score. This shows what the model used, not a validated "
           "location of the finding."
           + (" Only the slices LASS selected are read; the others contribute 0." if result.read is not None else ""))
order = table.assign(rank=table["model"].map({"present": 0, "uncertain": 1}).fillna(2)) \
    .sort_values(["rank", "probability"], ascending=[True, False])["finding"].tolist()
e1, e2 = st.columns([2, 1], vertical_alignment="bottom")
finding = e1.selectbox("Finding", order, key=f"finding::{volume_id}",
                       format_func=lambda f: f"{readable(f)}  ·  {result.states[result.findings.index(f)]}  ·  "
                                             f"p = {result.probability[result.findings.index(f)]:.2f}")
win = e2.segmented_control("Window", list(WINDOWS), default="Lung", key="window") or "Lung"
c = result.findings.index(finding)
top = result.top_slices(finding, 5)
slider_key = f"slice::{model.config_hash}::{seeds}::{volume_id}::{finding}"
if slider_key not in st.session_state:
    st.session_state[slider_key] = int(top[0])

st.altair_chart(charts.contribution_chart(result.contributions[c], st.session_state[slider_key],
                                          [int(t) for t in top]), width="stretch", height=230)

cam_key = f"cam::{model.config_hash}::{seeds}::{volume_id}::{finding}"
cams: dict = st.session_state.get(cam_key, {})
hu = predictor.hu(volume_id)
centre, width = WINDOWS[win]


def _image(k: int, size: int) -> Image.Image:
    grey = window(radiological(hu[k]), centre, width)
    img = overlay(grey, radiological(cams[k])) if k in cams and st.session_state.get("show_cam", True) else grey
    return Image.fromarray(img).resize((size, size), Image.Resampling.BICUBIC)


view, gallery = st.columns([2, 3], gap="large")
with view:
    k = st.slider("Slice", 0, result.n_slices - 1, key=slider_key)
    st.image(_image(k, 448), width="stretch",
             caption=f"Slice {k} · contribution {result.contributions[c, k]:+.3f}"
                     + (" · Grad-CAM" if k in cams and st.session_state.get("show_cam", True) else ""))
with gallery:
    st.markdown("**Top 5 slices for this finding**")
    cols = st.columns(5)
    for col, s in zip(cols, (int(t) for t in top)):
        col.image(_image(s, 224), width="stretch", caption=f"{s} · {result.contributions[c, s]:+.2f}")
        col.button("View", key=f"go::{slider_key}::{s}", width="stretch",
                   on_click=lambda s=s: st.session_state.update({slider_key: s}))
    import torch

    snap = ui.gpu_sampler().latest()
    free = min((g.memory_free_mib for g in snap.gpus), default=0.0) if snap else 0.0
    on_gpu = torch.cuda.is_available() and free >= CAM_GPU_MIB
    where = (f"on the GPU ({free / 1024:.1f} GB free), a few seconds" if on_gpu else
             f"on the CPU, about 20 s: the GPU is busy ({free / 1024:.1f} GB free)" if torch.cuda.is_available()
             else "on the CPU, about 20 s")
    g1, g2 = st.columns([2, 1], vertical_alignment="center")
    if g1.button("Show Grad-CAM on the top slices", icon=":material/blur_on:", disabled=bool(cams),
                 help=f"Re-encodes the 5 slices with the CT encoder to find where inside each slice the model "
                      f"looked. Runs {where}."):
        with st.spinner(f"Re-encoding the top slices {where}…"):
            try:
                try:
                    st.session_state[cam_key] = predictor.heatmaps(volume_id, finding, top,
                                                                   device="cuda" if on_gpu else "cpu")
                except torch.cuda.OutOfMemoryError:  # another job took the memory meanwhile
                    torch.cuda.empty_cache()
                    st.session_state[cam_key] = predictor.heatmaps(volume_id, finding, top, device="cpu")
            except Exception as exc:  # noqa: BLE001 -- shown to the user, the rest of the page still works
                st.error(f"Grad-CAM failed: {exc}")
        st.rerun()
    if cams:
        g2.toggle("Overlay", value=True, key="show_cam")
    st.caption(f"Grad-CAM colours (blue → red) mark the regions of a slice that raised the finding's score. "
               f"It runs {where}.")
