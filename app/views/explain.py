"""Shows what "Explain a volume" wrote: <run dir>/explain/<volume id>/evidence.json and one PNG per finding."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


def _outputs(table: pd.DataFrame) -> tuple[pd.Series, bool]:
    """The model's call per finding (present / uncertain / absent / n/a), and whether it has three states."""
    three = not table["report output"].eq("no clinical report").all()
    out = table["report output"] if three else table["max-F1 call"]
    return out.where(out.isin(["present", "uncertain", "absent"]), "n/a"), three


def buckets(table: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """Finding names by (what the manifest says, what the model says), e.g. ("present", "uncertain")."""
    out, _ = _outputs(table)
    truth = table["label in manifest"]
    return {(t, o): table.loc[(truth == t) & (out == o), "finding"].tolist()
            for t in ("present", "absent") for o in ("present", "uncertain", "absent")}


def _cell(names: list[str]) -> str:
    return f"**{len(names)}**" + (f"<br>{', '.join(n.replace('_', ' ') for n in names)}" if names else "")


def _summary(table: pd.DataFrame, total: int) -> None:
    """How the model's output compares with the manifest labels, for the findings in ``table``."""
    _, three = _outputs(table)
    b = buckets(table)
    truth = table["label in manifest"]
    n_there, n_not = int((truth == "present").sum()), int((truth == "absent").sum())
    missing = int((~truth.isin(["present", "absent"])).sum())

    head = f"**Summary** · {len(table)} finding(s) shown" + (f" of {total}" if len(table) < total else "")
    st.markdown(head + (f" · {missing} without a manifest label (left out below)" if missing else ""))
    st.caption("Each row is what the radiology report (the manifest) says about the finding. Each column is what "
               "the model says. Good answers: **present / present** and **not there / absent**.")
    if three:
        st.markdown(
            "| The report says | Model: **present** (sure it is there) | Model: **uncertain** (a person should look) "
            "| Model: **absent** (sure it is not there) |\n|---|---|---|---|\n"
            f"| **Finding IS there** ({n_there}) | found: {_cell(b['present', 'present'])} "
            f"| not sure: {_cell(b['present', 'uncertain'])} | missed: {_cell(b['present', 'absent'])} |\n"
            f"| **Finding is NOT there** ({n_not}) | false alarm: {_cell(b['absent', 'present'])} "
            f"| not sure: {_cell(b['absent', 'uncertain'])} | ruled out: {_cell(b['absent', 'absent'])} |",
            unsafe_allow_html=True)
        st.caption("**What does uncertain mean?** The model's probability landed between its two cut-offs (see "
                   "*absent if <* and *present if ≥* in the table below): too low to say present, too high to rule "
                   "out. It is a *\"look at this one\"*, not a mistake, and not a false alarm. A finding the report "
                   "says is there but the model calls uncertain would still be pointed out to a reader. "
                   "The manifest labels are machine-extracted from the radiology reports, so they are not a perfect "
                   "reference.")
    else:
        st.markdown(
            "| The report says | Model: **present** | Model: **absent** |\n|---|---|---|\n"
            f"| **Finding IS there** ({n_there}) | found: {_cell(b['present', 'present'])} "
            f"| missed: {_cell(b['present', 'absent'])} |\n"
            f"| **Finding is NOT there** ({n_not}) | false alarm: {_cell(b['absent', 'present'])} "
            f"| ruled out: {_cell(b['absent', 'absent'])} |", unsafe_allow_html=True)


def explain_results(experiment_dir: str | None, volume_id: str | None, labels: list[str] | None = None) -> None:
    """The saved evidence for this run folder and volume (nothing is computed here)."""
    if not experiment_dir or not volume_id:
        return
    folder = Path(experiment_dir) / "explain" / volume_id
    st.subheader("Result")
    report_file = folder / "evidence.json"
    if not report_file.is_file():
        st.info(f"No evidence yet for `{volume_id}` with this run folder. Press **Run**; it appears here when the "
                f"job finishes (saved in `{folder}`).")
        return
    report = json.loads(report_file.read_text(encoding="utf-8"))
    found = report.get("labels", {})
    shown = [l for l in (labels or found) if l in found] or list(found)
    st.caption(f"`{volume_id}` · {report.get('slices', '?')} slices · model `{report.get('run_id', '?')}` · "
               f"files in `{folder}`. Showing the last run for this volume; run again to refresh it.")

    rows = []
    for name in shown:
        e = found[name]
        row = {"finding": name,
               "report output": e.get("clinical_state") or "no clinical report",
               "calibrated p": None if e.get("calibrated_probability") is None else round(e["calibrated_probability"], 3),
               "present if ≥": None if e.get("report_threshold") is None else round(e["report_threshold"], 3),
               "absent if <": None if e.get("ruleout_threshold") is None else round(e["ruleout_threshold"], 3),
               "raw p": round(e["probability"], 3),
               "max-F1 call": "present" if e["predicted_positive"] else "absent",
               "label in manifest": {1: "present", 0: "absent"}.get(e["manifest_label"], "unknown"),
               "top slices": ", ".join(str(s["slice"]) for s in e["top_slices"]),
               "heatmaps": "yes" if e.get("reencode_cosine") else "no"}
        rows.append(row)
    table = pd.DataFrame(rows)
    if table["report output"].eq("no clinical report").all():
        table = table.drop(columns=["calibrated p", "present if ≥", "absent if <"])
    _summary(table, len(found))
    colors = {"present": "color: #1d6fd1", "uncertain": "color: #b8860b", "absent": "color: #6b7280"}
    st.dataframe(table.style.map(lambda v: colors.get(v, ""), subset=["report output"]), hide_index=True,
                 width="stretch")
    st.caption("**report output** is what the clinical report says: *present* above the threshold with 95 % "
               "specificity on validation, *absent* below the one with 90 % sensitivity, *uncertain* in between "
               "(a human looks). *max-F1 call* is the older single threshold, kept for comparison.")

    for name in shown:
        image = folder / f"{name}.png"
        if image.is_file():
            with st.expander(name, expanded=len(shown) <= 3):
                st.image(str(image), width="stretch")
    st.caption("Top: each slice's contribution to the finding's score (red pushes towards present, blue towards "
               "absent). Bottom: the slices that contributed most. This shows what the model used, not a validated "
               "location of the finding.")
