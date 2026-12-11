"""The report's three-state output (present / uncertain / absent) for one volume's probabilities.

A run that went through the clinical evaluation keeps its val-chosen calibration and thresholds in
``<run>/clinical/<eval>/operating_points.json`` (ct_model.clinical). Applying them here gives exactly what
the clinical report says for that volume, instead of the single max-F1 cut-off of ``thresholds.json``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..clinical.operating import ABSENT, PRESENT, UNCERTAIN, logit, sigmoid

STATE_NAMES = {ABSENT: "absent", UNCERTAIN: "uncertain", PRESENT: "present"}


@dataclass
class ClinicalOutput:
    source: Path
    calibrated: np.ndarray   # (C,) Platt/temperature-calibrated probabilities
    report: np.ndarray       # (C,) >= this -> present (NaN: label not scorable on val)
    ruleout: np.ndarray      # (C,) <  this -> absent
    states: list[str]        # (C,) "present" / "uncertain" / "absent" / "n/a"
    kernel_calibration: bool  # the run also fitted per-kernel calibrations, which are not applied here


def find_operating_points(run_dir: str | Path) -> Path | None:
    """The newest ``operating_points.json`` under ``<run>/clinical/`` (they are all chosen on the same val)."""
    files = sorted(Path(run_dir).glob("clinical/*/operating_points.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def clinical_output(run_dir: str | Path, label_names: list[str], probs: np.ndarray) -> ClinicalOutput | None:
    """None when the run has no clinical report yet (run Clinical report on it first)."""
    path = find_operating_points(run_dir)
    if path is None:
        return None
    ops = json.loads(path.read_text(encoding="utf-8"))
    cal = ops["calibration"]["global"]
    z = logit(np.asarray(probs, dtype=np.float64))
    slope = np.array([cal[n]["slope"] for n in label_names])
    intercept = np.array([cal[n]["intercept"] for n in label_names])
    p_cal = sigmoid(z * slope + intercept)
    nan = lambda v: float("nan") if v is None else float(v)  # noqa: E731
    report = np.array([nan(ops["thresholds"]["report"][n]) for n in label_names])
    ruleout = np.array([nan(ops["thresholds"]["ruleout"][n]) for n in label_names])
    states = []
    for p, hi, lo in zip(p_cal, report, ruleout):
        if np.isnan(hi) or np.isnan(lo):
            states.append("n/a")
        else:
            states.append(STATE_NAMES[PRESENT if p >= hi else ABSENT if p < lo else UNCERTAIN])
    return ClinicalOutput(path, p_cal, report, ruleout, states, bool(ops["calibration"].get("per_kernel")))
