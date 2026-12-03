"""The phase gate before slice selection (docs/model/architecture.md, "Gate before slice selection").

Compares each seed-ensemble clinical report with the phase-1 baseline's. It reads only the files the report
already saved in ``<config>/ensemble/clinical/<source>__<run>__<split>/``:
``predictions_val.csv`` (VAL, chooses thresholds), ``predictions.csv`` (the scored split) and ``scorecard.json``.

Rules (all must pass):
* **false labels per scan at matched sensitivity** <= the baseline's. At a fixed specificity target, false labels
  per scan are set by the threshold, not by the model: sum over labels of (1 - spec) x (1 - prevalence). So one
  specificity rule cannot compare two models fairly. Instead the VAL specificity target is swept, giving each
  model's (macro sensitivity, false labels per scan) curve on the scored split. That curve is read at the
  baseline's sensitivity under the report rule. Thresholds always come from VAL.
* **hard contradictions** (sharp / soft pairs with "present" on one kernel and "absent" on the other) on at most
  **half** the baseline's share of pairs;
* **|soft - sharp| sensitivity** at the report rule <= 0.05;
* **more labels supported** than the baseline.

The raw paired-flip rate (any decision change between kernels, including moves across the threshold of
borderline cases) is reported alongside, but does not gate: it moves with the threshold (see the curve).

Thresholds are chosen on the averaged raw probabilities. Platt calibration is monotone per label, so the
decisions equal the report's (it gives the same false labels and flips as scorecard.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .operating import threshold_at_specificity

SPEC_GRID = tuple(np.round(np.arange(0.90, 0.9951, 0.0025), 4))
MAX_KERNEL_GAP = 0.05


def _labels(frame: pd.DataFrame) -> list[str]:
    return [c[len("prob_"):] for c in frame.columns if c.startswith("prob_")]


def _yp(frame: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return (frame[[f"true_{n}" for n in names]].to_numpy(dtype=float),
            frame[[f"prob_{n}" for n in names]].to_numpy(dtype=float))


def decisions_at_specificity(val: pd.DataFrame, scored: pd.DataFrame, specificity: float,
                             names: list[str] | None = None) -> np.ndarray:
    """(N_scored, C) bool: positive where p >= the label's VAL threshold at this specificity."""
    names = names or _labels(val)
    yv, pv = _yp(val, names)
    _, ps = _yp(scored, names)
    out = np.zeros(ps.shape, dtype=bool)
    for c in range(len(names)):
        known = ~np.isnan(yv[:, c])
        t = threshold_at_specificity(yv[known, c], pv[known, c], specificity)
        out[:, c] = ps[:, c] >= t if np.isfinite(t) else False
    return out


def operating_summary(scored: pd.DataFrame, pred: np.ndarray, names: list[str]) -> dict:
    """False labels / missed findings per scan and macro sensitivity of these decisions."""
    y, _ = _yp(scored, names)
    known = ~np.isnan(y)
    yb = np.nan_to_num(y)
    sens = [pred[known[:, c] & (yb[:, c] == 1), c].mean() if (known[:, c] & (yb[:, c] == 1)).any() else np.nan
            for c in range(len(names))]
    return {"fp_per_scan": float((pred & (yb == 0) & known).sum(1).mean()),
            "fn_per_scan": float((~pred & (yb == 1) & known).sum(1).mean()),
            "macro_sens": float(np.nanmean(sens))}


def fp_curve(folder: str | Path, specs=SPEC_GRID) -> pd.DataFrame:
    """One row per VAL specificity target: macro sensitivity and false labels per scan on the scored split."""
    folder = Path(folder)
    val, scored = pd.read_csv(folder / "predictions_val.csv"), pd.read_csv(folder / "predictions.csv")
    names = _labels(val)
    rows = [{"spec_target": float(s), **operating_summary(scored, decisions_at_specificity(val, scored, s, names), names)}
            for s in specs]
    return pd.DataFrame(rows)


def at_sensitivity(curve: pd.DataFrame, sensitivity: float, column: str = "fp_per_scan",
                   bound_below: bool = False) -> float:
    """``column`` interpolated at this macro sensitivity; NaN outside the curve's range. With ``bound_below``, a
    sensitivity BELOW the curve (the model is more sensitive even at its strictest threshold) returns the value
    at the curve's least sensitive point: an upper bound for false labels, which only fall as sensitivity falls."""
    c = curve.sort_values("macro_sens")
    if sensitivity < c.macro_sens.min() - 1e-9:
        return float(c[column].iloc[0]) if bound_below else float("nan")
    if sensitivity > c.macro_sens.max() + 1e-9:
        return float("nan")
    return float(np.interp(sensitivity, c.macro_sens, c[column]))


def phase_gate(ensembles: pd.DataFrame, baseline_hash8: str, report_specificity: float = 0.95,
               specs=SPEC_GRID) -> pd.DataFrame:
    """One row per ensemble report (rows of ``load_results().clinical`` with ``ensemble`` True): every rule's value
    and pass / fail against the baseline. ``report_specificity`` must be on ``specs``' grid or is added to it."""
    specs = tuple(sorted(set(specs) | {round(report_specificity, 4)}))
    base = ensembles[ensembles.hash8 == baseline_hash8]
    if base.empty:
        raise ValueError(f"baseline {baseline_hash8} has no ensemble report")
    b = base.iloc[0]
    b_curve = fp_curve(b.dir, specs)
    b_point = b_curve[np.isclose(b_curve.spec_target, report_specificity)].iloc[0]
    rows = []
    for _, r in ensembles.iterrows():
        curve = b_curve if r.hash8 == baseline_hash8 else fp_curve(r.dir, specs)
        fp_matched = at_sensitivity(curve, b_point.macro_sens, bound_below=True)
        sens_at_fp = float(np.interp(b_point.fp_per_scan, *curve.sort_values("fp_per_scan")[["fp_per_scan", "macro_sens"]].T.to_numpy()))
        gap = r.get("report_macro_sens[soft]", np.nan) - r.get("report_macro_sens[sharp]", np.nan)
        hard, b_hard = r.get("paired_scans_with_hard_contradiction", np.nan), b.get("paired_scans_with_hard_contradiction", np.nan)
        rows.append({
            "config": r.get("config", r.hash8),
            "FP/scan at matched sens <= baseline": bool(fp_matched <= b_point.fp_per_scan + 1e-9),
            "hard contradictions <= half of baseline": bool(hard <= b_hard / 2),
            "|soft - sharp| sens <= 0.05": bool(abs(gap) <= MAX_KERNEL_GAP),
            "more labels supported": bool(r.labels_supported > b.labels_supported),
            "FP/scan at matched sens": round(fp_matched, 3),
            "sens at baseline FP/scan": round(sens_at_fp, 3),
            "hard contradictions": round(hard, 3),
            "soft - sharp sens": round(gap, 3),
            "supported": int(r.labels_supported),
            "FP/scan (report rule)": round(r.report_fp_per_scan, 3),
            "paired flip (info)": round(r.paired_scans_with_flip, 3),
        })
    out = pd.DataFrame(rows).set_index("config")
    rules = [c for c in out.columns if out[c].dtype == bool]
    out.insert(len(rules), "PASS", out[rules].all(axis=1))
    out.attrs["baseline"] = {"hash8": baseline_hash8, "macro_sens": float(b_point.macro_sens),
                             "fp_per_scan": float(b_point.fp_per_scan)}
    return out


def scorecard_matches(folder: str | Path, report_specificity: float = 0.95) -> bool:
    """Self-check: the decisions here reproduce the report's false labels per scan (scorecard.json)."""
    folder = Path(folder)
    card = json.loads((folder / "scorecard.json").read_text())["headline"]
    point = fp_curve(folder, (report_specificity,)).iloc[0]
    return bool(abs(point.fp_per_scan - card["report_fp_per_scan"]) < 1e-6)
