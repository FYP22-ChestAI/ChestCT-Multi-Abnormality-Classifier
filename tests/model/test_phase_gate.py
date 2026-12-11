"""The phase gate before slice selection: false labels at matched sensitivity, contradictions, kernel gap."""
import json

import numpy as np
import pandas as pd
import pytest

from ct_model.clinical.phase_gate import (
    at_sensitivity, decisions_at_specificity, fp_curve, operating_summary, phase_gate, scorecard_matches,
)

NAMES = ["nodule", "effusion", "emphysema"]


def _frame(n, seed, sep, split):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, len(NAMES))) < 0.25).astype(float)
    y[0, 0] = np.nan                                   # an unknown label is ignored
    z = rng.normal(size=y.shape) + sep * np.nan_to_num(y) - 1.0
    frame = pd.DataFrame({"volume_id": [f"{split}_{i}" for i in range(n)], "split": split})
    for c, name in enumerate(NAMES):
        frame[f"prob_{name}"] = 1 / (1 + np.exp(-z[:, c]))
        frame[f"true_{name}"] = y[:, c]
    return frame


def _report(folder, sep, seed):
    folder.mkdir(parents=True)
    val, test = _frame(800, seed, sep, "val"), _frame(1200, seed + 1, sep, "test")
    val.to_csv(folder / "predictions_val.csv", index=False)
    test.to_csv(folder / "predictions.csv", index=False)
    point = operating_summary(test, decisions_at_specificity(val, test, 0.95), NAMES)
    (folder / "scorecard.json").write_text(json.dumps({"headline": {"report_fp_per_scan": point["fp_per_scan"]}}))
    return folder


def test_val_thresholds_hold_specificity_and_reproduce_the_scorecard(tmp_path):
    folder = _report(tmp_path / "a", sep=2.0, seed=0)
    val = pd.read_csv(folder / "predictions_val.csv")
    pred = decisions_at_specificity(val, val, 0.95)
    for c, name in enumerate(NAMES):
        neg = val[f"true_{name}"] == 0
        assert (~pred[neg.to_numpy(), c]).mean() >= 0.95
    assert scorecard_matches(folder)


def test_curve_is_monotone_and_interpolates():
    curve = pd.DataFrame({"spec_target": [0.9, 0.95, 0.99], "macro_sens": [0.6, 0.4, 0.2],
                          "fp_per_scan": [1.2, 0.6, 0.1]})
    assert at_sensitivity(curve, 0.5) == pytest.approx(0.9)
    assert np.isnan(at_sensitivity(curve, 0.9))      # outside the curve: no extrapolation
    assert np.isnan(at_sensitivity(curve, 0.1))
    assert at_sensitivity(curve, 0.1, bound_below=True) == pytest.approx(0.1)   # strictest point: an upper bound


def test_better_model_has_fewer_false_labels_at_matched_sensitivity(tmp_path):
    weak, strong = _report(tmp_path / "weak", 1.5, 0), _report(tmp_path / "strong", 2.0, 10)   # overlapping curves
    cw, cs = fp_curve(weak), fp_curve(strong)
    assert cw.fp_per_scan.is_monotonic_decreasing and cs.fp_per_scan.is_monotonic_decreasing
    sens = cw[np.isclose(cw.spec_target, 0.95)].macro_sens.iloc[0]
    assert at_sensitivity(cs, sens) < cw[np.isclose(cw.spec_target, 0.95)].fp_per_scan.iloc[0]


def test_phase_gate_rules(tmp_path):
    weak, strong = _report(tmp_path / "weak", 1.0, 0), _report(tmp_path / "strong", 2.5, 10)
    ens = pd.DataFrame([
        {"hash8": "base0000", "dir": str(weak), "labels_supported": 0, "report_fp_per_scan": 0.6,
         "paired_scans_with_flip": 0.48, "paired_scans_with_hard_contradiction": 0.064,
         "report_macro_sens[sharp]": 0.37, "report_macro_sens[soft]": 0.27},
        {"hash8": "good0000", "dir": str(strong), "labels_supported": 2, "report_fp_per_scan": 0.8,
         "paired_scans_with_flip": 0.33, "paired_scans_with_hard_contradiction": 0.018,
         "report_macro_sens[sharp]": 0.42, "report_macro_sens[soft]": 0.42},
        {"hash8": "kern0000", "dir": str(strong), "labels_supported": 2, "report_fp_per_scan": 0.8,
         "paired_scans_with_flip": 0.33, "paired_scans_with_hard_contradiction": 0.040,
         "report_macro_sens[sharp]": 0.42, "report_macro_sens[soft]": 0.30},
    ])
    gate = phase_gate(ens, "base0000")
    assert not gate.loc["base0000", "PASS"]                       # the baseline never beats itself
    assert gate.loc["good0000", "PASS"]
    row = gate.loc["kern0000"]
    assert row["FP/scan at matched sens <= baseline"]
    assert not row["hard contradictions <= half of baseline"]     # 0.040 > 0.064 / 2
    assert not row["|soft - sharp| sens <= 0.05"]
    assert not row["PASS"]
    assert gate.attrs["baseline"]["hash8"] == "base0000"


def test_missing_baseline_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no ensemble report"):
        phase_gate(pd.DataFrame({"hash8": ["x"], "dir": [str(tmp_path)]}), "base0000")
