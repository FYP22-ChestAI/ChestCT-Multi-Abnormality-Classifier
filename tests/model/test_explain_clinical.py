"""The report's present / uncertain / absent output for one volume, from a run's saved operating points."""
import json

import numpy as np

from ct_model.explain.clinical import clinical_output


def _run(tmp_path, per_kernel=None):
    d = tmp_path / "clinical" / "ctrate__test"
    d.mkdir(parents=True)
    ident = {"slope": 1.0, "intercept": 0.0}
    (d / "operating_points.json").write_text(json.dumps({
        "calibration": {"method": "platt", "global": {n: ident for n in "abcd"}, "per_kernel": per_kernel or {}},
        "thresholds": {"report": {"a": 0.8, "b": 0.8, "c": 0.8, "d": None}, "ruleout": {"a": 0.2, "b": 0.2, "c": 0.2, "d": None}},
    }))
    return tmp_path


def test_three_states_and_unscorable_label(tmp_path):
    out = clinical_output(_run(tmp_path), list("abcd"), np.array([0.9, 0.5, 0.1, 0.5]))
    assert out.states == ["present", "uncertain", "absent", "n/a"]
    np.testing.assert_allclose(out.calibrated, [0.9, 0.5, 0.1, 0.5], atol=1e-6)  # identity calibration


def test_calibration_moves_the_state_and_missing_report_is_none(tmp_path):
    run = _run(tmp_path)
    f = next(run.glob("clinical/*/operating_points.json"))
    ops = json.loads(f.read_text())
    ops["calibration"]["global"]["b"] = {"slope": 1.0, "intercept": 3.0}  # raises b's probability
    f.write_text(json.dumps(ops))
    assert clinical_output(run, list("abcd"), np.array([0.5] * 4)).states[1] == "present"
    assert clinical_output(tmp_path / "nothing", list("abcd"), np.array([0.5] * 4)) is None
