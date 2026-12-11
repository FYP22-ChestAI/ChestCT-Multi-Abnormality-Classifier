"""The Streamlit demo app (app/): model names, outcome logic, image orientation, charts, and -- when the
trained models and embeddings are on this machine -- that a live prediction reproduces the clinical report
and that every page renders without an exception."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from app import charts  # noqa: E402
from app import names  # noqa: E402
from app.scan import outcome, radiological, readable, window  # noqa: E402

BEST = REPO / "outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa"


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(REPO)  # outputs and data paths are relative to the repo root


def test_model_names_follow_one_convention():
    # phase · slices · aggregator · training scans [· what else differs] [★]
    assert names.model_name("p5x_qmil_tf_q4", True, 12775) == "P5 · LASS · QMIL · 12.8k ★"
    assert names.model_name("p5x_p2", False, 12775) == "P5 · Full · ABMIL · 12.8k"
    assert names.model_name("abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2", False, 6826, "loss=BCE") == \
        "P2 · Full · ABMIL · 6.8k"
    assert names.model_name("abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2", False, 6826, "loss=ASL") == \
        "P2 · Full · ABMIL · 6.8k · ASL loss"
    assert names.model_name("meanpool_dale2s", False, 5827) == "P1 · Full · Mean-pool · 5.8k · frozen encoder, sharp only"
    assert names.model_name("p7_something_new", False, 100) == "P7 · Full · p7_something_new · 0.1k"
    assert names.parts("P5 · LASS · QMIL · 12.8k ★") == {"phase": "P5", "slices": "LASS", "aggregator": "QMIL"}
    # labels written by the Phase-5 scripts map onto the same names, pairs included
    assert names.display("LASS + Query MIL (CLS) ★ primary") == "P5 · LASS · QMIL · 12.8k ★"
    assert names.display("Full slices + ABMIL (CLS+mean+max)") == "P5 · Full · CMM-ABMIL · 12.8k"
    assert names.display("Phase-5 LASS (12.8k, 4-head ensemble) vs Phase 2 (6.8k train, all slices)") == \
        "P5 · LASS · 4-head ensemble · 12.8k vs P2 · Full · ABMIL · 6.8k"
    assert names.display("something else") == "something else"
    assert readable("pulmonary_fibrotic_sequela") == "Pulmonary fibrotic sequela"


def test_outcome_compares_the_model_call_with_the_report_label():
    assert outcome("present", "present") == "found"
    assert outcome("present", "absent") == "false alarm"
    assert outcome("absent", "present") == "missed"
    assert outcome("absent", "absent") == "ruled out"
    assert outcome("uncertain", "present") == outcome("uncertain", "absent") == "review"
    assert outcome("present", "unknown") == outcome("n/a", "present") == "no label"


def test_slices_are_shown_in_radiological_view_and_windowed():
    a = np.arange(6).reshape(2, 3)  # cache: row 0 posterior, column 0 the patient's left
    assert radiological(a).tolist() == [[5, 4, 3], [2, 1, 0]]
    grey = window(np.array([[-2000, -600, 2000]]), center=-600, width=1500)
    assert grey.dtype == np.uint8 and grey.tolist() == [[0, 127, 255]]


def test_charts_build():
    stats = pd.DataFrame({"model": ["a", "b"], "mean": [0.80, 0.82], "std": [0.01, np.nan], "seeds": [5, 1]})
    bars = charts.metric_bars(stats, "macro_auroc", "AUROC").to_dict()
    assert bars["layer"][0]["encoding"]["y"]["sort"] == ["b", "a"]  # best first

    pivot = pd.DataFrame({"base": [0.70, 0.90, 0.80], "final": [0.95, 0.92, 0.78]}, index=["x", "y", "z"])
    layers = charts.per_finding_chart(pivot, "auroc").to_dict()["layer"]
    assert len(layers) == 3 and layers[-1]["encoding"]["y"]["sort"] == ["y", "x", "z"]  # gate line, bar, dots
    assert len(charts.per_finding_chart(pivot, "f1").to_dict()["layer"]) == 2  # the gate is for AUROC only
    assert charts.per_finding_chart(pivot, "auroc", "base").to_dict()["layer"][-1]["encoding"]["y"]["sort"] == \
        ["y", "z", "x"]
    charts.finding_heatmap(pivot, "auroc").to_dict()

    kernels = pd.DataFrame({"model": ["a", "a"], "kernel": ["sharp", "soft"], "macro_auroc": [0.83, 0.82]})
    charts.kernel_dumbbell(kernels, "macro_auroc", "AUROC").to_dict()
    charts.trade_off(pd.DataFrame({"model": ["a"], "fp": [0.8], "sens": [0.4]})).to_dict()
    charts.curves(pd.DataFrame({"model": ["a", "a"], "epoch": [1, 2], "val_loss": [0.5, 0.4]}), "val_loss").to_dict()

    table = pd.DataFrame({"label": ["A", "B"], "model": ["present", "uncertain"], "probability": [0.9, 0.3],
                          "absent below": [0.1, 0.2], "present from": [0.5, 0.6], "report": ["present", "absent"],
                          "outcome": ["found", "review"]})
    assert len(charts.prediction_chart(table).to_dict()["layer"]) == 3  # uncertain band, bars, report ring
    charts.contribution_chart(np.array([0.1, -0.2, 0.3]), selected=2, top=[2, 0]).to_dict()


def test_gpu_readings_are_parsed():
    from app.gpu import parse_gpus, read

    rows = [["0", "GPU-1", "RTX", "99", "7858", "16376", "69", "248.79", "285.00"],
            ["1", "GPU-2", "RTX", "[N/A]", "0", "16376", "[N/A]", "[N/A]", "[N/A]"]]
    a, b = parse_gpus(rows)
    assert a.utilization == 99 and round(a.memory_free_mib) == 8518 and round(a.memory_percent) == 48
    assert b.utilization is None and b.temperature is None and b.memory_percent == 0
    snap = read()  # None without nvidia-smi; otherwise one entry per GPU
    assert snap is None or all(g.memory_total_mib > 0 for g in snap.gpus)
    charts.gpu_history(pd.DataFrame({"time": pd.to_datetime(["2026-12-03 10:00:00", "2026-12-03 10:00:02"]),
                                     "series": ["GPU busy", "Memory used"], "value": [99, 48]})).to_dict()


needs_models = pytest.mark.skipif(not (BEST / "ensemble").is_dir() or not (REPO / "data/embeddings").is_dir(),
                                  reason="needs the trained models and slice embeddings (run on the server)")


@needs_models
def test_models_are_listed_best_first_with_unique_names():
    from app.catalog import list_models
    from ct_model.training.results import load_results

    models = list_models(load_results("outputs/experiments"))
    assert models and len({m.label for m in models}) == len(models)
    tested = [m.score for m in models if m.score is not None]
    assert tested == sorted(tested, reverse=True)
    # the Phase-2 reference (seed-ensemble test AUROC, the one the progress reports quote); later runs on more
    # training data (Phase 5) may rank above it
    ref = next(m for m in models if m.hash8 == "0b5dffaa")
    assert round(ref.ensemble_auroc, 4) == 0.8289
    assert ref.label == "P2 · Full · ABMIL · 6.8k" and not ref.lass


@needs_models
def test_the_app_lists_the_lass_models_next_to_the_full_slice_ones():
    from app import ui

    by_label = {m.label: m for m in ui.models()}
    for label, auroc in [("P5 · LASS · QMIL · 12.8k ★", 0.8314), ("P5 · Full · QMIL · 12.8k", 0.8348),
                         ("P5 · Full · ABMIL · 12.8k", 0.8317), ("P3 · LASS · ABMIL · 6.8k", 0.8256)]:
        m = by_label[label]
        assert round(m.ensemble_auroc, 4) == auroc and m.lass == ("LASS" in label)
    # the Phase-3 search runs stay on the Slice selection page; only the named LASS models are listed
    assert not any(m.name.startswith("p3_") and m.name not in names.LASS_RUNS for m in by_label.values())


@needs_models
def test_phase_results_and_dataset_match_the_reports():
    from app.dataset import table
    from app.phase3 import find_report, load, targets_table
    from ct_model.explain.volume import open_explainer

    p3 = load(find_report())
    pick = p3.row(p3.pick)
    assert round(pick["auroc"], 4) == 0.8256 and round(pick["flops"], 1) == 10.0
    assert targets_table(p3).iloc[-1].tolist()[2:] == ["4 of 7", "4 of 7"]

    data = table(open_explainer(sorted(BEST.glob("seed*"))[0], device="cpu"))
    assert data["split"].value_counts().to_dict() == {"train": 6826, "test": 3037, "val": 1411}
    assert data.groupby("split")["patient_id"].nunique().to_dict() == {"test": 1304, "train": 4799, "val": 1000}
    assert len(data.attrs["findings"]) == 18


@needs_models
def test_a_live_ensemble_prediction_reproduces_the_clinical_report():
    from app.scan import Predictor

    saved = pd.read_csv(next((BEST / "ensemble" / "clinical").glob("*/predictions_clinical.csv"))).set_index("volume_id")
    predictor = Predictor(sorted(BEST.glob("seed*")), BEST / "ensemble", device="cpu")
    for vid in saved.index[[0, 1000]]:
        result = predictor.predict(vid)
        row = saved.loc[vid]
        np.testing.assert_allclose(result.probability, [row[f"cal_{n}"] for n in result.findings], atol=1e-5)
        assert result.states == [row[f"state_{n}"] for n in result.findings]
        assert result.contributions.shape == (len(result.findings), result.n_slices)


@needs_models
@pytest.mark.parametrize("page", [None, "views/dataset.py", "views/compare.py", "views/selection.py",
                                  "views/criteria.py", "views/predict.py", "views/gpu.py"])
def test_every_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO / "app" / "main.py"), default_timeout=300)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
