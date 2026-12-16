"""Shared Streamlit pieces: cached loading of the results and models, and small display helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from app import names
from app.catalog import ROOT, Model, ensemble_reports, list_models
from app.charts import STATE_COLOURS
from ct_model.training.results import Results, load_results


# the LASS models live with the slice-selection runs; only those named in app/names.py are listed (not the Phase-3 search)
LASS_ROOT = Path("outputs/selection/runs")


def _stamp(*roots: Path) -> float:
    """Changes whenever a run finishes or is evaluated, so the cached results refresh by themselves."""
    files = [p for root in roots for p in list(root.glob("*.csv")) + list(root.glob("*/*/ensemble/clinical/*/scorecard.json"))]
    return max((p.stat().st_mtime for p in files), default=0.0)


# Experiments that are controls, not models: p4_p2_more_seeds is the Phase-2 recipe with seeds 5-9 (Phase 4's
# seed-matched control). It shares Phase 2's config hash, so it must not be merged into the Phase-2 model.
CONTROL_RUNS = {"p4_p2_more_seeds"}


@st.cache_data(show_spinner="Reading results…")
def _results(root: str, stamp: float, lass_root: str | None = None) -> Results:
    """The experiments under ``root`` plus the listed LASS models under ``lass_root``, as one set of tables."""
    import dataclasses

    res = load_results(root)
    lass = load_results(lass_root) if lass_root and Path(lass_root).is_dir() else None
    if lass is not None:
        keep = set(lass.runs.loc[lass.runs["name"].isin(names.LASS_RUNS), "config_hash"])
    for f in dataclasses.fields(res):
        frame = getattr(res, f.name)
        if not isinstance(frame, pd.DataFrame):
            continue
        if lass is not None:
            extra = getattr(lass, f.name)
            if isinstance(extra, pd.DataFrame) and not extra.empty:
                extra = extra[extra["config_hash"].isin(keep)] if "config_hash" in extra else \
                    extra[extra.index.isin(keep)]
                frame = pd.concat([frame, extra]) if not frame.empty else extra
                frame = frame.reset_index(drop=True) if "config_hash" in frame else frame
        if "name" in frame.columns:
            frame = frame[~frame["name"].isin(CONTROL_RUNS)].reset_index(drop=True)
        setattr(res, f.name, frame)
    return res


def results() -> Results | None:
    """Every finished experiment, or None (with a message) when there is nothing to show."""
    try:
        return _results(str(ROOT), _stamp(ROOT, LASS_ROOT), str(LASS_ROOT))
    except FileNotFoundError as exc:
        st.info(f"No trained models found yet. {exc}")
        return None


def models() -> list[Model]:
    r = results()
    return list_models(r) if r is not None else []


@st.cache_resource(show_spinner="Loading the model…", max_entries=3)
def predictor(seed_dirs: tuple[str, ...], ensemble_dir: str):
    """Kept on the CPU (a prediction takes ~30 ms there): the GPU is shared with training jobs, and the app
    runs all the time, so it holds no GPU memory. Grad-CAM borrows the GPU for a few seconds when it is free."""
    from app.scan import Predictor

    return Predictor([Path(d) for d in seed_dirs], Path(ensemble_dir), device="cpu")


@st.cache_data(show_spinner=False, max_entries=4)
def _per_label(report_dir: str, stamp: float) -> pd.DataFrame:
    frame = pd.read_csv(Path(report_dir) / "per_label.csv")
    return frame[frame["group_by"] == "all"].drop(columns=["group_by", "group"])


def ensemble_per_label(model: Model) -> pd.DataFrame:
    """Per finding, the seed ensemble's test metrics (AUROC with CI, AUPRC, sensitivity, ...), or empty."""
    if model.report_dir is None or not (model.report_dir / "per_label.csv").is_file():
        return pd.DataFrame()
    return _per_label(str(model.report_dir), (model.report_dir / "per_label.csv").stat().st_mtime)


def clinical_gate(model: Model) -> pd.DataFrame:
    """The per-finding clinical gate of the model's seed ensemble on test (gate.csv), or empty."""
    path = model.report_dir / "gate.csv" if model.report_dir else None
    return pd.read_csv(path) if path and path.is_file() else pd.DataFrame()


def gate_rules() -> dict:
    """The per-finding clinical gate thresholds (configs/model/clinical.yaml)."""
    try:
        return yaml.safe_load(Path("configs/model/clinical.yaml").read_text())["gate"]
    except (OSError, KeyError, TypeError):
        return {}


@st.cache_data(show_spinner="Checking every model against the Phase-1 baseline…")
def _phase_gate(stamp: float, baseline: str) -> pd.DataFrame | None:
    from ct_model.clinical.phase_gate import phase_gate

    r = results()
    ens = ensemble_reports(r).reset_index() if r is not None else pd.DataFrame()
    if ens.empty or baseline not in set(ens["hash8"]):
        return None
    ens = ens[ens["dir"].map(lambda d: (Path(d) / "predictions_val.csv").is_file())]
    ens["config"] = ens["hash8"]
    return phase_gate(ens, baseline)


def phase_gate(baseline: str) -> pd.DataFrame | None:
    """The Phase-2 gate (``ct_model.clinical.phase_gate``) of every seed ensemble against ``baseline``."""
    return _phase_gate(_stamp(ROOT), baseline)


@st.cache_data(show_spinner="Reading the Phase-3 results…")
def _phase3(path: str, stamp: float):
    from app.phase3 import load

    return load(Path(path))


def phase3():
    """The newest Phase-3 slice-selection results (app.phase3), or None."""
    from app.phase3 import find_report

    path = find_report()
    return _phase3(str(path), path.stat().st_mtime) if path else None


@st.cache_data(show_spinner="Reading the Phase-4 results…")
def _phase4(path: str, stamp: float) -> dict:
    import json

    return json.loads(Path(path).read_text())


def phase4() -> dict | None:
    """The Phase-4 error-analysis numbers (outputs/reports/phase4/data.json, the report's own data), or None."""
    path = Path("outputs/reports/phase4/data.json")
    return _phase4(str(path), path.stat().st_mtime) if path.is_file() else None


def phase5() -> dict | None:
    """The Phase-5 numbers (outputs/phase5/app_data.json, from scripts/phase5/make_app_data.py), or None."""
    path = Path("outputs/phase5/app_data.json")
    return _phase4(str(path), path.stat().st_mtime) if path.is_file() else None


def rad_chestct() -> dict | None:
    """The RAD-ChestCT numbers (outputs/rad_chestct/app_data.json, from scripts/rad_chestct/make_app_data.py), or None."""
    path = Path("outputs/rad_chestct/app_data.json")
    return _phase4(str(path), path.stat().st_mtime) if path.is_file() else None


@dataclass(frozen=True)
class Phase5Model:
    """A Phase-5 LASS model (outputs/phase5/model*/model.json, from scripts/phase5/step6_model.py): the primary model
    (LASS + query MIL, 5 seeds) or the 4-aggregator ensemble (20 runs); one calibration and set of thresholds each."""
    label: str
    seeds: tuple[Path, ...]
    ensemble_dir: Path
    headline: dict
    config_hash: str = "phase5-lass"
    fixed_ensemble: bool = True   # the calibration and thresholds belong to the whole seed ensemble

    @property
    def hash8(self) -> str:
        return self.config_hash


PHASE5_MODELS = {  # model folder -> how it is listed (the primary first)
    "outputs/phase5/model_primary": ("P5 · LASS · QMIL · 12.8k ★", "phase5-primary"),
    "outputs/phase5/model": ("P5 · LASS · 4-head ensemble · 12.8k", "phase5-ensemble"),
}


def phase5_models() -> list[Phase5Model]:
    """The Phase-5 LASS models whose model.json, checkpoints and clinical report are all on this machine, primary first."""
    import json

    out = []
    for folder, (label, tag) in PHASE5_MODELS.items():
        path = Path(folder) / "model.json"
        if not path.is_file():
            continue
        m = json.loads(path.read_text())
        seeds = tuple(Path(d) for runs in m["members"].values() for d in runs)
        if all((d / "checkpoints" / "best.pt").is_file() for d in seeds) and Path(m["clinical_dir"]).is_dir():
            out.append(Phase5Model(label=label, seeds=seeds, ensemble_dir=Path(m["ensemble_dir"]), headline=m["headline"],
                                   config_hash=tag))
    return out


@st.cache_data(show_spinner="Reading the dataset…")
def _dataset(seed_dir: str) -> tuple[pd.DataFrame, list[str], str]:
    from app.dataset import table
    from ct_model.explain.volume import open_explainer

    frame = table(open_explainer(seed_dir, device="cpu"))
    return frame, list(frame.attrs["findings"]), frame.attrs["run"]


def dataset() -> tuple[pd.DataFrame, list[str], str] | None:
    """(scans, findings, data run name) of the best model's data run, or None without a trained model."""
    usable = [m for m in models() if m.seeds and (m.seeds[0] / "checkpoints" / "best.pt").is_file()]
    if not usable:
        return None
    return _dataset(str(usable[0].seeds[0]))


def check(passed) -> str:
    """✓ / ✗ / – for a rule that passed, failed or could not be computed."""
    if passed is None or (isinstance(passed, float) and pd.isna(passed)):
        return "–"
    return "✓" if bool(passed) else "✗"


def colour_checks(value) -> str:
    """Table style: green ✓, red ✗."""
    text = str(value)
    return ("color: #15803d; font-weight: 600" if "✓" in text else
            "color: #b91c1c; font-weight: 600" if "✗" in text else "")


@st.cache_resource
def gpu_sampler():
    """One background reader of nvidia-smi for the whole app, shared by every viewer."""
    from app.gpu import Sampler

    return Sampler()


@st.cache_data(show_spinner="Listing scans…", max_entries=8)
def volumes(seed_dirs: tuple[str, ...], ensemble_dir: str, split: str):
    return predictor(seed_dirs, ensemble_dir).volumes(split)


def badge(state: str, text: str | None = None) -> str:
    """A coloured pill (HTML) for a model output: present / uncertain / absent."""
    colour = STATE_COLOURS.get(state, "#94a3b8")
    return (f"<span style='background:{colour}1f;color:{colour};border:1px solid {colour}55;border-radius:999px;"
            f"padding:1px 10px;font-size:0.85em;font-weight:600;white-space:nowrap'>{text or state}</span>")


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.caption(subtitle)


CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1400px;}
  [data-testid="stMetricValue"] {font-size: 1.7rem;}
  [data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
  .finding-list {line-height: 2.0;}
</style>
"""
