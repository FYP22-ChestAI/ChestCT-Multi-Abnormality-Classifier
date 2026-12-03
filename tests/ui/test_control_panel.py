"""The Streamlit control panel's logic (app/): no Streamlit needed -- argument reading, the command it
builds, the config defaults it shows, and that every script is registered."""
import argparse
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from app.argspec import APPEND, FLAG, LIST, VALUE, arg_specs, command_args, missing_required  # noqa: E402
from app.commands import script_info  # noqa: E402
from app.registry import PHASES, SCRIPTS  # noqa: E402


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(REPO)  # configs are read relative to the repo root, as the scripts do


def test_every_script_is_registered_once_and_has_a_build_parser():
    registered = [s.script for s in SCRIPTS]
    on_disk = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "scripts").glob("*/*.py"))
    assert sorted(registered) == on_disk, "add new scripts to app/registry.py"
    assert len({s.key for s in SCRIPTS}) == len(SCRIPTS)
    for spec in SCRIPTS:
        assert spec.phase in PHASES
        dests = {a.dest for a in script_info(spec.script)[1]}
        assert set(spec.essential) <= dests, f"{spec.key}: essential names an unknown field"
        assert set(spec.choices) <= dests, f"{spec.key}: choices names an unknown field"


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--splits", nargs="+", choices=["train", "val", "test"])
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--note")
    return ap


def test_argparse_is_read_into_field_kinds():
    specs = {s.dest: s for s in arg_specs(_parser())}
    assert [specs[d].kind for d in ("experiment", "lr", "splits", "add", "dry_run")] == [VALUE, VALUE, LIST, APPEND, FLAG]
    assert specs["experiment"].required and specs["lr"].type is float
    assert specs["splits"].choices == ("train", "val", "test")


def test_the_command_has_required_fields_and_only_what_changed():
    specs = arg_specs(_parser())
    defaults = {"lr": 2e-4, "splits": ["train", "val", "test"]}
    untouched = {"experiment": "abmil", "lr": 0.0002, "splits": ["train", "val", "test"], "add": None, "dry_run": False}
    assert command_args(specs, untouched, defaults) == ["--experiment", "abmil"]
    changed = {**untouched, "lr": 1e-4, "splits": ["test"], "add": ["A:B:sharp", "C:D:soft"], "dry_run": True,
               "note": "two words"}
    assert command_args(specs, changed, defaults) == [
        "--experiment", "abmil", "--lr", "0.0001", "--splits", "test",
        "--add", "A:B:sharp", "--add", "C:D:soft", "--dry-run", "--note", "two words"]
    assert missing_required(specs, {"experiment": None}) == ["--experiment"]


def test_train_defaults_come_from_the_experiment_file():
    from app.defaults import train_defaults

    d = train_defaults({"experiment": "abmil_dale2s"})
    assert d["patience"].value == 15 and d["max_epochs"].value == 100 and d["lr"].value == pytest.approx(2e-4)
    assert "optim.patience" in d["patience"].origin


def test_stage2_and_preprocessing_defaults_come_from_their_configs():
    from app.defaults import ingest_defaults, stage2_defaults

    s2 = stage2_defaults({})
    assert s2["encoder"].value == "dale_ct_2s" and s2["splits"].value == ["train", "val", "test"]
    ing = ingest_defaults({"source": "ctrate"})
    assert ing["min_free_gb"].value == 100 and ing["workers"].value == 4


def test_read_value_handles_a_multiselect_before_its_options_are_known(monkeypatch):
    """Picking a label stores a list; the first read of a page has no options yet and guessed a text box."""
    from app import form

    spec = next(s for s in SCRIPTS if s.key == "explain-volume")
    labels = next(a for a in script_info(spec.script)[1] if a.dest == "labels")
    monkeypatch.setattr(form.st, "session_state", {"explain-volume::labels": ["cardiomegaly"]})
    assert form.read_value("explain-volume", labels, None) == ["cardiomegaly"]
    monkeypatch.setattr(form.st, "session_state", {"explain-volume::labels": []})
    assert form.read_value("explain-volume", labels, None) is None


def test_per_finding_chart_orders_findings_and_marks_the_gate_only_for_auroc():
    import pandas as pd

    from app.views.results import per_finding_chart

    pivot = pd.DataFrame({"base": [0.70, 0.90, 0.80], "final": [0.95, 0.92, 0.78]},
                         index=pd.Index(["x", "y", "z"], name="finding"))
    layers = per_finding_chart(pivot, "auroc").to_dict()["layer"]
    assert len(layers) == 3  # dashed 0.80 gate line, grey range bar, dots
    assert layers[-1]["encoding"]["y"]["sort"] == ["y", "x", "z"]  # by the mean of the experiments, best first
    by_base = per_finding_chart(pivot, "auroc", sort_by="base").to_dict()["layer"]
    assert by_base[-1]["encoding"]["y"]["sort"] == ["y", "z", "x"]  # or by one chosen experiment
    assert len(per_finding_chart(pivot, "f1").to_dict()["layer"]) == 2  # no gate line for other metrics


def test_explain_summary_buckets_findings_by_manifest_and_model_output():
    import pandas as pd
    from app.views.explain import buckets

    table = pd.DataFrame({
        "finding": ["a", "b", "c", "d", "e", "f"],
        "report output": ["present", "uncertain", "absent", "uncertain", "absent", "present"],
        "max-F1 call": ["present"] * 6,
        "label in manifest": ["present", "present", "present", "absent", "absent", "unknown"],
    })
    b = buckets(table)
    assert b["present", "present"] == ["a"] and b["present", "uncertain"] == ["b"] and b["present", "absent"] == ["c"]
    assert b["absent", "uncertain"] == ["d"] and b["absent", "absent"] == ["e"] and b["absent", "present"] == []
    assert sum(len(v) for v in b.values()) == 5  # the unknown label is in no bucket

    no_report = table.assign(**{"report output": "no clinical report"})
    assert buckets(no_report)["present", "present"] == ["a", "b", "c"]  # falls back to the max-F1 call
