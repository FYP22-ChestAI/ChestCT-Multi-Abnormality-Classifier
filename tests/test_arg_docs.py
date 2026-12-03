"""app/arg_docs.yaml feeds every Streamlit form; a YAML syntax error there breaks every page."""
from pathlib import Path

import yaml

DOCS = Path(__file__).resolve().parents[1] / "app" / "arg_docs.yaml"


def test_arg_docs_is_valid_yaml_with_expected_shape():
    docs = yaml.safe_load(DOCS.read_text(encoding="utf-8"))
    assert isinstance(docs.get("common"), dict)
    assert isinstance(docs.get("scripts"), dict)
    for page, args in docs["scripts"].items():
        for dest, d in args.items():
            assert isinstance(d, dict), f"{page}.{dest} must be a mapping"
            assert all(isinstance(v, str) for v in d.values()), f"{page}.{dest} has a non-string value"
