"""ChestAI demo app: compare the trained models and predict findings on any validation or test CT scan.

    pip install -e ".[ui]"
    streamlit run app/main.py

Read-only: it shows what is under outputs/experiments/ and runs the trained models on the stored slice
embeddings of a scan. Training, evaluation and reports run from the scripts (scripts/), not from here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)  # outputs and data paths are relative to the repo root, as for the scripts
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from app.ui import CSS  # noqa: E402

st.set_page_config(page_title="ChestAI", page_icon=":material/radiology:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

page = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/dataset.py", title="Dataset", icon=":material/database:", url_path="dataset"),
    st.Page("views/compare.py", title="Compare models", icon=":material/leaderboard:", url_path="compare"),
    st.Page("views/selection.py", title="Slice selection", icon=":material/filter_list:", url_path="selection"),
    st.Page("views/phase4.py", title="Error analysis", icon=":material/troubleshoot:", url_path="phase4"),
    st.Page("views/phase5.py", title="Better LASS", icon=":material/trending_up:", url_path="phase5"),
    st.Page("views/external.py", title="External test", icon=":material/public:", url_path="external"),
    st.Page("views/criteria.py", title="Criteria", icon=":material/rule:", url_path="criteria"),
    st.Page("views/predict.py", title="Predict a scan", icon=":material/radiology:", url_path="predict"),
    st.Page("views/gpu.py", title="GPU", icon=":material/memory:", url_path="gpu"),
], position="top")
page.run()
