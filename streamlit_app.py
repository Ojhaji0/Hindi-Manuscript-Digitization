"""
Entry point for Streamlit Community Cloud.

Community Cloud runs ``streamlit run streamlit_app.py`` from the repository
root. It installs the package from requirements.txt and Tesseract from
packages.txt. This file loads the sample pages once per server process, then
runs the real app in ``src/manuscript_digitizer/ui/app.py``.
"""

import os
import runpy

# Settings are read from the environment, so set them before the package loads.
# Google Vision needs credentials, so the hosted demo uses Tesseract.
os.environ.setdefault("MANUSCRIPT_OCR_BACKEND", "tesseract")

import streamlit as st


@st.cache_resource(show_spinner=False)
def _load_sample_pages() -> int:
    from manuscript_digitizer.demo import load_demo_data

    return len(load_demo_data())


_load_sample_pages()
# app.py builds the page when it runs, so run it fresh on every rerun.
runpy.run_module("manuscript_digitizer.ui.app", run_name="__main__")
