"""
Streamlit front end: extract records from a page, search the database, see its stats.

Run with ``manuscript ui`` (or ``streamlit run src/manuscript_digitizer/ui/app.py``).
It calls the package directly, so it needs no running API server.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st

from manuscript_digitizer import __version__, search, storage
from manuscript_digitizer.batch import extract_from_image
from manuscript_digitizer.config import SUPPORTED_IMAGE_EXTENSIONS, get_settings
from manuscript_digitizer.exceptions import ManuscriptError
from manuscript_digitizer.models import PersonRecord
from manuscript_digitizer.nlp import run_nlp_pipeline
from manuscript_digitizer.ocr import BACKENDS, get_backend

SAMPLE_TEXT = """बही खंगार की नम्बर 12
ठाकुर (राठौर) वासी ग्वालियर के
प्रा0 हरि सिंह बेटा मोहन सिंह पोता गोपाल सिंह
सीता देवी स्त्री हरि सिंह
मिती चैत सुदी 5 सम्बत 2001
जात राजपूत तोमर वासी आगरा
प्रा0 राम कुमार के भाई श्याम लाल व विजय"""

# Columns shown for extracted and stored records, in this order.
RECORD_COLUMNS = [
    "given_name",
    "surname",
    "gender",
    "relation",
    "caste",
    "subcaste",
    "place",
    "ritual_date_gregorian",
    "ritual_date_text",
    "family_id",
    "confidence",
    "flagged",
]
SEARCH_COLUMNS = ["score", *RECORD_COLUMNS, "file_name", "bahi_number", "folio_number"]


def _table(rows: List[dict], columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[[c for c in columns if c in df.columns]] if not df.empty else df


def _show_records(records: List[PersonRecord]) -> None:
    if not records:
        st.info("No persons were found in this text.")
        return
    flagged = sum(r.flagged for r in records)
    cols = st.columns(3)
    cols[0].metric("Persons", len(records))
    cols[1].metric("Need review", flagged)
    cols[2].metric("Avg confidence", f"{sum(r.confidence for r in records) / len(records):.2f}")
    st.dataframe(
        _table([asdict(r) for r in records], RECORD_COLUMNS),
        hide_index=True,
    )


def _ocr_status(backend: str) -> Optional[str]:
    """``None`` when the engine can run here, otherwise the reason it cannot."""
    try:
        get_backend(backend).check_available()
    except ManuscriptError as exc:
        return str(exc)
    return None


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


def extract_tab(backend: str, preprocess: bool) -> None:
    st.subheader("Extract records from a manuscript page")
    source = st.radio(
        "Input", ["Paste text", "Upload image"], horizontal=True, label_visibility="collapsed"
    )

    if source == "Paste text":
        text = st.text_area(
            "Manuscript text (for example OCR output)",
            value=SAMPLE_TEXT,
            height=220,
        )
        file_name = "text-input"
        if not st.button("Extract", type="primary", disabled=not text.strip()):
            return
        records = run_nlp_pipeline(
            text, file_name=file_name, confidence_threshold=get_settings().confidence_threshold
        )
    else:
        problem = _ocr_status(backend)
        if problem:
            st.warning(f"OCR engine '{backend}' is not available here: {problem}")
        upload = st.file_uploader(
            "Manuscript image",
            type=sorted(ext.lstrip(".") for ext in SUPPORTED_IMAGE_EXTENSIONS),
        )
        if upload is None:
            return
        st.image(upload, caption=upload.name)
        if not st.button("Run OCR and extract", type="primary", disabled=problem is not None):
            return
        file_name = Path(upload.name).name
        fd, tmp_path = tempfile.mkstemp(suffix=Path(file_name).suffix)
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(upload.getvalue())
            with st.spinner(f"Running {backend} OCR…"):
                text, records = extract_from_image(
                    tmp_path,
                    file_name=file_name,
                    use_preprocessing=preprocess,
                    confidence_threshold=get_settings().confidence_threshold,
                    backend=backend,
                )
        except ManuscriptError as exc:
            st.error(str(exc))
            return
        finally:
            os.unlink(tmp_path)
        with st.expander("OCR text"):
            st.text(text or "(no text found)")

    st.session_state["last_extraction"] = (file_name, records)


def last_extraction() -> None:
    """Show the latest result until it is replaced, with a button to store it."""
    last = st.session_state.get("last_extraction")
    if not last:
        return
    file_name, records = last
    _show_records(records)
    if records and st.button(f"Save {len(records)} record(s) to the database"):
        doc_id = storage.write_records(records, file_name=file_name)
        st.session_state.pop("last_extraction")
        st.success(f"Saved as document {doc_id} ({file_name}). Find it in the Search tab.")


def search_tab() -> None:
    st.subheader("Search the database")
    with st.form("search"):
        name = st.text_input(
            "Name", placeholder="राम कुमार", help="Spelling-tolerant: रामकुमार finds राम कुमार."
        )
        threshold = st.slider("Name match threshold", 50, 100, 75)
        cols = st.columns(3)
        caste = cols[0].text_input("Caste")
        place = cols[1].text_input("Place")
        relation = cols[2].text_input("Relation", placeholder="पिता")
        cols = st.columns(3)
        year_from = cols[0].number_input("From year", 0, 9999, 0, help="0 = no limit")
        year_to = cols[1].number_input("To year", 0, 9999, 0, help="0 = no limit")
        flagged_only = cols[2].checkbox("Only records that need review")
        submitted = st.form_submit_button("Search", type="primary")
    if not submitted:
        return

    filters = search.PersonFilters(
        caste=caste or None,
        place=place or None,
        relation=relation or None,
        flagged=True if flagged_only else None,
        year_from=int(year_from) or None,
        year_to=int(year_to) or None,
    )
    if name.strip():
        rows, _ = search.fuzzy_search(name, threshold=threshold, limit=500)
        allowed = {r["person_id"] for r in search.find_persons(filters, limit=100_000)[0]}
        rows = [r for r in rows if r["person_id"] in allowed]
    else:
        rows, _ = search.find_persons(filters, limit=500)

    if not rows:
        st.info("No matching records.")
        return
    st.caption(f"{len(rows)} result(s)")
    df = _table(rows, SEARCH_COLUMNS)
    st.dataframe(df, hide_index=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="manuscript_search.csv",
        mime="text/csv",
    )


def database_tab() -> None:
    st.subheader("Database")
    stats = search.get_stats()
    cols = st.columns(4)
    cols[0].metric("Documents", stats["documents"])
    cols[1].metric("Persons", stats["persons"])
    cols[2].metric("Dated rituals", stats["dated_rituals"])
    cols[3].metric("Need review", stats["flagged_records"])
    rows, total = search.list_documents(limit=500)
    if not rows:
        st.info("The database is empty. Extract a page and save it, or run `manuscript process`.")
        return
    df = pd.DataFrame(rows)
    df["processed_at"] = pd.to_datetime(df["processed_at"], unit="s").dt.strftime("%Y-%m-%d %H:%M")
    st.caption(f"{total} document(s)")
    st.dataframe(df, hide_index=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Hindi Manuscript Digitizer", page_icon="📜", layout="wide")
    storage.init_db()
    settings = get_settings()

    with st.sidebar:
        st.title("📜 Manuscript Digitizer")
        st.caption(f"v{__version__} · OCR + NLP for handwritten Hindi Bahi ledgers")
        choice = st.selectbox("OCR engine", BACKENDS, index=BACKENDS.index(settings.ocr_backend))
        backend = choice or settings.ocr_backend
        preprocess = st.toggle("Clean up image before OCR", value=settings.use_preprocessing)
        problem = _ocr_status(backend)
        if problem:
            st.caption(f"⚠️ {backend} OCR unavailable. Text extraction still works.")
        else:
            st.caption(f"✅ {backend} OCR ready")

    extract, find, database = st.tabs(["Extract", "Search", "Database"])
    with extract:
        extract_tab(backend, preprocess)
        last_extraction()
    with find:
        search_tab()
    with database:
        database_tab()


main()
