"""
Streamlit front end: extract records from a page, search the database, draw a
page's family tree and see the database's stats.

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

from manuscript_digitizer import __version__, family_tree, search, storage
from manuscript_digitizer.batch import extract_from_image
from manuscript_digitizer.config import SUPPORTED_IMAGE_EXTENSIONS, get_settings
from manuscript_digitizer.demo import SAMPLE_TEXT
from manuscript_digitizer.exceptions import ManuscriptError
from manuscript_digitizer.models import PersonRecord
from manuscript_digitizer.nlp import run_nlp_pipeline
from manuscript_digitizer.ocr import BACKENDS, get_backend
from manuscript_digitizer.transliteration import romanize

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
SEARCH_COLUMNS = [
    "score",
    "given_name",
    "surname",
    "name_roman",
    *RECORD_COLUMNS[2:],
    "file_name",
    "bahi_number",
    "folio_number",
]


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


TREE_LEGEND = (
    "Arrows run from parent to child. A thick brown line joins a married couple, a dashed "
    "line joins brothers whose parents the page does not name, and a dotted line shows any "
    "other tie, such as a grandfather whose son is not named. Blue boxes are men, pink "
    "boxes women."
)


def _show_tree(tree: family_tree.FamilyTree, key: str, details: bool = True) -> None:
    """Draw ``tree``; ``details`` adds the text form and a download (not inside an expander)."""
    st.caption(
        f"{len(tree.people)} people across {tree.generations} generation(s), "
        f"{len(tree.links)} tie(s)"
    )
    st.graphviz_chart(tree.to_dot())
    st.caption(TREE_LEGEND)
    if not details:
        return
    with st.expander("As text"):
        st.code(tree.to_text(), language=None)
    st.download_button(
        "Download as Graphviz DOT",
        tree.to_dot().encode("utf-8"),
        file_name=f"family-tree-{key}.dot",
        mime="text/vnd.graphviz",
        key=f"dot-{key}",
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
    tree = family_tree.build_tree(records)
    if tree.links:
        with st.expander("Family tree of this page"):
            _show_tree(tree, "extracted", details=False)
    if records and st.button(f"Save {len(records)} record(s) to the database"):
        doc_id = storage.write_records(records, file_name=file_name)
        st.session_state.pop("last_extraction")
        st.success(f"Saved as document {doc_id} ({file_name}). Find it in the Search tab.")


def search_tab() -> None:
    st.subheader("Search the database")
    with st.form("search"):
        name = st.text_input(
            "Name",
            placeholder="राम कुमार or Ram Kumar",
            help="Spelling-tolerant: रामकुमार finds राम कुमार. "
            "Roman script is matched by sound: Hari Singh finds हरि सिंह.",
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
    for row in rows:
        row["name_roman"] = romanize(f"{row.get('given_name') or ''} {row.get('surname') or ''}")
    df = _table(rows, SEARCH_COLUMNS)
    st.dataframe(df, hide_index=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="manuscript_search.csv",
        mime="text/csv",
    )


def family_tree_tab() -> None:
    st.subheader("Family tree")
    documents, _ = search.list_documents(limit=500)
    if not documents:
        st.info("The database is empty. Extract a page and save it to see its family tree.")
        return
    names = {d["id"]: f"{d['file_name']} (document {d['id']})" for d in documents}
    cols = st.columns(2)
    document_id = cols[0].selectbox("Page", list(names), format_func=names.get)
    if document_id is None:
        return
    doc = search.get_document(document_id)
    persons = doc["persons"] if doc else []
    families = sorted({p["family_id"] for p in persons if p["family_id"]})
    everyone = "All families on this page"
    family = cols[1].selectbox(
        "Family",
        [everyone, *families],
        help="One page often records several entries of the same family. "
        "Showing them together joins a person named in more than one entry.",
    )
    if family != everyone:
        persons = [p for p in persons if p["family_id"] == family]
    tree = family_tree.build_tree(persons)
    if not tree.people:
        st.info("No people with names on this page.")
        return
    _show_tree(tree, f"{document_id}-{family if family != everyone else 'all'}")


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

    extract, find, trees, database = st.tabs(["Extract", "Search", "Family tree", "Database"])
    with extract:
        extract_tab(backend, preprocess)
        last_extraction()
    with find:
        search_tab()
    with trees:
        family_tree_tab()
    with database:
        database_tab()


main()
