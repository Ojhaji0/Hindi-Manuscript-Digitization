"""The Streamlit app, run headless through Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

import manuscript_digitizer
from manuscript_digitizer import search, storage
from manuscript_digitizer.demo import load_demo_data
from manuscript_digitizer.models import PersonRecord

APP = Path(manuscript_digitizer.__file__).parent / "ui" / "app.py"


@pytest.fixture
def app(isolated_settings) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def button(at: AppTest, label: str):
    matches = [b for b in at.button if b.label.startswith(label)]
    assert matches, f"no button {label!r} in {[b.label for b in at.button]}"
    return matches[0]


def test_renders_tabs_and_ocr_status(app):
    assert [t.label for t in app.tabs] == ["Extract", "Search", "Family tree", "Database"]
    sidebar_text = " ".join(c.value for c in app.sidebar.caption)
    # The tests have no Google credentials, so the default engine is unavailable.
    assert "unavailable" in sidebar_text


def test_extract_sample_text_then_save(app):
    button(app, "Extract").click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert "राम" in set(table["given_name"])
    assert {"ठाकुर", "राजपूत"} <= set(table["caste"])

    button(app, "Save").click().run()
    assert not app.exception
    assert "Saved as document" in app.success[0].value
    assert search.get_stats()["persons"] == len(table)


def test_extraction_shows_the_family_tree(app):
    button(app, "Extract").click().run()
    assert not app.exception
    assert "Family tree of this page" in [e.label for e in app.expander]
    assert any("generation(s)" in c.value for c in app.caption)


def test_family_tree_tab(isolated_settings):
    load_demo_data()
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("generation(s)" in c.value for c in at.caption)
    assert any("└── मोहन सिंह" in c.value for c in at.code)

    family = next(s for s in at.selectbox if s.label == "Family")
    family.set_value("D1-F007").run()
    assert not at.exception
    text = [c.value for c in at.code if "राम कुमार" in c.value]
    assert text == ["राम कुमार  (भाई: श्याम लाल, विजय)"]


def test_family_tree_tab_on_empty_database(app):
    assert any("see its family tree" in i.value for i in app.info)


def test_upload_mode_warns_when_ocr_is_unavailable(app):
    app.radio[0].set_value("Upload image").run()
    assert not app.exception
    assert "not available" in app.warning[0].value


def test_search_and_database_tabs(isolated_settings):
    storage.write_records(
        [
            PersonRecord(given_name="राम", surname="कुमार", caste="राजपूत", place="आगरा"),
            PersonRecord(given_name="सीता", caste="ठाकुर", place="ग्वालियर"),
        ],
        file_name="image00001.jpg",
    )
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    metrics = {m.label: m.value for m in at.metric}
    assert (metrics["Documents"], metrics["Persons"]) == ("1", "2")

    at.text_input[0].input("रामकुमार")
    button(at, "Search").click().run()
    assert not at.exception
    results = at.dataframe[0].value
    assert list(results["given_name"]) == ["राम"]
    assert results["score"].iloc[0] == 100

    at.text_input[0].input("Ram Kumar")
    button(at, "Search").click().run()
    assert not at.exception
    results = at.dataframe[0].value
    assert list(results["given_name"]) == ["राम"]
    assert list(results["name_roman"]) == ["ram kumar"]

    at.text_input[0].input("")
    at.text_input[2].input("ग्वालियर")  # place
    button(at, "Search").click().run()
    assert list(at.dataframe[0].value["given_name"]) == ["सीता"]
