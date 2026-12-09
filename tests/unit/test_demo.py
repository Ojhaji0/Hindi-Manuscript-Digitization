"""The synthetic demo pages: they must keep extracting cleanly, since the hosted demo shows them."""

from manuscript_digitizer import search
from manuscript_digitizer.demo import SAMPLE_PAGES, SAMPLE_TEXT, load_demo_data
from manuscript_digitizer.nlp import run_nlp_pipeline


def test_sample_text_is_the_first_page():
    assert SAMPLE_TEXT == next(iter(SAMPLE_PAGES.values()))


def test_every_page_extracts_unflagged_records_with_caste_and_place():
    for file_name, text in SAMPLE_PAGES.items():
        records = run_nlp_pipeline(text, file_name=file_name)
        assert records, file_name
        for r in records:
            assert not r.flagged, (file_name, r.given_name)
            assert r.caste and r.place, (file_name, r.given_name)
            assert r.ritual_date_text, (file_name, r.given_name)


def test_wife_lines_become_two_linked_persons():
    records = run_nlp_pipeline(SAMPLE_TEXT, file_name="x")
    wife = next(r for r in records if r.given_name == "सीता")
    assert wife.gender == "स्त्री"
    assert wife.relation == "हरि सिंह की पत्नी"


def test_load_demo_data_is_repeatable():
    first = load_demo_data()
    second = load_demo_data()
    assert first == second
    assert len(first) == len(SAMPLE_PAGES)

    stats = search.get_stats()
    assert stats["documents"] == len(SAMPLE_PAGES)
    expected = sum(len(run_nlp_pipeline(t, file_name=f)) for f, t in SAMPLE_PAGES.items())
    assert stats["persons"] == expected


def test_demo_data_is_findable_by_misspelled_names():
    load_demo_data()
    rows, _ = search.fuzzy_search("शन्कर", threshold=75)
    assert {(r["given_name"], r["surname"]) for r in rows} >= {("शंकर", "लाल")}
