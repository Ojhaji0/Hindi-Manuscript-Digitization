"""Text cleaning, name helpers, patterns and date parsing."""

from __future__ import annotations

import re

import pytest

from manuscript_digitizer.nlp import dates
from manuscript_digitizer.nlp.patterns import MULTI_WORD_NAME, NAME_LIST
from manuscript_digitizer.nlp.relations import confidence_score, gender_for_relation
from manuscript_digitizer.nlp.text import (
    NEWLINE_MARKER,
    clean_name,
    clean_text,
    segment_paragraphs,
    split_conjoined,
)


class TestCleaning:
    def test_clean_text_keeps_lines_and_converts_digits(self):
        cleaned = clean_text("राम   कुमार\r\nसम्बत १९८५")
        assert cleaned == f"राम कुमार{NEWLINE_MARKER}सम्बत 1985"

    def test_segment_drops_blank_lines(self):
        cleaned = clean_text("एक\n\n  \nदो")
        assert segment_paragraphs(cleaned) == ["एक", "दो"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("राम की", "राम"),
            ("श्याम के", "श्याम"),
            ("  मोहन लाल का ", "मोहन लाल"),
            ("12. गोपाल,", "गोपाल"),
            ("(सीता)", "सीता"),
            ("", ""),
        ],
    )
    def test_clean_name(self, raw, expected):
        assert clean_name(raw) == expected


class TestSplitConjoined:
    @pytest.mark.parametrize(
        ("chunk", "names"),
        [
            ("राम व श्याम", ["राम", "श्याम"]),
            ("अजय व विजय और संजय", ["अजय", "विजय", "संजय"]),
            ("गोपाल, मदन तथा किशन", ["गोपाल", "मदन", "किशन"]),
            ("सीता देवी", ["सीता देवी"]),
            ("राम कुमार, श्याम लाल", ["राम कुमार", "श्याम लाल"]),
            ("व राम", ["राम"]),
            ("के व का", []),
            ("", []),
        ],
    )
    def test_split(self, chunk, names):
        assert split_conjoined(chunk) == names


class TestNamePatterns:
    @pytest.mark.parametrize(
        ("text", "name"),
        [
            ("राम कुमार बेटा श्याम", "राम कुमार"),
            ("सीता देवी स्त्री राम", "सीता देवी"),
            ("बलवीर के पिता", "बलवीर"),
            ("मोहन लाल शर्मा जी", "मोहन लाल शर्मा"),  # at most three words
        ],
    )
    def test_name_stops_at_non_name_words(self, text, name):
        assert re.match(MULTI_WORD_NAME, text).group(0) == name

    def test_words_that_only_start_like_a_keyword_are_names(self):
        # "केशव" starts with के and "बेटू" with बेट; neither is the keyword.
        assert re.match(MULTI_WORD_NAME, "केशव बेटू").group(0) == "केशव बेटू"

    def test_name_list_stops_before_date(self):
        m = re.match(NAME_LIST, "गोपाल व मदन मिती चैत")
        assert m.group(0) == "गोपाल व मदन"


class TestRelationHelpers:
    @pytest.mark.parametrize(
        ("word", "gender"),
        [("बेटा", "पुरुष"), ("पति", "पुरुष"), ("बेटी", "स्त्री"), ("माता", "स्त्री"), ("?", "")],
    )
    def test_gender_for_relation(self, word, gender):
        assert gender_for_relation(word) == gender

    def test_confidence_scores_are_ordered(self):
        assert confidence_score("explicit_marker") > confidence_score("regex_implied")
        assert confidence_score("regex_implied") > confidence_score("orphan")
        assert confidence_score("unknown") == 0.5


class TestDates:
    def test_ddmm_slash_yyyy(self):
        text, greg, rest = dates.extract_date("दिनांक 1503/1962 शेष")
        assert (greg, rest) == ("1962-03-15", "शेष")
        assert "1503/1962" in text

    @pytest.mark.parametrize(
        ("raw", "greg"),
        [
            ("12-04-1975", "1975-04-12"),
            ("1.2.1960", "1960-02-01"),
            ("5/6/45", "1945-06-05"),  # a two-digit year is never in the future
            ("5/6/05", "2005-06-05"),
        ],
    )
    def test_day_month_year(self, raw, greg):
        assert dates.extract_date(raw)[1] == greg

    def test_invalid_calendar_date_keeps_text_only(self):
        text, greg, _ = dates.extract_date("45-13-1975")
        assert text == "45-13-1975"
        assert greg == ""

    def test_vikram_samvat_date(self):
        text, greg, rest = dates.extract_date("मिती चैत सुदी 5 सम्बत 1985")
        assert text == "चैत सुदी 5 सं. 1985"
        assert greg == ""  # no calendar converter passed
        assert rest == ""

    def test_previous_values_carry_over_when_nothing_found(self):
        assert dates.extract_date("कोई तारीख नहीं", "पुरानी", "1900-01-01") == (
            "पुरानी",
            "1900-01-01",
            "कोई तारीख नहीं",
        )

    def test_hindu_date_conversion_with_calendar(self, monkeypatch):
        class FakeCalendar:
            def find_regional_date(self, text):
                assert text == "5/1/1985"  # चैत is month 1
                return {"ce_date": "17/03/1928"}

        monkeypatch.setattr(dates, "HINDU_CALENDAR_AVAILABLE", True)
        _, greg, _ = dates.extract_date("चैत सुदी 5 सम्बत 1985", hc=FakeCalendar())
        assert greg == "1928-03-17"

    def test_hindu_date_conversion_survives_calendar_errors(self, monkeypatch):
        class Broken:
            def find_regional_date(self, text):
                raise RuntimeError("boom")

        monkeypatch.setattr(dates, "HINDU_CALENDAR_AVAILABLE", True)
        assert dates.convert_hindu_date(Broken(), "5", "चैत", "1985") == ""
        assert dates.convert_hindu_date(Broken(), "5", "अनजान", "1985") == ""
