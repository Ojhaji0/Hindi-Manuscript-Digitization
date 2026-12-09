"""End-to-end behaviour of the NLP pipeline on short Bahi passages."""

from __future__ import annotations

from typing import Dict, List

import pytest

from manuscript_digitizer.models import PersonRecord
from manuscript_digitizer.nlp import run_nlp_pipeline


def extract(text: str, **kw) -> List[PersonRecord]:
    return run_nlp_pipeline(text, file_name="image00042.jpg", **kw)


def full_name(rec: PersonRecord) -> str:
    return f"{rec.given_name} {rec.surname}".strip()


def by_name(records: List[PersonRecord]) -> Dict[str, PersonRecord]:
    return {full_name(r): r for r in records}


class TestPrimaryPerson:
    def test_relation_words_are_not_part_of_the_name(self):
        recs = by_name(extract("प्रा0 राम कुमार बेटा श्याम लाल पोता मोहन लाल"))

        assert set(recs) == {"राम कुमार", "श्याम लाल", "मोहन लाल"}
        assert recs["राम कुमार"].relation == "स्वयं"
        assert recs["श्याम लाल"].relation == "पिता (राम कुमार का/की)"
        assert recs["मोहन लाल"].relation == "दादा (राम कुमार का/की)"

    def test_wife_entry_gives_female_primary_and_husband(self):
        recs = by_name(extract("प्रा0 सीता देवी स्त्री राम कुमार"))

        assert recs["सीता देवी"].gender == "स्त्री"
        assert recs["सीता देवी"].relation == "राम कुमार की पत्नी"
        assert recs["राम कुमार"].gender == "पुरुष"
        assert recs["राम कुमार"].relation == "सीता देवी के पति"

    def test_female_name_suffix_sets_gender(self):
        recs = by_name(extract("प्रा0 गंगा बाई के भाई रमेश"))
        assert recs["गंगा बाई"].gender == "स्त्री"
        assert recs["रमेश"].gender == "पुरुष"

    def test_marker_with_relation_attaches_following_names(self):
        recs = by_name(extract("प्र0 रामदीन की लड़का सुरेश व महेश"))

        assert recs["रामदीन"].relation == "स्वयं"
        assert recs["सुरेश"].relation == "लड़का (रामदीन का/की)"
        assert recs["महेश"].relation == "लड़का (रामदीन का/की)"

    def test_daughter_in_law_is_the_woman_not_the_primary(self):
        recs = by_name(extract("प्रा0 कमला की पतोह गीता देवी"))
        assert recs["गीता देवी"].gender == "स्त्री"
        assert recs["गीता देवी"].relation == "पतोह (कमला का/की)"

    def test_implicit_primary_without_marker(self):
        recs = by_name(extract("मोहन शर्मा बेटा रमेश के"))
        assert recs["मोहन शर्मा"].relation == "रमेश का बेटा"
        assert recs["रमेश"].relation == "पिता (मोहन शर्मा का)"

    def test_primary_father_after_ke(self):
        recs = by_name(extract("प्रा0 बलवीर के पिता धर्मपाल"))
        assert recs["धर्मपाल"].relation == "पिता (बलवीर का/की)"


class TestRelatives:
    def test_conjoined_names_split_on_whole_word_conjunctions(self):
        recs = by_name(extract("बलवीर के बेटा अजय व विजय और संजय"))
        # "विजय" starts with व: it must not be cut into "िजय".
        assert {"अजय", "विजय", "संजय"} <= set(recs)
        assert all(recs[n].relation == "बेटा (बलवीर का/की)" for n in ("अजय", "विजय", "संजय"))

    def test_brothers_listed_with_va_and_tatha(self):
        recs = by_name(extract("प्रा0 हरि सिंह के भाई गोपाल व मदन तथा किशन"))
        brothers = [r for r in recs.values() if r.relation.startswith("भाई")]
        assert sorted(full_name(r) for r in brothers) == ["किशन", "गोपाल", "मदन"]

    @pytest.mark.parametrize(
        ("line", "name", "relation", "gender"),
        [
            ("की बेटी रानी", "रानी", "बेटी", "स्त्री"),
            ("के साये माता शांति", "शांति", "माता", "स्त्री"),
            ("के मामा भोला", "भोला", "मामा", "पुरुष"),
            ("की पत्नी सरला", "सरला", "पत्नी", "स्त्री"),
        ],
    )
    def test_continuation_lines_refer_to_the_primary(self, line, name, relation, gender):
        recs = by_name(extract(f"प्रा0 बलवीर\n{line}"))
        assert recs[name].relation == f"{relation} (बलवीर का/की)"
        assert recs[name].gender == gender
        assert recs[name].whose_ritual == "बलवीर"

    def test_abbreviated_bet_with_trailing_particle(self):
        recs = by_name(extract("प्राग साये लक्ष्मण\nबेट गणेश कि"))
        assert recs["गणेश"].relation == "पिता (लक्ष्मण का/की)"
        assert "कि" not in recs  # the particle is not a person


class TestHeaders:
    def test_caste_and_place_header_applies_to_all_records(self):
        recs = extract("ठाकुर (राठौर) वासी ग्वालियर के\nप्रा0 हरि सिंह के भाई गोपाल")
        assert {(r.caste, r.subcaste, r.place) for r in recs} == {("ठाकुर", "राठौर", "ग्वालियर")}

    def test_header_below_the_bahi_line_is_not_a_person(self):
        recs = extract("बही नम्बर 12\nठाकुर (राठौर) वासी ग्वालियर के\nप्रा0 हरि सिंह के भाई गोपाल")
        assert {(r.caste, r.subcaste, r.place) for r in recs} == {("ठाकुर", "राठौर", "ग्वालियर")}
        assert all("वासी" not in r.given_name for r in recs)

    def test_each_header_applies_to_the_entries_below_it(self):
        recs = by_name(
            extract(
                "ठाकुर (राठौर) वासी ग्वालियर के\nप्रा0 हरि सिंह\n"
                "जात राजपूत तोमर वासी नई दिल्ली\nप्रा0 रामदीन"
            )
        )
        assert (recs["हरि सिंह"].caste, recs["हरि सिंह"].place) == ("ठाकुर", "ग्वालियर")
        assert (recs["रामदीन"].caste, recs["रामदीन"].subcaste, recs["रामदीन"].place) == (
            "राजपूत",
            "तोमर",
            "नई दिल्ली",
        )

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("ठाकुर (राठौर) वासी ग्वालियर के", ("ठाकुर", "राठौर", "ग्वालियर")),
            ("जात राजपूत वासी आगरा", ("राजपूत", "", "आगरा")),
            ("ब्राह्मण वासी नरके", ("ब्राह्मण", "", "नरके")),  # a place ending in के is kept whole
            ("प्रा0 हरि सिंह वासी आगरा के भाई गोपाल", None),  # an entry, not a header
        ],
    )
    def test_place_header_parsing(self, line, expected):
        from manuscript_digitizer.nlp.pipeline import match_place_header

        found = match_place_header(line)
        assert (found and (found["caste"], found["subcaste"], found["place"])) == expected

    def test_caste_line_carries_to_following_entries(self):
        recs = extract("जात राजपूत तोमर\nप्र0 रामदीन की लड़का सुरेश")
        assert {(r.caste, r.subcaste) for r in recs} == {("राजपूत", "तोमर")}
        assert all(r.given_name != "तोमर" for r in recs)

    def test_bahi_header_is_metadata_not_a_person(self):
        recs = extract("बही खंगार की नम्बर 12\nप्रा0 रामदीन")
        assert [r.given_name for r in recs] == ["रामदीन"]
        assert recs[0].bahi_number == "बही खंगार की 12"

    def test_explicit_bahi_number_wins(self):
        recs = extract("बही खंगार की नम्बर 12\nप्रा0 रामदीन", bahi_number="B-7")
        assert recs[0].bahi_number == "B-7"

    def test_folio_is_recorded(self):
        recs = extract("पन्ना 34 प्रा0 रामदीन")
        assert recs[0].folio_number == "पन्ना 34"


class TestDates:
    def test_date_line_dates_the_entry_above_it(self):
        recs = extract("प्रा0 हरि सिंह के भाई गोपाल\nमिती चैत सुदी 5 सम्बत 1985")
        assert {r.ritual_date_text for r in recs} == {"चैत सुदी 5 सं. 1985"}

    @pytest.mark.parametrize("month", ["भादों", "भादो", "क्वार", "कुंवार", "असाढ", "असाढ़"])
    def test_regional_month_spellings(self, month):
        # Found by the synthetic benchmark: "क्वार" was unknown and "भादों" left
        # a stray "ं", so the date line became a person.
        recs = extract(f"प्रा0 हरि सिंह के भाई गोपाल\nमिती {month} बदी 7 सम्बत 2027")
        assert {r.given_name for r in recs} == {"हरि", "गोपाल"}
        assert {r.ritual_date_text for r in recs} == {f"{month} बदी 7 सं. 2027"}

    def test_gregorian_date_is_normalised(self):
        recs = extract("प्रा0 रामदीन\nदिनांक 1503/1962")
        assert recs[0].ritual_date_gregorian == "1962-03-15"

    def test_date_only_page_produces_no_orphan_record(self):
        assert extract("१२-०३-१९५० दिनांक") == []


class TestRecordAssembly:
    def test_ids_image_number_and_surname(self):
        recs = extract("प्रा0 राम कुमार बेटा श्याम लाल")
        assert [r.individual_id for r in recs] == ["P0001", "P0002"]
        assert {r.image_no for r in recs} == {"00042"}
        assert (recs[0].given_name, recs[0].surname) == ("राम", "कुमार")

    def test_unparseable_line_becomes_a_flagged_orphan(self):
        recs = extract("कुछ भी नहीं यहाँ")
        assert len(recs) == 1
        assert recs[0].relation == "उल्लेखित (शेष)"
        assert recs[0].flagged

    def test_confident_records_are_not_flagged(self):
        assert not any(r.flagged for r in extract("प्रा0 राम कुमार बेटा श्याम लाल"))

    def test_threshold_controls_flagging(self):
        recs = extract("प्रा0 राम कुमार बेटा श्याम लाल", confidence_threshold=0.99)
        assert all(r.flagged for r in recs)

    @pytest.mark.parametrize("text", ["", "   ", "\n\n"])
    def test_empty_text(self, text):
        assert extract(text) == []
