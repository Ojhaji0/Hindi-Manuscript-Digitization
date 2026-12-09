"""Spelling-tolerant Devanagari name matching."""

from __future__ import annotations

import pytest

from manuscript_digitizer import fuzzy


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("रामकुमार", "राम कुमार"),  # spacing
        ("शंकर", "शन्कर"),  # anusvara vs half nasal
        ("बिजय", "विजय"),  # ब / व
        ("सीता", "सिता"),  # long / short i
        ("फ़तेह", "फतेह"),  # nukta (combining)
        ("फ़तेह", "फतेह"),  # nukta (precomposed फ़)
        ("हंस", "हँस"),  # chandrabindu
        ("शिव", "सिव"),  # श / स
        ("Ram Kumar", "ramkumar"),  # Latin case and spacing
    ],
)
def test_spelling_variants_match_fully(a, b):
    assert fuzzy.score(a, b) == 100


def test_different_names_score_low():
    assert fuzzy.score("राम", "श्याम") < 75
    assert fuzzy.score("मोहन", "सोहन") < 100


@pytest.mark.parametrize("empty", ["", "  ", "।,"])
def test_empty_names_score_zero(empty):
    assert fuzzy.score(empty, "राम") == 0


def test_match_key_drops_punctuation():
    assert fuzzy.match_key("राम-कुमार, ") == fuzzy.match_key("रामकुमार")


class TestBestMatches:
    candidates = {  # noqa: RUF012 - read-only test data
        1: ("राम", "राम कुमार"),
        2: ("श्याम", "श्याम लाल"),
        3: ("रामकुमार", "रामकुमार "),
        4: ("", ""),
    }

    def test_ranks_best_first_and_scores_each_candidate_once(self):
        result = fuzzy.best_matches("राम कुमार", self.candidates)
        assert [cid for cid, _ in result] == [1, 3]
        assert all(score == 100 for _, score in result)

    def test_threshold(self):
        loose = dict(fuzzy.best_matches("राम", self.candidates, threshold=40))
        assert 1 in loose and 3 in loose
        assert dict(fuzzy.best_matches("राम", self.candidates, threshold=100)) == {1: 100}

    def test_limit(self):
        assert len(fuzzy.best_matches("राम", self.candidates, threshold=0, limit=2)) == 2

    def test_empty_query(self):
        assert fuzzy.best_matches(" ", self.candidates) == []
