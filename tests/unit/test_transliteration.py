"""Roman-script names: romanization and phonetic matching."""

from __future__ import annotations

import pytest

from manuscript_digitizer import fuzzy
from manuscript_digitizer.transliteration import has_latin, phonetic_key, romanize


@pytest.mark.parametrize(
    "devanagari, roman",
    [
        ("राम", "ram"),  # the final inherent "a" is silent
        ("हरि सिंह", "hari singh"),  # anusvara before ह is "ng"
        ("कमला", "kamla"),  # V C a C V loses its "a"
        ("बलवंत", "balvant"),
        ("मोहन", "mohan"),  # ...but not before a silent final "a"
        ("पार्वती", "parvati"),  # ...nor after a cluster
        ("कृष्ण", "krishna"),  # a final cluster keeps its "a"
        ("महेन्द्र", "mahendra"),
        ("संजय", "sanjay"),
        ("संभव", "sambhav"),  # anusvara before a labial is "m"
        ("शंकर लाल", "shankar lal"),
        ("रामकुमार", "ramkumar"),
        ("फ़तेह", "phateh"),  # nukta dropped
        ("दुःख", "duhkh"),
        ("लक्ष्मी", "lakshmi"),
        ("ऋषि", "rishi"),
        ("अजय", "ajay"),
        ("राम 2", "ram 2"),
        ("Ram कुमार", "ram kumar"),  # either script
        ("", ""),
    ],
)
def test_romanize(devanagari, roman):
    assert romanize(devanagari) == roman


@pytest.mark.parametrize(
    "devanagari, typed",
    [
        ("हरि सिंह", "Hari Singh"),
        ("हरि सिंह", "hari sing"),
        ("श्याम लाल", "Shyam Lal"),
        ("श्याम लाल", "shyaam laal"),
        ("बलवंत सिंह", "Balwant Singh"),
        ("सीता देवी", "Seeta Devi"),
        ("सीता देवी", "Sita devi"),
        ("फतेह सिंह", "Fateh Singh"),
        ("लक्ष्मी", "Laxmi"),
        ("लक्ष्मी", "Lakshmi"),
        ("भरतपुर", "Bharatpur"),
        ("पप्पू", "Pappu"),
        ("पूनम", "Poonam"),
        ("राम कुमार", "RamKumar"),
        ("बिजय", "Vijay"),
        ("चंद्र", "Chandra"),
        ("कृष्ण", "Krishna"),
        ("राठौर", "Rathaur"),
    ],
)
def test_common_spellings_share_a_key(devanagari, typed):
    assert phonetic_key(devanagari) == phonetic_key(typed)


# Names as they are often typed, with the ledger spelling they should find.
# Each typed name must rank its own name first among all of these.
TYPED = {
    "Ram Kumar": "राम कुमार",
    "Shyam Lal": "श्याम लाल",
    "Hari Singh": "हरि सिंह",
    "Mohan Singh": "मोहन सिंह",
    "Gopal Singh": "गोपाल सिंह",
    "Seeta Devi": "सीता देवी",
    "Parvati Devi": "पार्वती देवी",
    "Shankar Lal": "शंकर लाल",
    "Ramesh Chand": "रमेश चंद",
    "Dinesh": "दिनेश",
    "Fateh Singh": "फतेह सिंह",
    "Balwant Singh": "बलवंत सिंह",
    "Vijay Pal": "विजय पाल",
    "Ajay Pal": "अजय पाल",
    "Sanjay Pal": "संजय पाल",
    "Laxmi Narayan": "लक्ष्मी नारायण",
    "Kamla Devi": "कमला देवी",
    "Suresh Kumar": "सुरेश कुमार",
    "Jagdish Prasad": "जगदीश प्रसाद",
    "Mahendra Singh": "महेन्द्र सिंह",
    "Krishna Gopal": "कृष्ण गोपाल",
    "Bhagwan Das": "भगवान दास",
    "Shiv Charan": "शिव चरण",
    "Phool Singh": "फूल सिंह",
    "Durga Prasad": "दुर्गा प्रसाद",
    "Ganga Ram": "गंगा राम",
    "Chhote Lal": "छोटे लाल",
    "Ghanshyam": "घनश्याम",
    "Rameshwar": "रामेश्वर",
    "Om Prakash": "ओम प्रकाश",
    "Brij Mohan": "बृज मोहन",
    "Radhey Shyam": "राधे श्याम",
    "Gyarsi Bai": "ग्यारसी बाई",
    "Chaudhary": "चौधरी",
    "Rathore": "राठौर",
    "Tomar": "तोमर",
    "Gwalior": "ग्वालियर",
    "Agra": "आगरा",
    "Mathura": "मथुरा",
    "Bharatpur": "भरतपुर",
}


@pytest.mark.parametrize("typed", sorted(TYPED))
def test_typed_name_finds_its_ledger_spelling_first(typed):
    candidates = {name: [name] for name in TYPED.values()}
    ranked = fuzzy.best_matches(typed, candidates, threshold=0, limit=3)
    assert ranked[0][0] == TYPED[typed], ranked
    assert ranked[0][1] >= 75  # found at the default threshold


def test_different_names_stay_apart():
    assert fuzzy.score("Ram", "श्याम") < 75
    assert fuzzy.score("Mohan Singh", "हरि सिंह") < 75
    assert fuzzy.score("Dinesh", "रमेश") < 75


def test_score_works_in_either_order_and_script():
    assert fuzzy.score("हरि सिंह", "Hari Singh") == fuzzy.score("Hari Singh", "हरि सिंह") == 100
    assert fuzzy.score("Hari Singh", "hari singh") == 100


def test_devanagari_queries_keep_the_devanagari_key():
    assert fuzzy.key_for("शन्कर") is fuzzy.match_key
    assert fuzzy.key_for("Shankar") is phonetic_key


def test_has_latin():
    assert has_latin("Ram")
    assert has_latin("राम R")
    assert not has_latin("राम 12")
    assert not has_latin("")
