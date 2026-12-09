"""Family trees rebuilt from the relations the NLP writes."""

from __future__ import annotations

import json

import pytest

from manuscript_digitizer import family_tree, storage
from manuscript_digitizer.demo import SAMPLE_PAGES, load_demo_data
from manuscript_digitizer.family_tree import build_tree, parse_relation
from manuscript_digitizer.models import PersonRecord
from manuscript_digitizer.nlp import run_nlp_pipeline

FOLIO_3 = SAMPLE_PAGES["demo/bahi-12-folio-3.txt"]


def person(name: str, relation: str = "स्वयं", gender: str = "पुरुष", **kw) -> PersonRecord:
    return PersonRecord(given_name=name, relation=relation, gender=gender, **kw)


def links(tree, kind=None):
    """Links as (source name, target name, kind, label), for readable asserts."""
    names = {p.id: p.name for p in tree.people}
    return {
        (names[link.source], names[link.target], link.kind, link.label)
        for link in tree.links
        if kind is None or link.kind == kind
    }


def generations(tree):
    return {p.name: p.generation for p in tree.people}


@pytest.mark.parametrize(
    "relation, expected",
    [
        ("पिता (हरि सिंह का/की)", ("पिता", "हरि सिंह")),
        ("भाई (राम का)", ("भाई", "राम")),
        ("हरि सिंह की पत्नी", ("पत्नी", "हरि सिंह")),
        ("मोहन  सिंह का बेटा", ("बेटा", "मोहन सिंह")),
        ("सीता देवी के पति", ("पति", "सीता देवी")),
        ("स्वयं", None),
        ("अभिभावक", None),
        ("उल्लेखित (शेष)", None),
        ("पिता", None),
        ("", None),
    ],
)
def test_parse_relation(relation, expected):
    assert parse_relation(relation) == expected


def test_sample_page_tree():
    tree = build_tree(run_nlp_pipeline(FOLIO_3))
    assert links(tree, "parent") == {
        ("गोपाल सिंह", "मोहन सिंह", "parent", ""),  # दादा of हरि = पिता of मोहन
        ("मोहन सिंह", "हरि सिंह", "parent", ""),
    }
    assert links(tree, "spouse") == {("हरि सिंह", "सीता देवी", "spouse", "")}
    # राम कुमार's brothers have no named father, so they are joined to him directly.
    assert {(a, b) for a, b, *_ in links(tree, "sibling")} == {
        ("राम कुमार", "श्याम लाल"),
        ("राम कुमार", "विजय"),
    }
    # हरि सिंह is in two entries (son and husband) but is one person.
    assert [p.name for p in tree.people].count("हरि सिंह") == 1
    assert generations(tree)["गोपाल सिंह"] == 0
    assert generations(tree)["हरि सिंह"] == generations(tree)["सीता देवी"] == 2
    assert tree.generations == 3


def test_text_rendering():
    text = build_tree(run_nlp_pipeline(FOLIO_3)).to_text()
    assert text.splitlines() == [
        "गोपाल सिंह",
        "└── मोहन सिंह",
        "    └── हरि सिंह ⚭ सीता देवी",
        "राम कुमार  (भाई: श्याम लाल, विजय)",
    ]


def test_long_line_resolves_to_parents():
    tree = build_tree(
        [
            person("अमर"),
            person("बल", "पिता (अमर का/की)"),
            person("चंद", "दादा (अमर का/की)"),
            person("धर्म", "परदादा (अमर का/की)"),
        ]
    )
    assert links(tree) == {
        ("धर्म", "चंद", "parent", ""),
        ("चंद", "बल", "parent", ""),
        ("बल", "अमर", "parent", ""),
    }
    assert generations(tree) == {"धर्म": 0, "चंद": 1, "बल": 2, "अमर": 3}


def test_grandfather_without_father_stays_a_relative():
    tree = build_tree([person("अमर"), person("चंद", "दादा (अमर का/की)")])
    assert links(tree) == {("चंद", "अमर", "relative", "दादा")}
    assert generations(tree) == {"चंद": 0, "अमर": 2}


def test_brothers_share_the_father():
    tree = build_tree(
        [
            person("अमर"),
            person("बल", "पिता (अमर का/की)"),
            person("कमल", "भाई (अमर का/की)"),
            person("गोपाल", "भाई (कमल का/की)"),
        ]
    )
    assert links(tree, "parent") == {
        ("बल", "अमर", "parent", ""),
        ("बल", "कमल", "parent", ""),
        ("बल", "गोपाल", "parent", ""),
    }
    assert not links(tree, "sibling")
    assert len({generations(tree)[n] for n in ("अमर", "कमल", "गोपाल")}) == 1


def test_children_and_other_relatives():
    tree = build_tree(
        [
            person("अमर"),
            person("उमा", "बेटी (अमर का/की)", "स्त्री"),
            person("राजू", "लड़का (अमर का/की)"),
            person("मनोहर", "मामा (अमर का/की)"),
            person("रानी", "पतोह (अमर का/की)", "स्त्री"),
            person("नंद", "पोता (अमर का/की)"),
        ]
    )
    assert links(tree, "parent") == {
        ("अमर", "उमा", "parent", ""),
        ("अमर", "राजू", "parent", ""),
    }
    assert links(tree, "relative") == {
        ("मनोहर", "अमर", "relative", "मामा"),
        ("अमर", "रानी", "relative", "पतोह"),
        ("अमर", "नंद", "relative", "दादा"),
    }
    g = generations(tree)
    assert g["मनोहर"] == g["अमर"] - 1
    assert g["उमा"] == g["राजू"] == g["रानी"] == g["अमर"] + 1
    assert g["नंद"] == g["अमर"] + 2


def test_mother_does_not_carry_the_line():
    # With a mother and a father known, the grandfather goes above the father.
    tree = build_tree(
        [
            person("अमर"),
            person("गौरी", "माता (अमर का/की)", "स्त्री"),
            person("बल", "पिता (अमर का/की)"),
            person("चंद", "दादा (अमर का/की)"),
        ]
    )
    assert ("चंद", "बल", "parent", "") in links(tree)


def test_names_are_matched_after_whitespace_cleanup_and_orphans_skipped():
    tree = build_tree(
        [
            person("हरि", surname="सिंह"),
            person("सीता देवी", "हरि  सिंह की पत्नी", "स्त्री"),
            person("कुछ पाठ", "उल्लेखित (शेष)", ""),
            person(""),
        ]
    )
    assert sorted(p.name for p in tree.people) == ["सीता देवी", "हरि सिंह"]
    assert links(tree) == {("हरि सिंह", "सीता देवी", "spouse", "")}


def test_self_reference_and_empty_input():
    assert build_tree([]).people == []
    assert build_tree([]).generations == 0
    tree = build_tree([person("अमर", "पिता (अमर का/की)")])
    assert tree.links == []


def test_dot_output():
    dot = build_tree(run_nlp_pipeline(FOLIO_3)).to_dot()
    assert dot.startswith("digraph family {") and dot.endswith("}")
    assert dot.count("->") == 5
    assert 'label="हरि सिंह", fillcolor="#dbe8f7"' in dot
    assert 'label="सीता देवी", fillcolor="#f9dde6"' in dot
    assert "rank=same" in dot


def test_dot_escapes_quotes():
    dot = build_tree([person('राम "बड़े"'), person("श्याम", 'भाई (राम "बड़े" का)')]).to_dot()
    assert 'label="राम \\"बड़े\\""' in dot


def test_to_dict_is_json_ready():
    data = build_tree(run_nlp_pipeline(FOLIO_3)).to_dict()
    assert json.loads(json.dumps(data, ensure_ascii=False)) == data
    assert data["generations"] == 3
    assert {"id", "name", "gender", "generation", "person_ids"} <= set(data["people"][0])


# ---------------------------------------------------------------------------
# From the database
# ---------------------------------------------------------------------------


@pytest.fixture
def demo_db(isolated_settings):
    storage.init_db()
    return load_demo_data()


def test_tree_for_document_joins_entries(demo_db):
    tree = family_tree.tree_for_document(demo_db[0])
    assert tree is not None
    assert ("हरि सिंह", "सीता देवी", "spouse", "") in links(tree)
    hari = next(p for p in tree.people if p.name == "हरि सिंह")
    assert len(hari.person_ids) == 2  # stored once as son, once as husband


def test_tree_for_document_one_family(demo_db):
    whole = family_tree.tree_for_document(demo_db[0])
    one = family_tree.tree_for_document(demo_db[0], family_id=f"D{demo_db[0]}-F007")
    assert one is not None and whole is not None
    assert {p.name for p in one.people} == {"राम कुमार", "श्याम लाल", "विजय"}
    assert len(one.people) < len(whole.people)


def test_tree_for_family_and_missing(demo_db):
    tree = family_tree.tree_for_family(f"D{demo_db[1]}-F003")
    assert tree is not None and tree.generations == 3
    assert family_tree.tree_for_family("D999-F001") is None
    assert family_tree.tree_for_document(999) is None
