"""Named-entity enrichment (Google Natural Language, faked) and the explicit-pair rule."""

from __future__ import annotations

import types

import pytest

from manuscript_digitizer.nlp import entities, run_nlp_pipeline

PERSON, LOCATION, OTHER = "PERSON", "LOCATION", "OTHER"


class FakeDocument:
    Type = types.SimpleNamespace(PLAIN_TEXT="plain")

    def __init__(self, **fields):
        self.__dict__.update(fields)


# Just the parts of google.cloud.language_v1 that entities.py touches.
FAKE_LANGUAGE_V1 = types.SimpleNamespace(
    types=types.SimpleNamespace(
        Document=FakeDocument,
        EncodingType=types.SimpleNamespace(UTF8="utf8"),
        Entity=types.SimpleNamespace(Type=types.SimpleNamespace(PERSON=PERSON, LOCATION=LOCATION)),
    )
)


class FakeLanguageClient:
    def __init__(self, found=(), error=None):
        self.found = found
        self.error = error
        self.requests = []

    def analyze_entities(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return types.SimpleNamespace(
            entities=[
                types.SimpleNamespace(name=f" {name} ", salience=sal, type_=kind)
                for name, kind, sal in self.found
            ]
        )


@pytest.fixture
def language(monkeypatch):
    monkeypatch.setattr(entities, "language_v1", FAKE_LANGUAGE_V1, raising=False)
    monkeypatch.setattr(entities, "_NLP_AVAILABLE", True)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "fake.json")


def test_without_client_returns_nothing():
    assert entities.extract_entities("राम", None) == {"persons": [], "locations": []}


def test_persons_and_locations(language):
    client = FakeLanguageClient(
        [("राम", PERSON, 0.6), ("आगरा", LOCATION, 0.3), ("बही", OTHER, 0.1)]
    )
    result = entities.extract_entities("राम###NEWLINE###आगरा", client)
    assert result == {
        "persons": [{"name": "राम", "salience": 0.6}],
        "locations": [{"name": "आगरा", "salience": 0.3}],
    }
    document = client.requests[0]["document"]
    assert document.content == "राम आगरा"
    assert document.language == "hi"


def test_blank_text_skips_the_api(language):
    client = FakeLanguageClient()
    assert entities.extract_entities("###NEWLINE###", client) == {"persons": [], "locations": []}
    assert client.requests == []


def test_api_failure_falls_back_to_regex(language, caplog):
    client = FakeLanguageClient(error=RuntimeError("quota"))
    assert entities.extract_entities("राम", client) == {"persons": [], "locations": []}
    assert "quota" in caplog.text


def test_entities_fill_gaps_left_by_the_rules(language):
    # No marker and no relation word: only NER can name the person and place.
    client = FakeLanguageClient([("गोविंद", PERSON, 0.9), ("मथुरा", LOCATION, 0.8)])
    (rec,) = run_nlp_pipeline("गोविंद मथुरा", nlp_client=client)
    assert rec.given_name == "गोविंद"
    assert rec.place == "मथुरा"
    assert rec.confidence == 0.92


def test_explicit_pair_names_father_and_son():
    recs = {r.given_name: r for r in run_nlp_pipeline("प्रा0 लक्ष्मण\nराम लड़का श्याम")}
    assert recs["राम"].relation == "पिता (श्याम का)"
    assert recs["श्याम"].relation == "लड़का (राम का/की)"
