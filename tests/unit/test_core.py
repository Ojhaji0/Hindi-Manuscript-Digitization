"""Models, settings, metrics and logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from manuscript_digitizer.config import Settings, get_settings
from manuscript_digitizer.logging_config import JsonFormatter, setup_logging
from manuscript_digitizer.metrics import character_error_rate, levenshtein, precision_recall_f1
from manuscript_digitizer.models import FIELD_LABELS, PersonRecord


class TestPersonRecord:
    def test_round_trip_through_labels(self):
        rec = PersonRecord(given_name="राम", place="आगरा", confidence=0.8, flagged=True)
        data = rec.to_dict()
        assert data["Given Name"] == "राम"
        assert data["From Which Place"] == "आगरा"
        assert PersonRecord.from_dict(data) == rec

    def test_attribute_names_and_unknown_keys(self):
        rec = PersonRecord.from_dict({"given_name": "सीता", "_NEEDS_REVIEW": True})
        assert rec.given_name == "सीता"
        assert rec.to_dict(labels=False)["given_name"] == "सीता"

    def test_every_field_has_a_label(self):
        assert set(PersonRecord().to_dict(labels=False)) == set(FIELD_LABELS)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, False),
            ({"ritual_date_text": "चैत सुदी 5"}, True),
            ({"ritual_date_gregorian": "1928-03-17"}, True),
            ({"whose_ritual": "राम"}, True),
        ],
    )
    def test_has_ritual(self, kwargs, expected):
        assert PersonRecord(**kwargs).has_ritual is expected


class TestSettings:
    def test_paths_derive_from_data_dir(self, isolated_settings, tmp_path):
        data = tmp_path / "data"
        assert isolated_settings.data_dir == data
        assert isolated_settings.db_path == data / "manuscripts.db"
        assert isolated_settings.cache_db_path == data / "ocr_cache.db"
        assert data.is_dir()  # created on load

    def test_explicit_path_overrides_default(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MANUSCRIPT_DB_PATH", str(tmp_path / "other.db"))
        assert Settings().db_path == tmp_path / "other.db"

    def test_env_values_are_validated(self, monkeypatch):
        monkeypatch.setenv("MANUSCRIPT_WORKERS", "0")
        with pytest.raises(ValidationError):
            Settings()
        monkeypatch.setenv("MANUSCRIPT_WORKERS", "8")
        monkeypatch.setenv("MANUSCRIPT_OCR_BACKEND", "abbyy")
        with pytest.raises(ValidationError):
            Settings()

    def test_dotenv_file_is_read(self, tmp_path):
        (tmp_path / ".env").write_text("MANUSCRIPT_WORKERS=7\n", encoding="utf-8")
        assert Settings().workers == 7

    def test_credentials_are_exported_for_google_clients(self, monkeypatch, tmp_path):
        key = tmp_path / "key.json"
        monkeypatch.setenv("MANUSCRIPT_GOOGLE_CREDENTIALS", str(key))
        settings = Settings()
        assert settings.has_google_credentials
        import os

        assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(key)

    def test_no_credentials(self, isolated_settings):
        assert not isolated_settings.has_google_credentials

    def test_get_settings_is_cached(self):
        assert get_settings() is get_settings()


class TestMetrics:
    @pytest.mark.parametrize(
        ("a", "b", "distance"),
        [
            ("", "", 0),
            ("राम", "राम", 0),
            ("राम", "रामू", 1),
            ("kitten", "sitting", 3),
            ("", "ab", 2),
        ],
    )
    def test_levenshtein(self, a, b, distance):
        assert levenshtein(a, b) == distance
        assert levenshtein(b, a) == distance

    def test_cer(self):
        assert character_error_rate("abcd", "abcf") == 0.25
        assert character_error_rate(" abc ", "abc") == 0.0
        assert character_error_rate("", "") == 0.0
        assert character_error_rate("", "x") == 1.0

    def test_precision_recall_f1(self):
        assert precision_recall_f1(8, 2, 2) == {"precision": 0.8, "recall": 0.8, "f1": 0.8}
        assert precision_recall_f1(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


class TestLogging:
    def test_json_formatter_includes_extras(self):
        record = logging.makeLogRecord(
            {"name": "x", "levelname": "INFO", "msg": "done %s", "args": ("राम",), "image": "a.jpg"}
        )
        payload = json.loads(JsonFormatter().format(record))
        assert payload["message"] == "done राम"
        assert payload["image"] == "a.jpg"
        assert payload["level"] == "INFO"

    def test_json_formatter_includes_exception(self):
        try:
            raise ValueError("bad")
        except ValueError:
            import sys

            record = logging.makeLogRecord({"msg": "failed", "exc_info": sys.exc_info()})
        assert "ValueError: bad" in json.loads(JsonFormatter().format(record))["exc_info"]

    @pytest.mark.parametrize("json_format", [True, False])
    def test_setup_logging_replaces_handlers(self, json_format):
        root = logging.getLogger()
        saved = root.handlers[:], root.level
        try:
            setup_logging("debug", json_format=json_format)
            assert len(root.handlers) == 1
            assert root.level == logging.DEBUG
            assert isinstance(root.handlers[0].formatter, JsonFormatter) is json_format
            assert logging.getLogger("google").level == logging.WARNING
        finally:
            root.handlers[:], root.level = saved[0], saved[1]


def test_package_exports_version():
    import manuscript_digitizer

    assert manuscript_digitizer.__version__
    assert Path(manuscript_digitizer.__file__).parent.name == "manuscript_digitizer"
