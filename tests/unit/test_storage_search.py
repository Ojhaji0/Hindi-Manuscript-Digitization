"""SQLite storage and the search functions on top of it."""

from __future__ import annotations

import sqlite3

import pytest

from manuscript_digitizer import search, storage
from manuscript_digitizer.models import PersonRecord


def person(name, **kw) -> PersonRecord:
    defaults = {
        "given_name": name,
        "caste": "राजपूत",
        "place": "आगरा",
        "family_id": "F001",
        "relation": "स्वयं",
        "confidence": 0.85,
    }
    defaults.update(kw)
    return PersonRecord(**defaults)


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "test.db")
    storage.write_records(
        [
            person("राम", ritual_date_gregorian="1945-03-15", whose_ritual="राम", bahi_number="B1"),
            person("श्याम", relation="पिता (राम का)", ritual_date_gregorian="1960-01-01"),
            person("सीता", caste="ठाकुर", place="ग्वालियर", family_id="F002"),
            person("??", confidence=0.3, flagged=True, additional_info="unreadable"),
        ],
        file_name="image00001.jpg",
        folio_number="पन्ना 3",
        db_path=path,
    )
    storage.build_indexes(path)
    return path


def count(db, table):
    return storage.query(f"SELECT COUNT(*) AS n FROM {table}", db_path=db)[0]["n"]


class TestStorage:
    def test_document_row(self, db):
        (doc,) = storage.query("SELECT * FROM documents", db_path=db)
        assert doc["file_name"] == "image00001.jpg"
        assert doc["bahi_number"] == "B1"  # taken from the first record
        assert doc["folio_number"] == "पन्ना 3"
        assert doc["record_count"] == 4

    def test_rituals_only_for_records_with_ritual_info(self, db):
        assert count(db, "persons") == 4
        assert count(db, "rituals") == 2
        assert count(db, "locations") == 2

    def test_reprocessing_replaces_instead_of_duplicating(self, db):
        storage.write_records([person("मोहन")], file_name="image00001.jpg", db_path=db)
        assert count(db, "documents") == 1
        assert count(db, "persons") == 1
        assert count(db, "rituals") == 0

    def test_documents_are_independent(self, db):
        storage.write_records([person("मोहन")], file_name="image00002.jpg", db_path=db)
        assert count(db, "persons") == 5

    def test_failed_write_rolls_back(self, db, monkeypatch):
        def broken(conn, place):
            raise sqlite3.OperationalError("disk full")

        monkeypatch.setattr(storage, "_upsert_location", broken)
        with pytest.raises(sqlite3.OperationalError):
            storage.write_records([person("मोहन")], file_name="image00001.jpg", db_path=db)
        assert count(db, "persons") == 4  # the earlier rows survive

    def test_indexes_can_be_dropped_and_rebuilt(self, db):
        def index_names():
            rows = storage.query(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'",
                db_path=db,
            )
            return {r["name"] for r in rows}

        assert index_names() == set(storage.INDEX_NAMES)
        storage.drop_indexes(db)
        assert index_names() == set()
        storage.build_indexes(db)
        assert index_names() == set(storage.INDEX_NAMES)

    def test_default_path_comes_from_settings(self, isolated_settings):
        assert storage.default_db_path() == str(isolated_settings.db_path)


class TestSearch:
    def names(self, result):
        rows, elapsed = result
        assert elapsed >= 0
        return sorted(r["given_name"] for r in rows)

    def test_by_name_is_partial(self, db):
        assert self.names(search.search_by_name("रा", db)) == ["राम"]

    def test_by_caste(self, db):
        assert self.names(search.search_by_caste("ठाकुर", db)) == ["सीता"]

    def test_by_place(self, db):
        assert self.names(search.search_by_place("आगरा", db)) == ["??", "राम", "श्याम"]

    def test_by_date_range(self, db):
        assert self.names(search.search_by_date_range(1940, 1950, db)) == ["राम"]
        assert self.names(search.search_by_date_range(1900, 2000, db)) == ["राम", "श्याम"]

    def test_by_family(self, db):
        assert self.names(search.search_by_family("F002", db)) == ["सीता"]

    def test_by_relation(self, db):
        assert self.names(search.search_by_relation("पिता", db)) == ["श्याम"]

    def test_flagged(self, db):
        rows, _ = search.search_flagged(db)
        assert [(r["given_name"], r["additional_info"]) for r in rows] == [("??", "unreadable")]

    def test_results_include_source_document(self, db):
        rows, _ = search.search_by_name("राम", db)
        assert rows[0]["file_name"] == "image00001.jpg"
        assert rows[0]["ritual_date_gregorian"] == "1945-03-15"

    def test_stats(self, db):
        stats = search.get_stats(db)
        assert stats["documents"] == 1
        assert stats["persons"] == 4
        assert stats["dated_rituals"] == 2
        assert stats["unique_locations"] == 2
        assert stats["flagged_records"] == 1
        assert stats["avg_confidence"] == pytest.approx((0.85 * 3 + 0.3) / 4, abs=1e-3)

    def test_stats_on_empty_db(self, tmp_path):
        path = str(tmp_path / "empty.db")
        storage.init_db(path)
        assert search.get_stats(path)["avg_confidence"] == 0

    @pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
    def test_export(self, db, tmp_path, suffix):
        import pandas as pd

        rows, _ = search.search_by_place("आगरा", db)
        out = tmp_path / f"out{suffix}"
        search.export_rows(rows, str(out))
        df = pd.read_csv(out) if suffix == ".csv" else pd.read_excel(out)
        assert len(df) == 3
        assert "राम" in set(df["given_name"])
