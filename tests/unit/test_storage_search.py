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

    def test_existing_database_gets_new_indexes(self, db):
        # A database made by an older version lacks indexes added later; create_all
        # alone would never add them because the tables already exist.
        storage.query("DROP INDEX idx_persons_document", db_path=db)
        storage.dispose_engines()  # a new process
        storage.init_db(db)
        rows = storage.query(
            "SELECT name FROM sqlite_master WHERE name = 'idx_persons_document'", db_path=db
        )
        assert rows == [{"name": "idx_persons_document"}]

    def test_family_ids_are_unique_across_pages(self, db):
        # Every page numbers its families from F001, so two pages share "F001".
        doc2 = storage.write_records(
            [person("मोहन"), person("सोहन", family_id="")], file_name="image00002.jpg", db_path=db
        )
        page1 = sorted(r["given_name"] for r in search.search_by_family("D1-F001", db)[0])
        page2 = [r["given_name"] for r in search.search_by_family(f"D{doc2}-F001", db)[0]]
        assert page1 == ["??", "राम", "श्याम"]
        assert page2 == ["मोहन"]
        assert search.search_by_family("F001", db)[0] == []
        (no_family,) = storage.query(
            "SELECT family_id FROM persons WHERE given_name = 'सोहन'", db_path=db
        )
        assert no_family["family_id"] == ""

    def test_rituals_carry_the_stored_family_id(self, db):
        rows = storage.query("SELECT DISTINCT family_id FROM rituals", db_path=db)
        assert rows == [{"family_id": "D1-F001"}]

    def test_reprocessing_keeps_the_family_id(self, db):
        storage.write_records([person("राम")], file_name="image00001.jpg", db_path=db)
        assert [r["given_name"] for r in search.search_by_family("D1-F001", db)[0]] == ["राम"]

    def test_old_page_local_family_ids_are_migrated(self, db):
        # Version 1.0.0 stored the NLP's per-page ids as they were.
        storage.query("UPDATE persons SET family_id = substr(family_id, 4)", db_path=db)
        storage.query("UPDATE rituals SET family_id = substr(family_id, 4)", db_path=db)
        assert search.search_by_family("D1-F002", db)[0] == []

        for _ in range(2):  # a new process each time; the second run changes nothing
            storage.dispose_engines()
            storage.init_db(db)
            assert [r["given_name"] for r in search.search_by_family("D1-F002", db)[0]] == ["सीता"]
        rituals = storage.query("SELECT DISTINCT family_id FROM rituals", db_path=db)
        assert rituals == [{"family_id": "D1-F001"}]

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
        assert self.names(search.search_by_family("D1-F002", db)) == ["सीता"]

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


class TestDatabaseUrl:
    def test_path_becomes_sqlite_url(self):
        assert storage.database_url("x/y.db") == "sqlite:///x/y.db"

    def test_url_is_kept(self):
        url = "postgresql+psycopg://u:p@h/db"
        assert storage.database_url(url) == url

    def test_default_is_settings_file(self, isolated_settings):
        assert storage.database_url() == f"sqlite:///{isolated_settings.db_path}"

    def test_database_url_setting_wins(self, monkeypatch, tmp_path):
        from manuscript_digitizer.config import get_settings

        monkeypatch.setenv("MANUSCRIPT_DATABASE_URL", f"sqlite:///{tmp_path / 'other.db'}")
        get_settings.cache_clear()
        storage.write_records([person("राम")], file_name="a.jpg")
        assert (tmp_path / "other.db").exists()

    def test_engines_are_cached(self, db):
        assert storage.get_engine(db) is storage.get_engine(db)

    def test_foreign_keys_cascade(self, db):
        storage.query("DELETE FROM documents", db_path=db)
        assert count(db, "persons") == 0
        assert count(db, "rituals") == 0


class TestFindPersons:
    def names(self, rows):
        return sorted(r["given_name"] for r in rows)

    def test_no_filters_returns_all_with_total(self, db):
        rows, total = search.find_persons(db_path=db)
        assert total == 4
        assert self.names(rows) == ["??", "राम", "श्याम", "सीता"]

    def test_filters_combine(self, db):
        rows, total = search.find_persons(
            search.PersonFilters(caste="राजपूत", year_from=1950), db_path=db
        )
        assert (self.names(rows), total) == (["श्याम"], 1)

    def test_year_to_only(self, db):
        rows, _ = search.find_persons(search.PersonFilters(year_to=1950), db_path=db)
        assert self.names(rows) == ["राम"]

    def test_name_matches_surname_case_insensitively(self, tmp_path):
        path = str(tmp_path / "n.db")
        storage.write_records(
            [person("Ram", surname="Singh"), person("मोहन")], file_name="a.jpg", db_path=path
        )
        rows, _ = search.find_persons(search.PersonFilters(name="SINGH"), db_path=path)
        assert self.names(rows) == ["Ram"]

    def test_like_wildcards_are_literal(self, db):
        _, total = search.find_persons(search.PersonFilters(name="%"), db_path=db)
        assert total == 0

    def test_flagged_and_gender_and_document(self, db):
        flagged, _ = search.find_persons(search.PersonFilters(flagged=True), db_path=db)
        assert self.names(flagged) == ["??"]
        unflagged, _ = search.find_persons(search.PersonFilters(flagged=False), db_path=db)
        assert len(unflagged) == 3
        rows, _ = search.find_persons(search.PersonFilters(gender="स्त्री"), db_path=db)
        assert rows == []
        doc_id = storage.query("SELECT id FROM documents", db_path=db)[0]["id"]
        _, total = search.find_persons(search.PersonFilters(document_id=doc_id), db_path=db)
        assert total == 4

    def test_family_and_relation(self, db):
        rows, _ = search.find_persons(
            search.PersonFilters(family_id="D1-F001", relation="पिता", place=" आगरा "), db_path=db
        )
        assert self.names(rows) == ["श्याम"]

    def test_pagination(self, db):
        first, total = search.find_persons(limit=3, db_path=db)
        rest, _ = search.find_persons(limit=3, offset=3, db_path=db)
        assert (len(first), len(rest), total) == (3, 1, 4)


class TestFuzzySearch:
    def test_spelling_variant(self, db):
        rows, elapsed = search.fuzzy_search("रम", threshold=60, db_path=db)
        assert rows[0]["given_name"] == "राम"
        assert rows[0]["file_name"] == "image00001.jpg"
        assert elapsed >= 0

    def test_full_name_match(self, tmp_path):
        path = str(tmp_path / "f.db")
        storage.write_records(
            [person("राम", surname="सिंह"), person("शंकर")], file_name="a.jpg", db_path=path
        )
        rows, _ = search.fuzzy_search("रामसिंघ", threshold=80, db_path=path)
        assert [r["given_name"] for r in rows] == ["राम"]
        rows, _ = search.fuzzy_search("शन्कर", db_path=path)
        assert rows[0]["score"] == 100

    def test_no_match(self, db):
        assert search.fuzzy_search("xyz", db_path=db)[0] == []

    def test_roman_script(self, tmp_path):
        path = str(tmp_path / "r.db")
        storage.write_records(
            [person("हरि", surname="सिंह"), person("मोहन", surname="सिंह"), person("श्याम")],
            file_name="a.jpg",
            db_path=path,
        )
        rows, _ = search.fuzzy_search("Hari Singh", db_path=path)
        assert [(r["given_name"], r["score"]) for r in rows] == [("हरि", 100)]
        rows, _ = search.fuzzy_search("shyaam", db_path=path)
        assert [r["given_name"] for r in rows] == ["श्याम"]


class TestLookups:
    def test_get_person(self, db):
        rows, _ = search.search_by_name("राम", db)
        person_row = search.get_person(rows[0]["person_id"], db)
        assert person_row["given_name"] == "राम"
        assert search.get_person(999, db) is None

    def test_documents(self, db):
        rows, total = search.list_documents(db_path=db)
        assert total == 1
        doc = search.get_document(rows[0]["id"], db)
        assert doc["file_name"] == "image00001.jpg"
        assert len(doc["persons"]) == 4
        assert search.get_document(999, db) is None
