"""
SQLite database layer for manuscript extraction results.

Schema:
  documents  – one row per processed image file
  persons    – one row per extracted individual
  rituals    – one row per ritual date/event linked to a person
  locations  – normalized unique place names

Indexes are built after bulk insert for maximum write speed,
then queried through the search module.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from typing import List, Optional, Sequence

from .config import get_settings
from .models import PersonRecord

logger = logging.getLogger(__name__)

INDEX_NAMES = [
    "idx_persons_name",
    "idx_persons_caste",
    "idx_persons_place",
    "idx_persons_family",
    "idx_persons_flagged",
    "idx_rituals_date",
    "idx_rituals_family",
    "idx_locations_name",
]


def default_db_path() -> str:
    return str(get_settings().db_path)


_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name       TEXT NOT NULL,
    bahi_number     TEXT,
    folio_number    TEXT,
    processed_at    REAL NOT NULL,
    record_count    INTEGER DEFAULT 0,
    UNIQUE(file_name)
);

CREATE TABLE IF NOT EXISTS locations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    UNIQUE(normalized_name)
);

CREATE TABLE IF NOT EXISTS persons (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id     INTEGER NOT NULL REFERENCES documents(id),
    individual_id   TEXT,
    given_name      TEXT,
    surname         TEXT,
    gender          TEXT,
    relation        TEXT,
    caste           TEXT,
    subcaste        TEXT,
    place           TEXT,
    family_id       TEXT,
    confidence      REAL DEFAULT 0.5,
    flagged         INTEGER DEFAULT 0,
    additional_info TEXT
);

CREATE TABLE IF NOT EXISTS rituals (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id            INTEGER NOT NULL REFERENCES documents(id),
    person_id              INTEGER NOT NULL REFERENCES persons(id),
    ritual_date_text       TEXT,
    ritual_date_gregorian  TEXT,
    whose_ritual           TEXT,
    family_id              TEXT
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_persons_name    ON persons(given_name);
CREATE INDEX IF NOT EXISTS idx_persons_caste   ON persons(caste);
CREATE INDEX IF NOT EXISTS idx_persons_place   ON persons(place);
CREATE INDEX IF NOT EXISTS idx_persons_family  ON persons(family_id);
CREATE INDEX IF NOT EXISTS idx_persons_flagged ON persons(flagged);
CREATE INDEX IF NOT EXISTS idx_rituals_date    ON rituals(ritual_date_gregorian);
CREATE INDEX IF NOT EXISTS idx_rituals_family  ON rituals(family_id);
CREATE INDEX IF NOT EXISTS idx_locations_name  ON locations(normalized_name);
"""


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    # Batch processing writes from several threads; wait for locks instead of failing.
    conn = sqlite3.connect(db_path or default_db_path(), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn:
        conn.executescript(_DDL)
        conn.commit()


def build_indexes(db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn:
        conn.executescript(_INDEXES)
        conn.commit()
    logger.debug("Database indexes built")


def drop_indexes(db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn:
        for name in INDEX_NAMES:
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.commit()


def _upsert_location(conn: sqlite3.Connection, place: str) -> None:
    if not place:
        return
    norm = place.strip().lower()
    conn.execute(
        "INSERT OR IGNORE INTO locations (name, normalized_name) VALUES (?, ?)",
        (place.strip(), norm),
    )


def write_records(
    records: Sequence[PersonRecord],
    file_name: str,
    bahi_number: str = "",
    folio_number: str = "",
    db_path: Optional[str] = None,
) -> int:
    """
    Store the records extracted from one image, replacing any earlier run.

    Re-processing a file deletes its previous persons and rituals first, so the
    database never holds duplicates. Everything happens in one transaction.
    Returns the document id.
    """
    init_db(db_path)
    if not bahi_number and records:
        bahi_number = records[0].bahi_number

    conn = _connect(db_path)
    try:
        with conn:  # commits on success, rolls back on error
            conn.execute(
                """INSERT INTO documents
                       (file_name, bahi_number, folio_number, processed_at, record_count)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(file_name) DO UPDATE SET
                       bahi_number  = excluded.bahi_number,
                       folio_number = excluded.folio_number,
                       processed_at = excluded.processed_at,
                       record_count = excluded.record_count""",
                (file_name, bahi_number, folio_number, time.time(), len(records)),
            )
            doc_id = conn.execute(
                "SELECT id FROM documents WHERE file_name = ?", (file_name,)
            ).fetchone()["id"]

            conn.execute("DELETE FROM rituals WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM persons WHERE document_id = ?", (doc_id,))

            for rec in records:
                _upsert_location(conn, rec.place)
                cursor = conn.execute(
                    """INSERT INTO persons
                       (document_id, individual_id, given_name, surname, gender,
                        relation, caste, subcaste, place, family_id,
                        confidence, flagged, additional_info)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        doc_id,
                        rec.individual_id,
                        rec.given_name,
                        rec.surname,
                        rec.gender,
                        rec.relation,
                        rec.caste,
                        rec.subcaste,
                        rec.place,
                        rec.family_id,
                        rec.confidence,
                        int(rec.flagged),
                        rec.additional_info,
                    ),
                )
                if rec.has_ritual:
                    conn.execute(
                        """INSERT INTO rituals
                           (document_id, person_id, ritual_date_text,
                            ritual_date_gregorian, whose_ritual, family_id)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            doc_id,
                            cursor.lastrowid,
                            rec.ritual_date_text,
                            rec.ritual_date_gregorian,
                            rec.whose_ritual,
                            rec.family_id,
                        ),
                    )
    finally:
        conn.close()

    logger.debug("Stored %d records for %s (document_id=%s)", len(records), file_name, doc_id)
    return int(doc_id)


def query(
    sql: str,
    params: tuple = (),
    db_path: Optional[str] = None,
) -> List[dict]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]
