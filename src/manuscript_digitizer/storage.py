"""
Database layer for manuscript extraction results, built on SQLAlchemy 2.0.

The models live in ``orm.py``. Every function here takes an optional ``db``
argument, which is either a SQLite file path or a full SQLAlchemy URL such as
``postgresql+psycopg://user:pass@host/db``. Left out, it falls back to
``MANUSCRIPT_DATABASE_URL`` and then to the SQLite file in the data folder.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

from sqlalchemy import Engine, String, cast, create_engine, delete, event, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from .config import get_settings
from .models import PersonRecord
from .orm import INDEXES, Base, Document, Location, Person, Ritual

logger = logging.getLogger(__name__)

INDEX_NAMES = [str(index.name) for index in INDEXES]

_engines: Dict[str, Engine] = {}
_initialized: Set[str] = set()  # database URLs whose schema this process has checked
_engines_lock = threading.Lock()


def default_db_path() -> str:
    return str(get_settings().db_path)


def database_url(db: Optional[str] = None) -> str:
    """Turn a file path, a URL or nothing into a SQLAlchemy URL."""
    if db and "://" in db:
        return db
    if db:
        return f"sqlite:///{db}"
    settings = get_settings()
    return settings.database_url or f"sqlite:///{settings.db_path}"


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine(db: Optional[str] = None) -> Engine:
    """Return a cached engine for ``db``."""
    url = database_url(db)
    with _engines_lock:
        engine = _engines.get(url)
        if engine is None:
            if url.startswith("sqlite"):
                # One short-lived connection per unit of work: batch threads each
                # get their own, and no file handle stays open between calls.
                engine = create_engine(
                    url,
                    poolclass=NullPool,
                    connect_args={"timeout": 30, "check_same_thread": False},
                )
                event.listen(engine, "connect", _sqlite_pragmas)
            else:
                engine = create_engine(url, pool_pre_ping=True)
            _engines[url] = engine
    return engine


def dispose_engines() -> None:
    """Close every cached engine (tests and app shutdown)."""
    with _engines_lock:
        for engine in _engines.values():
            engine.dispose()
        _engines.clear()
        _initialized.clear()


@contextmanager
def session_scope(db: Optional[str] = None) -> Iterator[Session]:
    """A session that commits on success and rolls back on any error."""
    with Session(get_engine(db), expire_on_commit=False) as session, session.begin():
        yield session


def init_db(db_path: Optional[str] = None) -> None:
    """
    Create any missing tables and indexes.

    ``create_all`` adds indexes only together with a new table, so indexes added in a
    later version are created here for existing databases too. Checked once per
    database per process, because every write calls this.
    """
    url = database_url(db_path)
    if url in _initialized:
        return
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)
    build_indexes(db_path)
    _migrate_family_ids(engine)
    _initialized.add(url)


def global_family_id(document_id: int, family_id: str) -> str:
    """
    The stored family id: the NLP numbers families per page (F001, F002, ...), so the
    database prefixes the document id ("D12-F003") to tell one page's family from
    another's.
    """
    return f"D{document_id}-{family_id}" if family_id else ""


def _migrate_family_ids(engine: Engine) -> None:
    """
    Databases written by 1.0.0 hold page-local family ids ("F003"). Prefix them with
    their document id. Stored ids start with "D", so this runs only once.
    """
    with engine.begin() as conn:
        migrated = 0
        for model in (Person, Ritual):
            new_id = literal("D") + cast(model.document_id, String) + literal("-") + model.family_id
            result = conn.execute(
                update(model)
                .where(model.family_id.like("F%"), model.document_id.is_not(None))
                .values(family_id=new_id)
            )
            migrated += result.rowcount or 0
    if migrated:
        logger.info("Prefixed %d family ids with their document id", migrated)


def build_indexes(db_path: Optional[str] = None) -> None:
    engine = get_engine(db_path)
    for index in INDEXES:
        index.create(engine, checkfirst=True)
    logger.debug("Database indexes built")


def drop_indexes(db_path: Optional[str] = None) -> None:
    engine = get_engine(db_path)
    for index in INDEXES:
        index.drop(engine, checkfirst=True)


def normalize_place(place: str) -> str:
    return place.strip().lower()


def _upsert_location(session: Session, place: str) -> None:
    """Insert a place once; concurrent writers may race, so conflicts are ignored."""
    if not place or not place.strip():
        return
    values = {"name": place.strip(), "normalized_name": normalize_place(place)}
    dialect = session.get_bind().dialect.name
    if dialect == "sqlite":
        session.execute(sqlite_insert(Location).values(**values).on_conflict_do_nothing())
    elif dialect == "postgresql":
        session.execute(pg_insert(Location).values(**values).on_conflict_do_nothing())
    else:  # pragma: no cover - other databases are not part of the test matrix
        exists = session.scalar(
            select(Location.id).where(Location.normalized_name == values["normalized_name"])
        )
        if exists is None:
            session.add(Location(**values))


def _person_row(rec: PersonRecord, document_id: int) -> Person:
    family_id = global_family_id(document_id, rec.family_id)
    person = Person(
        document_id=document_id,
        individual_id=rec.individual_id,
        given_name=rec.given_name,
        surname=rec.surname,
        gender=rec.gender,
        relation=rec.relation,
        caste=rec.caste,
        subcaste=rec.subcaste,
        place=rec.place,
        family_id=family_id,
        confidence=rec.confidence,
        flagged=int(rec.flagged),
        additional_info=rec.additional_info,
    )
    if rec.has_ritual:
        person.rituals.append(
            Ritual(
                ritual_date_text=rec.ritual_date_text,
                ritual_date_gregorian=rec.ritual_date_gregorian,
                whose_ritual=rec.whose_ritual,
                family_id=family_id,
                document_id=document_id,
            )
        )
    return person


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

    with session_scope(db_path) as session:
        doc = session.scalar(select(Document).where(Document.file_name == file_name))
        if doc is None:
            doc = Document(file_name=file_name, processed_at=time.time())
            session.add(doc)
        else:
            session.execute(delete(Ritual).where(Ritual.document_id == doc.id))
            session.execute(delete(Person).where(Person.document_id == doc.id))
            session.expire(doc, ["persons"])
        doc.bahi_number = bahi_number
        doc.folio_number = folio_number
        doc.processed_at = time.time()
        doc.record_count = len(records)
        session.flush()

        for rec in records:
            _upsert_location(session, rec.place)
            session.add(_person_row(rec, doc.id))
        doc_id = doc.id

    logger.debug("Stored %d records for %s (document_id=%s)", len(records), file_name, doc_id)
    return doc_id


def query(
    sql: str,
    params: tuple = (),
    db_path: Optional[str] = None,
) -> List[dict]:
    """
    Run one raw SQL statement in the driver's parameter style (``?`` for SQLite).

    Returns the rows as dicts; statements without rows are committed and return ``[]``.
    """
    with get_engine(db_path).begin() as conn:
        result = conn.exec_driver_sql(sql, params)
        if not result.returns_rows:
            return []
        return [dict(row) for row in result.mappings()]
