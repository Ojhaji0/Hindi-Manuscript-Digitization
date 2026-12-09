"""
Search over the extracted genealogical records.

The ``search_by_*`` functions back the CLI and return ``(rows, elapsed_ms)`` so
callers can report query latency. ``find_persons`` and ``fuzzy_search`` back
the web API and the Streamlit app.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import Select, func, select
from sqlalchemy.sql.elements import ColumnElement

from . import fuzzy
from .orm import Document, Location, Person, Ritual
from .storage import get_engine

SearchResult = Tuple[List[dict], float]

# Columns every person result carries, in display order.
_PERSON_COLUMNS = (
    Person.id.label("person_id"),
    Person.individual_id,
    Person.given_name,
    Person.surname,
    Person.gender,
    Person.relation,
    Person.caste,
    Person.subcaste,
    Person.place,
    Person.family_id,
    Person.confidence,
    Person.flagged,
    Person.additional_info,
    Ritual.ritual_date_text,
    Ritual.ritual_date_gregorian,
    Ritual.whose_ritual,
    Document.id.label("document_id"),
    Document.file_name,
    Document.bahi_number,
    Document.folio_number,
)

_DOCUMENT_COLUMNS = (
    Document.id,
    Document.file_name,
    Document.bahi_number,
    Document.folio_number,
    Document.processed_at,
    Document.record_count,
)


def _person_select(*columns: Any) -> Select[Any]:
    return (
        select(*(columns or _PERSON_COLUMNS))
        .select_from(Person)
        .outerjoin(Ritual, Ritual.person_id == Person.id)
        .outerjoin(Document, Document.id == Person.document_id)
    )


def _rows(stmt: Select[Any], db_path: Optional[str]) -> List[dict]:
    with get_engine(db_path).connect() as conn:
        return [dict(row) for row in conn.execute(stmt).mappings()]


def _run(stmt: Select[Any], db_path: Optional[str] = None) -> SearchResult:
    t0 = time.perf_counter()
    rows = _rows(stmt, db_path)
    return rows, round((time.perf_counter() - t0) * 1000, 2)


def _year_bounds(year_from: int, year_to: int) -> Tuple[str, str]:
    return f"{year_from:04d}-01-01", f"{year_to:04d}-12-31"


# ---------------------------------------------------------------------------
# Single-filter searches (CLI)
# ---------------------------------------------------------------------------


def search_by_name(name: str, db_path: Optional[str] = None) -> SearchResult:
    stmt = (
        _person_select()
        .where(Person.given_name.contains(name, autoescape=True))
        .order_by(Person.given_name)
    )
    return _run(stmt, db_path)


def search_by_caste(caste: str, db_path: Optional[str] = None) -> SearchResult:
    stmt = (
        _person_select()
        .where(Person.caste.contains(caste, autoescape=True))
        .order_by(Person.caste, Person.given_name)
    )
    return _run(stmt, db_path)


def search_by_place(place: str, db_path: Optional[str] = None) -> SearchResult:
    stmt = (
        _person_select()
        .where(Person.place.contains(place, autoescape=True))
        .order_by(Person.place, Person.given_name)
    )
    return _run(stmt, db_path)


def search_by_date_range(
    year_from: int, year_to: int, db_path: Optional[str] = None
) -> SearchResult:
    low, high = _year_bounds(year_from, year_to)
    stmt = (
        _person_select()
        .where(Ritual.ritual_date_gregorian.between(low, high))
        .order_by(Ritual.ritual_date_gregorian)
    )
    return _run(stmt, db_path)


def search_by_family(family_id: str, db_path: Optional[str] = None) -> SearchResult:
    stmt = _person_select().where(Person.family_id == family_id).order_by(Person.id)
    return _run(stmt, db_path)


def search_by_relation(relation: str, db_path: Optional[str] = None) -> SearchResult:
    stmt = (
        _person_select()
        .where(Person.relation.contains(relation, autoescape=True))
        .order_by(Person.relation, Person.given_name)
    )
    return _run(stmt, db_path)


def search_flagged(db_path: Optional[str] = None) -> SearchResult:
    stmt = _person_select().where(Person.flagged == 1).order_by(Person.confidence)
    return _run(stmt, db_path)


# ---------------------------------------------------------------------------
# Combined filters and fuzzy search (API and UI)
# ---------------------------------------------------------------------------


@dataclass
class PersonFilters:
    """Filters for ``find_persons``; every one that is set must match."""

    name: Optional[str] = None  # substring of "given_name surname", case-insensitive
    caste: Optional[str] = None
    place: Optional[str] = None
    relation: Optional[str] = None
    family_id: Optional[str] = None
    gender: Optional[str] = None
    flagged: Optional[bool] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    document_id: Optional[int] = None

    def conditions(self) -> List[ColumnElement[bool]]:
        conds: List[ColumnElement[bool]] = []
        if self.name and self.name.strip():
            full_name = (
                func.coalesce(Person.given_name, "") + " " + func.coalesce(Person.surname, "")
            )
            conds.append(full_name.icontains(self.name.strip(), autoescape=True))
        for column, value in (
            (Person.caste, self.caste),
            (Person.place, self.place),
            (Person.relation, self.relation),
        ):
            if value and value.strip():
                conds.append(column.icontains(value.strip(), autoescape=True))
        if self.family_id:
            conds.append(Person.family_id == self.family_id)
        if self.gender:
            conds.append(Person.gender == self.gender)
        if self.flagged is not None:
            conds.append(Person.flagged == int(self.flagged))
        if self.year_from is not None or self.year_to is not None:
            low, high = _year_bounds(self.year_from or 1, self.year_to or 9999)
            conds.append(Ritual.ritual_date_gregorian.between(low, high))
        if self.document_id is not None:
            conds.append(Person.document_id == self.document_id)
        return conds


def find_persons(
    filters: Optional[PersonFilters] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Tuple[List[dict], int]:
    """Persons matching every given filter. Returns ``(page_rows, total_count)``."""
    conds = (filters or PersonFilters()).conditions()
    page = _person_select().where(*conds).order_by(Person.id).limit(limit).offset(offset)
    total = _person_select(func.count(Person.id)).where(*conds)
    with get_engine(db_path).connect() as conn:
        rows = [dict(row) for row in conn.execute(page).mappings()]
        count = conn.execute(total).scalar_one()
    return rows, count


def fuzzy_search(
    name: str,
    threshold: float = 75.0,
    limit: int = 50,
    db_path: Optional[str] = None,
) -> SearchResult:
    """
    Persons whose name is spelled like ``name``, best match first.

    Tolerates spacing, nukta, vowel length, half-nasal and ब/व, श/स spelling
    differences (see ``fuzzy.match_key``). A person matches on the given name
    or on the full name. Each row gets a ``score`` from 0 to 100.
    """
    t0 = time.perf_counter()
    with get_engine(db_path).connect() as conn:
        # Score each distinct spelling once, then fetch only the people who match.
        pairs = conn.execute(select(Person.given_name, Person.surname).distinct()).all()
        candidates: Dict[Tuple[str, str], Sequence[str]] = {
            (given or "", surname or ""): (given or "", f"{given or ''} {surname or ''}")
            for given, surname in pairs
        }
        scores = dict(
            fuzzy.best_matches(name, candidates, threshold=threshold, limit=len(candidates))
        )
        rows: List[dict] = []
        if scores:
            givens = sorted({given for given, _ in scores})
            people = conn.execute(
                select(Person.id, Person.given_name, Person.surname).where(
                    func.coalesce(Person.given_name, "").in_(givens)
                )
            ).all()
            ranked = sorted(
                (
                    (scores[(g or "", s or "")], pid)
                    for pid, g, s in people
                    if (g or "", s or "") in scores
                ),
                key=lambda item: (-item[0], item[1]),
            )[:limit]
            if ranked:
                found = conn.execute(
                    _person_select().where(Person.id.in_([pid for _, pid in ranked]))
                ).mappings()
                by_id = {row["person_id"]: dict(row) for row in found}
                rows = [{**by_id[pid], "score": value} for value, pid in ranked if pid in by_id]
    return rows, round((time.perf_counter() - t0) * 1000, 2)


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def get_person(person_id: int, db_path: Optional[str] = None) -> Optional[dict]:
    rows = _rows(_person_select().where(Person.id == person_id), db_path)
    return rows[0] if rows else None


def list_documents(
    limit: int = 50, offset: int = 0, db_path: Optional[str] = None
) -> Tuple[List[dict], int]:
    rows = _rows(
        select(*_DOCUMENT_COLUMNS).order_by(Document.id).limit(limit).offset(offset), db_path
    )
    with get_engine(db_path).connect() as conn:
        total = conn.execute(select(func.count(Document.id))).scalar_one()
    return rows, total


def get_document(document_id: int, db_path: Optional[str] = None) -> Optional[dict]:
    """A document with all of its persons, or ``None``."""
    found = _rows(select(*_DOCUMENT_COLUMNS).where(Document.id == document_id), db_path)
    if not found:
        return None
    persons, _ = find_persons(
        PersonFilters(document_id=document_id), limit=100_000, db_path=db_path
    )
    return {**found[0], "persons": persons}


def get_stats(db_path: Optional[str] = None) -> Dict[str, float]:
    t0 = time.perf_counter()
    with get_engine(db_path).connect() as conn:

        def scalar(stmt: Select[Any]) -> Any:
            return conn.execute(stmt).scalar()

        stats = {
            "documents": scalar(select(func.count(Document.id))),
            "persons": scalar(select(func.count(Person.id))),
            "dated_rituals": scalar(
                select(func.count(Ritual.id)).where(Ritual.ritual_date_gregorian != "")
            ),
            "unique_locations": scalar(select(func.count(Location.id))),
            "flagged_records": scalar(select(func.count(Person.id)).where(Person.flagged == 1)),
            "avg_confidence": round(scalar(select(func.avg(Person.confidence))) or 0, 3),
        }
    stats["query_time_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return stats


def export_rows(rows: List[dict], path: str) -> None:
    """Write rows to .xlsx or .csv depending on the file extension."""
    import pandas as pd

    df = pd.DataFrame(rows)
    if path.lower().endswith(".csv"):
        df.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(path, index=False, engine="openpyxl")
