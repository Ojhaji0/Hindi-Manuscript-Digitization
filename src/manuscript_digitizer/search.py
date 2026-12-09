"""
Search over the extracted genealogical records.

Every search returns ``(rows, elapsed_ms)`` so callers can report query latency.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from .storage import query

SearchResult = Tuple[List[dict], float]


def _run_query(sql: str, params: tuple = (), db_path: Optional[str] = None) -> SearchResult:
    t0 = time.perf_counter()
    rows = query(sql, params, db_path)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return rows, elapsed_ms


def search_by_name(name: str, db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.surname, p.gender, p.relation,
               p.caste, p.subcaste, p.place, p.family_id, p.confidence, p.flagged,
               r.ritual_date_gregorian, r.whose_ritual,
               d.file_name, d.bahi_number, d.folio_number
        FROM persons p
        LEFT JOIN rituals r ON r.person_id = p.id
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.given_name LIKE ?
        ORDER BY p.given_name
    """
    return _run_query(sql, (f"%{name}%",), db_path)


def search_by_caste(caste: str, db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.surname, p.gender, p.relation,
               p.caste, p.subcaste, p.place, p.family_id, p.confidence,
               r.ritual_date_gregorian, d.file_name
        FROM persons p
        LEFT JOIN rituals r ON r.person_id = p.id
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.caste LIKE ?
        ORDER BY p.caste, p.given_name
    """
    return _run_query(sql, (f"%{caste}%",), db_path)


def search_by_place(place: str, db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.surname, p.caste, p.relation,
               p.place, p.family_id, r.ritual_date_gregorian, d.file_name
        FROM persons p
        LEFT JOIN rituals r ON r.person_id = p.id
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.place LIKE ?
        ORDER BY p.place, p.given_name
    """
    return _run_query(sql, (f"%{place}%",), db_path)


def search_by_date_range(
    year_from: int, year_to: int, db_path: Optional[str] = None
) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.caste, p.place,
               r.ritual_date_gregorian, r.whose_ritual, r.family_id, d.file_name
        FROM rituals r
        JOIN persons p ON p.id = r.person_id
        JOIN documents d ON d.id = r.document_id
        WHERE r.ritual_date_gregorian BETWEEN ? AND ?
        ORDER BY r.ritual_date_gregorian
    """
    return _run_query(sql, (f"{year_from}-01-01", f"{year_to}-12-31"), db_path)


def search_by_family(family_id: str, db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.surname, p.gender, p.relation,
               p.caste, p.place, r.ritual_date_gregorian, d.file_name
        FROM persons p
        LEFT JOIN rituals r ON r.person_id = p.id
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.family_id = ?
        ORDER BY p.id
    """
    return _run_query(sql, (family_id,), db_path)


def search_by_relation(relation: str, db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.gender, p.relation,
               p.caste, p.place, p.family_id, d.file_name
        FROM persons p
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.relation LIKE ?
        ORDER BY p.relation, p.given_name
    """
    return _run_query(sql, (f"%{relation}%",), db_path)


def search_flagged(db_path: Optional[str] = None) -> SearchResult:
    sql = """
        SELECT p.individual_id, p.given_name, p.relation, p.confidence,
               p.additional_info, d.file_name
        FROM persons p
        LEFT JOIN documents d ON d.id = p.document_id
        WHERE p.flagged = 1
        ORDER BY p.confidence
    """
    return _run_query(sql, (), db_path)


def get_stats(db_path: Optional[str] = None) -> Dict[str, float]:
    t0 = time.perf_counter()

    def _scalar(sql: str):
        return query(sql, db_path=db_path)[0]["n"]

    stats = {
        "documents": _scalar("SELECT COUNT(*) AS n FROM documents"),
        "persons": _scalar("SELECT COUNT(*) AS n FROM persons"),
        "dated_rituals": _scalar(
            "SELECT COUNT(*) AS n FROM rituals WHERE ritual_date_gregorian != ''"
        ),
        "unique_locations": _scalar("SELECT COUNT(*) AS n FROM locations"),
        "flagged_records": _scalar("SELECT COUNT(*) AS n FROM persons WHERE flagged = 1"),
        "avg_confidence": round(_scalar("SELECT AVG(confidence) AS n FROM persons") or 0, 3),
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
