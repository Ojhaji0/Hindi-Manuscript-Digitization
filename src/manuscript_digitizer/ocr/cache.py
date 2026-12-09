"""
SQLite cache of OCR results.

The key combines the image's MD5 hash, the OCR engine (``cache_id``) and the
preprocessing settings, so changing any of them produces a fresh OCR call
instead of a stale answer.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from typing import Optional

from ..config import get_settings
from ..preprocessing import DEFAULT_PARAMS

_DDL = """
CREATE TABLE IF NOT EXISTS ocr_results (
    cache_key  TEXT PRIMARY KEY,
    image_hash TEXT NOT NULL,
    backend    TEXT NOT NULL,
    ocr_text   TEXT NOT NULL,
    cached_at  REAL NOT NULL
)
"""


def default_cache_db() -> str:
    return str(get_settings().cache_db_path)


def _connect(db_path: Optional[str]) -> sqlite3.Connection:
    return sqlite3.connect(db_path or default_cache_db(), timeout=30)


def init_cache(db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute(_DDL)
        conn.commit()


def hash_file(image_path: str) -> str:
    h = hashlib.md5()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocessing_fingerprint(use_preprocessing: bool, params: Optional[dict]) -> str:
    if not use_preprocessing:
        return "raw"
    merged = {**DEFAULT_PARAMS, **(params or {})}
    digest = hashlib.md5(json.dumps(merged, sort_keys=True).encode("utf-8")).hexdigest()
    return f"pre:{digest[:12]}"


def make_cache_key(image_hash: str, backend_id: str, fingerprint: str) -> str:
    return f"{image_hash}|{backend_id}|{fingerprint}"


def cache_get(cache_key: str, db_path: Optional[str] = None) -> Optional[str]:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT ocr_text FROM ocr_results WHERE cache_key = ?", (cache_key,)
        ).fetchone()
    return row[0] if row else None


def cache_set(
    cache_key: str, image_hash: str, backend_id: str, text: str, db_path: Optional[str] = None
) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO ocr_results "
            "(cache_key, image_hash, backend, ocr_text, cached_at) VALUES (?, ?, ?, ?, ?)",
            (cache_key, image_hash, backend_id, text, time.time()),
        )
        conn.commit()


def cache_delete(cache_key: str, db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM ocr_results WHERE cache_key = ?", (cache_key,))
        conn.commit()
