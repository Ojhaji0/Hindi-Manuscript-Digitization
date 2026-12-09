"""
OCR module: Google Cloud Vision API wrapper with hash-based response caching.

Caching avoids redundant API calls when re-processing images (debugging,
re-runs). Responses are stored in a local SQLite file keyed by the MD5 hash of
the original image (path set by ``MANUSCRIPT_CACHE_DB_PATH``).
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from typing import Dict, List, Optional

import cv2

try:
    from google.cloud import vision
    _VISION_AVAILABLE = True
except ImportError:
    _VISION_AVAILABLE = False

from .config import get_settings
from .preprocessing import preprocess_image

logger = logging.getLogger(__name__)


def _default_cache_db() -> str:
    return str(get_settings().cache_db_path)


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _connect_cache(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path, timeout=30)


def init_cache(db_path: Optional[str] = None) -> None:
    with closing(_connect_cache(db_path or _default_cache_db())) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS ocr_cache (
                   image_hash TEXT PRIMARY KEY,
                   ocr_text   TEXT NOT NULL,
                   cached_at  REAL NOT NULL
               )"""
        )
        conn.commit()


def hash_file(image_path: str) -> str:
    h = hashlib.md5()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_get(image_hash: str, db_path: Optional[str] = None) -> Optional[str]:
    with closing(_connect_cache(db_path or _default_cache_db())) as conn:
        row = conn.execute(
            "SELECT ocr_text FROM ocr_cache WHERE image_hash = ?", (image_hash,)
        ).fetchone()
    return row[0] if row else None


def cache_set(image_hash: str, text: str, db_path: Optional[str] = None) -> None:
    with closing(_connect_cache(db_path or _default_cache_db())) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO ocr_cache (image_hash, ocr_text, cached_at) VALUES (?, ?, ?)",
            (image_hash, text, time.time()),
        )
        conn.commit()


def cache_delete(image_hash: str, db_path: Optional[str] = None) -> None:
    with closing(_connect_cache(db_path or _default_cache_db())) as conn:
        conn.execute("DELETE FROM ocr_cache WHERE image_hash = ?", (image_hash,))
        conn.commit()


# ---------------------------------------------------------------------------
# OCR core
# ---------------------------------------------------------------------------

def call_vision_api(image_bytes: bytes) -> str:
    if not _VISION_AVAILABLE:
        raise RuntimeError("google-cloud-vision is not installed.")
    if not get_settings().has_google_credentials:
        raise RuntimeError(
            "Google credentials are not configured. Set GOOGLE_APPLICATION_CREDENTIALS "
            "or MANUSCRIPT_GOOGLE_CREDENTIALS."
        )

    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_bytes)
    context = vision.ImageContext(language_hints=["hi"])
    response = client.document_text_detection(image=image, image_context=context)

    if response.error.message:
        raise RuntimeError(f"Vision API error: {response.error.message}")

    if response.text_annotations:
        return response.text_annotations[0].description
    return ""


def encode_for_ocr(
    image_path: str,
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
) -> bytes:
    """Return the bytes sent to the OCR engine, preprocessed or raw."""
    if not use_preprocessing:
        with open(image_path, "rb") as f:
            return f.read()
    processed = preprocess_image(image_path, params=preprocess_params)
    ok, encoded = cv2.imencode(".png", processed)
    if not ok:
        raise RuntimeError(f"Could not encode preprocessed image: {image_path}")
    return encoded.tobytes()


def detect_text(
    image_path: str,
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
    use_cache: bool = True,
    cache_db: Optional[str] = None,
) -> str:
    """
    Extract text from a manuscript image using Google Cloud Vision.

    Steps:
      1. Hash original file for cache lookup.
      2. If cache hit, return stored text immediately (avoids API call).
      3. Optionally preprocess the image (grayscale → denoise → binarize → deskew → crop).
      4. Call Vision API on preprocessed bytes.
      5. Store result in cache.

    Returns raw OCR text string.
    """
    cache_db = cache_db or _default_cache_db()
    init_cache(cache_db)

    image_hash = hash_file(image_path)

    if use_cache:
        cached = cache_get(image_hash, cache_db)
        if cached is not None:
            logger.debug("OCR cache hit for %s", image_path)
            return cached

    image_bytes = encode_for_ocr(image_path, use_preprocessing, preprocess_params)
    started = time.perf_counter()
    text = call_vision_api(image_bytes)
    logger.debug("Vision API returned %d chars for %s in %.2fs",
                 len(text), image_path, time.perf_counter() - started)

    if use_cache:
        cache_set(image_hash, text, cache_db)

    return text


def detect_text_batch(
    image_paths: List[str],
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
    use_cache: bool = True,
    cache_db: Optional[str] = None,
    max_workers: int = 4,
) -> Dict[str, str]:
    """
    Process multiple images in parallel using a thread pool.
    Returns dict mapping image_path -> ocr_text.
    """
    results: Dict[str, str] = {}

    def _process(path: str):
        return path, detect_text(
            path,
            use_preprocessing=use_preprocessing,
            preprocess_params=preprocess_params,
            use_cache=use_cache,
            cache_db=cache_db,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process, p) for p in image_paths]
        for future in as_completed(futures):
            path, text = future.result()
            results[path] = text

    return results
