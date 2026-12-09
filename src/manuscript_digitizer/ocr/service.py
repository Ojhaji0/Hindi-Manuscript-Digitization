"""
OCR entry points: preprocessing, engine selection and result caching.

``detect_text`` is what the rest of the package calls. The engine comes from
``MANUSCRIPT_OCR_BACKEND`` unless one is passed in explicitly.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Dict, List, Optional, Union

import cv2

from ..config import get_settings
from ..exceptions import ConfigurationError, OCRError
from ..preprocessing import preprocess_image
from .base import OCRBackend
from .cache import (
    cache_get,
    cache_set,
    default_cache_db,
    hash_file,
    init_cache,
    make_cache_key,
    preprocessing_fingerprint,
)

logger = logging.getLogger(__name__)

BACKENDS = ("google", "tesseract")
BackendArg = Union[str, OCRBackend, None]


@lru_cache(maxsize=None)
def _build_backend(name: str) -> OCRBackend:
    settings = get_settings()
    if name == "google":
        from .google_vision import GoogleVisionBackend

        return GoogleVisionBackend(max_attempts=settings.ocr_max_retries)
    if name == "tesseract":
        from .tesseract import TesseractBackend

        return TesseractBackend(lang=settings.tesseract_lang, cmd=settings.tesseract_cmd)
    raise ConfigurationError(f"Unknown OCR backend '{name}'. Choose one of: {', '.join(BACKENDS)}")


def get_backend(backend: BackendArg = None) -> OCRBackend:
    """Resolve a backend instance from a name, an instance, or the configured default."""
    if isinstance(backend, OCRBackend):
        return backend
    return _build_backend((backend or get_settings().ocr_backend).lower())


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
        raise OCRError(f"Could not encode preprocessed image: {image_path}")
    return encoded.tobytes()


def detect_text(
    image_path: str,
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
    use_cache: bool = True,
    cache_db: Optional[str] = None,
    backend: BackendArg = None,
) -> str:
    """
    Extract text from a manuscript image.

    Steps:
      1. Build a cache key from the image hash, engine and preprocessing settings.
      2. On a cache hit, return the stored text (no preprocessing, no OCR call).
      3. Otherwise preprocess (grayscale → denoise → binarize → deskew → crop),
         run the OCR engine and store the result.
    """
    engine = get_backend(backend)
    cache_db = cache_db or default_cache_db()

    key = image_hash = ""
    if use_cache:
        init_cache(cache_db)
        image_hash = hash_file(image_path)
        key = make_cache_key(
            image_hash,
            engine.cache_id,
            preprocessing_fingerprint(use_preprocessing, preprocess_params),
        )
        cached = cache_get(key, cache_db)
        if cached is not None:
            logger.debug("OCR cache hit for %s", image_path)
            return cached

    image_bytes = encode_for_ocr(image_path, use_preprocessing, preprocess_params)
    started = time.perf_counter()
    text = engine.recognize(image_bytes)
    logger.debug(
        "%s returned %d chars for %s in %.2fs",
        engine.name,
        len(text),
        image_path,
        time.perf_counter() - started,
    )

    if use_cache:
        cache_set(key, image_hash, engine.cache_id, text, cache_db)
    return text


def detect_text_batch(
    image_paths: List[str],
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
    use_cache: bool = True,
    cache_db: Optional[str] = None,
    max_workers: int = 4,
    backend: BackendArg = None,
) -> Dict[str, str]:
    """OCR several images in parallel. Returns ``{image_path: text}``."""
    engine = get_backend(backend)
    results: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                detect_text, path, use_preprocessing, preprocess_params, use_cache, cache_db, engine
            ): path
            for path in image_paths
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return results
