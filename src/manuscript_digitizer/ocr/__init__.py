"""
OCR layer with pluggable engines.

  google     Google Cloud Vision document text detection (default, best on handwriting)
  tesseract  Tesseract 5, free and offline (needs the ``hin`` language model)

Add an engine by subclassing ``OCRBackend`` and registering it in ``service.py``.
"""

from .base import OCRBackend
from .cache import cache_delete, hash_file, init_cache, make_cache_key, preprocessing_fingerprint
from .service import (
    BACKENDS,
    BackendArg,
    detect_text,
    detect_text_batch,
    encode_for_ocr,
    get_backend,
)

__all__ = [
    "BACKENDS",
    "BackendArg",
    "OCRBackend",
    "cache_delete",
    "detect_text",
    "detect_text_batch",
    "encode_for_ocr",
    "get_backend",
    "hash_file",
    "init_cache",
    "make_cache_key",
    "preprocessing_fingerprint",
]
