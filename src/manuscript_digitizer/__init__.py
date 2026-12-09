"""Hindi manuscript digitization: image preprocessing, OCR, entity extraction and search."""

__version__ = "0.1.0"

from .nlp import run_nlp_pipeline
from .ocr import detect_text
from .preprocessing import preprocess_image
from .storage import build_indexes, init_db, write_records

__all__ = [
    "__version__",
    "build_indexes",
    "detect_text",
    "init_db",
    "preprocess_image",
    "run_nlp_pipeline",
    "write_records",
]
