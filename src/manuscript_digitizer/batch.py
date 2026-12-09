"""
Batch processing engine for Hindi manuscript digitization.

Processes an entire folder of manuscript images end-to-end:
  OCR (with preprocessing + caching) → NLP extraction → SQLite database

Features:
  - Resume capability: skips images already marked successful in the processing log
  - Parallel Vision API calls (ThreadPoolExecutor, I/O-bound)
  - Per-image timing for benchmarking
  - Processing log CSV for audit trail
"""

from __future__ import annotations

import csv
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Set, Tuple

from .config import SUPPORTED_IMAGE_EXTENSIONS, get_settings
from .models import PersonRecord
from .nlp import run_nlp_pipeline
from .ocr import BackendArg, OCRBackend, detect_text, get_backend
from .storage import build_indexes, init_db, write_records

try:
    from google.cloud import language_v1

    _NLP_AVAILABLE = True
except ImportError:
    _NLP_AVAILABLE = False

logger = logging.getLogger(__name__)

LOG_FIELDS = [
    "file_name",
    "timestamp",
    "status",
    "records_extracted",
    "processing_time_sec",
    "error_message",
]


@dataclass
class ImageResult:
    file_name: str
    status: str  # success | empty | failed
    records_extracted: int = 0
    processing_time_sec: float = 0.0
    error_message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class BatchSummary:
    total: int = 0
    success: int = 0
    failed: int = 0
    empty: int = 0
    skipped: int = 0
    elapsed_sec: float = 0.0
    results: List[ImageResult] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return self.success + self.failed + self.empty

    @property
    def avg_sec_per_image(self) -> float:
        return round(self.elapsed_sec / self.processed, 3) if self.processed else 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def list_images(folder: str) -> List[str]:
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _load_completed(log_path: str) -> Set[str]:
    """Return filenames already processed successfully according to the log."""
    if not os.path.exists(log_path):
        return set()
    with open(log_path, newline="", encoding="utf-8") as f:
        return {row["file_name"] for row in csv.DictReader(f) if row.get("status") == "success"}


def _append_log(log_path: str, result: ImageResult) -> None:
    write_header = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: v for k, v in asdict(result).items() if k in LOG_FIELDS})


def make_nlp_client():
    if not (_NLP_AVAILABLE and get_settings().has_google_credentials):
        return None
    try:
        return language_v1.LanguageServiceClient()
    except Exception as exc:  # noqa: BLE001 - NLP API is optional, regex stages still run
        logger.warning("Google Natural Language client unavailable: %s", exc)
        return None


def make_hindu_calendar():
    try:
        from hindu_calendar import HinduCalendar

        return HinduCalendar(method="hindi", city="auto")
    except Exception:  # noqa: BLE001 - optional dependency
        return None


# ---------------------------------------------------------------------------
# Single image
# ---------------------------------------------------------------------------


def extract_from_image(
    image_path: str,
    file_name: Optional[str] = None,
    nlp_client=None,
    hc_instance=None,
    preprocess_params: Optional[dict] = None,
    use_preprocessing: bool = True,
    use_cache: bool = True,
    confidence_threshold: float = 0.5,
    backend: BackendArg = None,
) -> Tuple[str, List[PersonRecord]]:
    """
    OCR one image and extract its records without storing anything.

    Returns ``(raw_text, records)``; ``records`` is empty when no text was found.
    ``file_name`` overrides the name recorded on each record (uploads are saved
    under a temporary name).
    """
    file_name = file_name or os.path.basename(image_path)
    raw_text = detect_text(
        image_path,
        use_preprocessing=use_preprocessing,
        preprocess_params=preprocess_params,
        use_cache=use_cache,
        backend=backend,
    )
    if not raw_text.strip():
        return raw_text, []
    records = run_nlp_pipeline(
        raw_text,
        file_name=file_name,
        nlp_client=nlp_client,
        hc_instance=hc_instance,
        confidence_threshold=confidence_threshold,
    )
    return raw_text, records


def process_image(
    image_path: str,
    nlp_client=None,
    hc_instance=None,
    preprocess_params: Optional[dict] = None,
    use_preprocessing: bool = True,
    use_cache: bool = True,
    confidence_threshold: float = 0.5,
    db_path: Optional[str] = None,
    backend: Optional[OCRBackend] = None,
) -> ImageResult:
    start = time.perf_counter()
    file_name = os.path.basename(image_path)

    def _elapsed() -> float:
        return round(time.perf_counter() - start, 3)

    try:
        raw_text, records = extract_from_image(
            image_path,
            file_name=file_name,
            nlp_client=nlp_client,
            hc_instance=hc_instance,
            preprocess_params=preprocess_params,
            use_preprocessing=use_preprocessing,
            use_cache=use_cache,
            confidence_threshold=confidence_threshold,
            backend=backend,
        )
        if not raw_text.strip():
            return ImageResult(
                file_name, "empty", processing_time_sec=_elapsed(), error_message="No text detected"
            )

        write_records(records, file_name=file_name, db_path=db_path)
        return ImageResult(
            file_name, "success", records_extracted=len(records), processing_time_sec=_elapsed()
        )

    except Exception as exc:
        logger.exception("Failed to process %s", file_name)
        return ImageResult(
            file_name, "failed", processing_time_sec=_elapsed(), error_message=str(exc)[:300]
        )


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


def run_batch(
    image_folder: str,
    workers: Optional[int] = None,
    use_preprocessing: Optional[bool] = None,
    preprocess_params: Optional[dict] = None,
    use_cache: Optional[bool] = None,
    log_path: Optional[str] = None,
    db_path: Optional[str] = None,
    backend: BackendArg = None,
    on_result: Optional[Callable[[ImageResult, int, int], None]] = None,
) -> BatchSummary:
    """
    Process all supported images in ``image_folder``.

    Arguments left as ``None`` fall back to the application settings.
    ``on_result(result, index, total)`` is called after each image, which lets
    the CLI draw progress without this module printing anything.
    """
    settings = get_settings()
    workers = workers or settings.workers
    use_preprocessing = (
        settings.use_preprocessing if use_preprocessing is None else use_preprocessing
    )
    use_cache = settings.use_cache if use_cache is None else use_cache
    log_path = str(log_path or settings.processing_log_path)
    db_path = str(db_path or settings.db_path)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    # Fail fast on a missing credential or binary instead of once per image.
    engine = get_backend(backend)
    engine.check_available()
    init_db(db_path)

    all_images = list_images(image_folder)
    summary = BatchSummary(total=len(all_images))
    if not all_images:
        logger.warning("No supported images found in %s", image_folder)
        return summary

    done = _load_completed(log_path)
    to_process = [p for p in all_images if os.path.basename(p) not in done]
    summary.skipped = len(all_images) - len(to_process)
    logger.info(
        "Found %d images: %d already done, %d to process (workers=%d, ocr=%s)",
        len(all_images),
        summary.skipped,
        len(to_process),
        workers,
        engine.name,
    )
    if not to_process:
        return summary

    nlp_client = make_nlp_client()
    hc_instance = make_hindu_calendar()
    batch_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                process_image,
                path,
                nlp_client,
                hc_instance,
                preprocess_params,
                use_preprocessing,
                use_cache,
                settings.confidence_threshold,
                db_path,
                engine,
            )
            for path in to_process
        ]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            _append_log(log_path, result)
            summary.results.append(result)
            if result.status == "success":
                summary.success += 1
            elif result.status == "empty":
                summary.empty += 1
            else:
                summary.failed += 1
            if on_result:
                on_result(result, index, len(to_process))

    # Indexes are built after the bulk insert: faster writes, same query speed.
    build_indexes(db_path)
    summary.elapsed_sec = round(time.perf_counter() - batch_start, 2)
    logger.info(
        "Batch finished in %.2fs: %d ok, %d empty, %d failed",
        summary.elapsed_sec,
        summary.success,
        summary.empty,
        summary.failed,
    )
    return summary
