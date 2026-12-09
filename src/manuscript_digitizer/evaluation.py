"""
Accuracy evaluation and performance benchmarking.

  evaluate_accuracy   – compares pipeline output against ground-truth JSON files;
                        field-level precision / recall / F1 and record accuracy.
                        With ``compare_baseline`` it runs a raw-image pass and a
                        preprocessed pass and reports the difference.
  benchmark_queries   – query latency with and without database indexes
                        (indexes are really dropped, then rebuilt).
  benchmark_inference – OCR latency with and without the response cache.

All functions return plain dicts; presentation is the CLI's job.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .batch import list_images
from .exceptions import DataError
from .metrics import character_error_rate, precision_recall_f1
from .nlp import run_nlp_pipeline
from .ocr import (
    BackendArg,
    cache_delete,
    detect_text,
    get_backend,
    hash_file,
    init_cache,
    make_cache_key,
    preprocessing_fingerprint,
)
from .storage import build_indexes, default_db_path, drop_indexes

logger = logging.getLogger(__name__)

EVALUATED_FIELDS = [
    "Given Name",
    "Relation",
    "Caste",
    "From Which Place",
    "Date of Ritual (Gregorian)",
    "Gender",
]


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


def _normalize(s: str) -> str:
    return " ".join(str(s).strip().split()).lower()


def _full_name(record: dict) -> str:
    """Given name plus surname: the pipeline splits a known surname off, annotators may not."""
    return " ".join(p for p in (record.get("Given Name", ""), record.get("Surname", "")) if p)


def _with_full_name(record: dict) -> dict:
    return {**record, "Given Name": _full_name(record)}


def load_ground_truth(ground_truth_dir: str) -> List[dict]:
    """Load every ``*.json`` annotation file (TEMPLATE.json is skipped)."""
    samples = []
    for name in sorted(os.listdir(ground_truth_dir)):
        if not name.endswith(".json") or name.upper() == "TEMPLATE.JSON":
            continue
        with open(os.path.join(ground_truth_dir, name), encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("file_name", name)
        samples.append(data)
    return samples


def _run_accuracy_pass(
    samples: List[dict],
    image_folder: Optional[str],
    use_preprocessing: bool,
    preprocess_params: Optional[dict],
    backend: BackendArg = None,
) -> dict:
    field_counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in EVALUATED_FIELDS}
    total_truth = total_predicted = perfect_matches = 0
    cers: List[float] = []

    for gt in samples:
        file_name = gt["file_name"]
        truth_records = [_with_full_name(r) for r in gt.get("records", [])]
        total_truth += len(truth_records)

        # When an image folder is given, OCR is re-run so that preprocessing
        # choices actually affect the result; otherwise the stored text is used.
        ocr_text = ""
        img_path = os.path.join(image_folder, file_name) if image_folder else ""
        if img_path and os.path.exists(img_path):
            ocr_text = detect_text(
                img_path,
                use_preprocessing=use_preprocessing,
                preprocess_params=preprocess_params,
                backend=backend,
            )
            if gt.get("ocr_text"):
                # Line breaks and spacing are layout, not recognition errors.
                cers.append(character_error_rate(_normalize(gt["ocr_text"]), _normalize(ocr_text)))
        if not ocr_text:
            ocr_text = gt.get("ocr_text", "")
        if not ocr_text:
            logger.warning("No OCR text for %s, skipping", file_name)
            continue

        predicted = [
            _with_full_name(r.to_dict()) for r in run_nlp_pipeline(ocr_text, file_name=file_name)
        ]
        total_predicted += len(predicted)

        matched = set()
        for pred in predicted:
            pred_name = _normalize(pred.get("Given Name", ""))
            best = next(
                (
                    i
                    for i, tr in enumerate(truth_records)
                    if i not in matched and _normalize(tr.get("Given Name", "")) == pred_name
                ),
                None,
            )
            if best is None:
                # A person who is not in the truth: every value it carries is spurious.
                for f in EVALUATED_FIELDS:
                    if pred.get(f, ""):
                        field_counts[f]["fp"] += 1
                continue

            matched.add(best)
            truth = truth_records[best]
            all_correct = True
            for f in EVALUATED_FIELDS:
                truth_val = truth.get(f, "")
                pred_val = pred.get(f, "")
                if not truth_val:
                    continue  # not annotated: neither right nor wrong
                if _normalize(pred_val) == _normalize(truth_val):
                    field_counts[f]["tp"] += 1
                    continue
                all_correct = False
                field_counts[f]["fn"] += 1  # the true value was not found
                if pred_val:
                    field_counts[f]["fp"] += 1  # and a wrong one was given instead
            if all_correct:
                perfect_matches += 1

        for i, truth in enumerate(truth_records):
            if i not in matched:
                for f in EVALUATED_FIELDS:
                    if truth.get(f, ""):
                        field_counts[f]["fn"] += 1

    per_field = {f: precision_recall_f1(**field_counts[f]) for f in EVALUATED_FIELDS}
    # Average only over fields the ground truth actually annotates; a field with
    # no true values has no meaningful F1 and would drag the mean towards zero.
    scored = [f for f in EVALUATED_FIELDS if field_counts[f]["tp"] + field_counts[f]["fn"] > 0]
    macro_f1 = sum(per_field[f]["f1"] for f in scored) / len(scored) if scored else 0.0
    return {
        "record_accuracy": round(perfect_matches / total_truth, 4) if total_truth else 0.0,
        "macro_f1": round(macro_f1, 4),
        "scored_fields": scored,
        "per_field": per_field,
        "total_truth": total_truth,
        "total_predicted": total_predicted,
        "perfect_matches": perfect_matches,
        # Mean character error rate of the OCR text, when OCR was re-run on images
        # and the ground truth holds the true text.
        "cer": round(sum(cers) / len(cers), 4) if cers else None,
    }


def evaluate_accuracy(
    ground_truth_dir: str,
    image_folder: Optional[str] = None,
    use_preprocessing: bool = True,
    preprocess_params: Optional[dict] = None,
    compare_baseline: bool = False,
    backend: BackendArg = None,
) -> dict:
    """
    Evaluate extraction accuracy against ground-truth JSON files.

    Returns ``{"passes": {label: metrics}, "improvement_pct": float | None}``.
    With ``compare_baseline`` (needs ``image_folder``) two passes run: one on
    raw images and one with the preprocessing pipeline.
    """
    samples = load_ground_truth(ground_truth_dir)
    if not samples:
        raise DataError(f"No ground-truth JSON files found in {ground_truth_dir}")

    if compare_baseline:
        if not image_folder:
            raise DataError("compare_baseline needs image_folder to re-run OCR")
        logger.info("Running baseline pass (no preprocessing)")
        baseline = _run_accuracy_pass(samples, image_folder, False, None, backend)
        logger.info("Running optimized pass (with preprocessing)")
        optimized = _run_accuracy_pass(samples, image_folder, True, preprocess_params, backend)
        base, opt = baseline["record_accuracy"], optimized["record_accuracy"]
        improvement = round((opt - base) / base * 100, 1) if base > 0 else None
        return {
            "passes": {
                "Baseline (no preprocessing)": baseline,
                "Optimized (with preprocessing)": optimized,
            },
            "improvement_pct": improvement,
        }

    label = "With preprocessing" if use_preprocessing else "No preprocessing"
    result = _run_accuracy_pass(
        samples, image_folder, use_preprocessing, preprocess_params, backend
    )
    return {"passes": {label: result}, "improvement_pct": None}


# ---------------------------------------------------------------------------
# Query benchmark
# ---------------------------------------------------------------------------


# The searches the CLI, the API and the web app run, as they run them (with the
# ritual join, pagination and total count).
def _benchmark_queries(db_path: str) -> List[Tuple[str, Callable[[], Any]]]:
    from . import search
    from .storage import global_family_id

    def persons(**filters: Any) -> Callable[[], Any]:
        return lambda: search.find_persons(search.PersonFilters(**filters), db_path=db_path)

    first_doc = search.list_documents(limit=1, db_path=db_path)[0]
    doc_id = first_doc[0]["id"] if first_doc else 1
    family = global_family_id(doc_id, "F001")
    return [
        ("Name contains", persons(name="राम")),
        ("Caste + place", persons(caste="राजपूत", place="आगरा")),
        ("Family lookup", lambda: search.search_by_family(family, db_path=db_path)),
        ("Rituals in one year", persons(year_from=1945, year_to=1945)),
        ("Review queue", persons(flagged=True)),
        ("Document with persons", lambda: search.get_document(doc_id, db_path=db_path)),
        ("Dashboard stats", lambda: search.get_stats(db_path=db_path)),
    ]


def _time_queries(queries: List[Tuple[str, Callable[[], Any]]], runs: int) -> Dict[str, float]:
    times = {}
    for label, run in queries:
        run()  # warm-up
        start = time.perf_counter()
        for _ in range(runs):
            run()
        times[label] = round((time.perf_counter() - start) * 1000 / runs, 4)
    return times


def benchmark_queries(runs: int = 100, db_path: Optional[str] = None) -> dict:
    """Average latency of each search without indexes (indexes dropped) and with them."""
    db_path = db_path or default_db_path()
    queries = _benchmark_queries(db_path)
    logger.info("Dropping indexes for baseline measurement")
    drop_indexes(db_path)
    before = _time_queries(queries, runs)
    logger.info("Rebuilding indexes")
    build_indexes(db_path)
    after = _time_queries(queries, runs)

    rows: List[Dict[str, Any]] = []
    for label, _ in queries:
        b, a = before[label], after[label]
        rows.append(
            {
                "query": label,
                "before_ms": b,
                "after_ms": a,
                "reduction_pct": round((b - a) / b * 100, 1) if b > 0 else 0.0,
            }
        )
    avg = round(sum(r["reduction_pct"] for r in rows) / len(rows), 1)
    total_before, total_after = sum(before.values()), sum(after.values())
    return {
        "runs": runs,
        "queries": rows,
        "avg_reduction_pct": avg,
        "total_reduction_pct": round((total_before - total_after) / total_before * 100, 1)
        if total_before
        else 0.0,
    }


# ---------------------------------------------------------------------------
# Inference benchmark
# ---------------------------------------------------------------------------


def benchmark_inference(
    image_folder: str,
    runs: int = 3,
    max_images: int = 10,
    cache_db: Optional[str] = None,
    backend: BackendArg = None,
) -> dict:
    """
    OCR latency without the cache (entry deleted, API called) and with it.
    Uses up to ``max_images`` images from the folder.
    """
    images = list_images(image_folder)[:max_images]
    if not images:
        raise DataError(f"No supported images found in {image_folder}")
    engine = get_backend(backend)
    engine.check_available()
    init_cache(cache_db)
    fingerprint = preprocessing_fingerprint(True, None)

    rows: List[Dict[str, Any]] = []
    for img_path in images:
        key = make_cache_key(hash_file(img_path), engine.cache_id, fingerprint)

        cold = []
        for _ in range(runs):
            cache_delete(key, cache_db)
            t0 = time.perf_counter()
            detect_text(img_path, use_cache=True, cache_db=cache_db, backend=engine)
            cold.append((time.perf_counter() - t0) * 1000)

        warm = []
        for _ in range(runs):
            t0 = time.perf_counter()
            detect_text(img_path, use_cache=True, cache_db=cache_db, backend=engine)
            warm.append((time.perf_counter() - t0) * 1000)

        avg_cold = round(sum(cold) / runs, 2)
        avg_warm = round(sum(warm) / runs, 2)
        rows.append(
            {
                "image": os.path.basename(img_path),
                "no_cache_ms": avg_cold,
                "with_cache_ms": avg_warm,
                "speedup_pct": round((avg_cold - avg_warm) / avg_cold * 100, 1)
                if avg_cold
                else 0.0,
            }
        )

    avg_cold = round(sum(r["no_cache_ms"] for r in rows) / len(rows), 2)
    avg_warm = round(sum(r["with_cache_ms"] for r in rows) / len(rows), 2)
    return {
        "runs": runs,
        "images": rows,
        "avg_no_cache_ms": avg_cold,
        "avg_with_cache_ms": avg_warm,
        "speedup_pct": round((avg_cold - avg_warm) / avg_cold * 100, 1) if avg_cold else 0.0,
    }
