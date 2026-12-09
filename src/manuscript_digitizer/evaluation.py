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
import sqlite3
import time
from typing import Any, Dict, List, Optional

from .batch import list_images
from .exceptions import DataError
from .metrics import precision_recall_f1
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

BENCHMARK_QUERIES = [
    ("Name search", "SELECT * FROM persons WHERE given_name LIKE ?", ("%राम%",)),
    ("Caste filter", "SELECT * FROM persons WHERE caste = ?", ("राजपूत",)),
    ("Place filter", "SELECT * FROM persons WHERE place LIKE ?", ("%आगरा%",)),
    (
        "Date range",
        "SELECT * FROM rituals WHERE ritual_date_gregorian BETWEEN ? AND ?",
        ("1900-01-01", "1950-12-31"),
    ),
    ("Family lookup", "SELECT * FROM persons WHERE family_id = ?", ("F001",)),
    ("Relation search", "SELECT * FROM persons WHERE relation LIKE ?", ("%पिता%",)),
]


def _time_queries(db_path: str, runs: int) -> Dict[str, float]:
    times = {}
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA cache_size = -2000")
    for label, sql, params in BENCHMARK_QUERIES:
        conn.execute(sql, params).fetchall()  # warm-up
        start = time.perf_counter()
        for _ in range(runs):
            conn.execute(sql, params).fetchall()
        times[label] = round((time.perf_counter() - start) * 1000 / runs, 4)
    conn.close()
    return times


def benchmark_queries(runs: int = 100, db_path: Optional[str] = None) -> dict:
    """Average latency per query without indexes (full scan) and with indexes."""
    db_path = db_path or default_db_path()
    logger.info("Dropping indexes for baseline measurement")
    drop_indexes(db_path)
    before = _time_queries(db_path, runs)
    logger.info("Rebuilding indexes")
    build_indexes(db_path)
    after = _time_queries(db_path, runs)

    rows: List[Dict[str, Any]] = []
    for label, _, _ in BENCHMARK_QUERIES:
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
    return {"runs": runs, "queries": rows, "avg_reduction_pct": avg}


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
