"""
Reproducible benchmark suite: one command, fixed seed, results as JSON and Markdown.

Everything runs on synthetic pages (see ``synthetic.py``), so anyone can repeat it:

  nlp      extraction F1 on clean ledger text (no OCR)
  ocr      Tesseract on rendered pages with scan defects, raw vs preprocessed:
           character error rate and extraction F1
  queries  query latency with and without indexes on a database of synthetic records,
           and fuzzy name search latency
  cache    OCR latency with and without the result cache
  batch    throughput of the batch processor with 1 worker and with N workers

The OCR sections need Tesseract with the Hindi model, a Devanagari font and Pillow
with libraqm; the Docker image's ``benchmark`` target has all three. Without them
those sections are reported as skipped and the rest still runs.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from . import __version__, search
from .batch import run_batch
from .config import get_settings
from .evaluation import EVALUATED_FIELDS, benchmark_inference, benchmark_queries, evaluate_accuracy
from .exceptions import ConfigurationError
from .nlp import run_nlp_pipeline
from .ocr import OCRBackend
from .ocr.service import _build_backend
from .ocr.tesseract import TesseractBackend
from .storage import dispose_engines, write_records
from .synthetic import DEGRADATIONS, generate_pages, render_page, write_ground_truth

logger = logging.getLogger(__name__)

DEVANAGARI_FONTS = [
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/Nirmala.ttc",
]
FUZZY_PROBES = ["रामकुमार", "शन्कर लाल", "बिजय सिंह", "सिता देवी", "गोपल"]


@dataclass
class BenchmarkConfig:
    seed: int = 7
    nlp_pages: int = 500
    ocr_pages: int = 25
    db_pages: int = 5000
    query_runs: int = 50
    workers: int = 4
    font_path: Optional[str] = None

    @classmethod
    def quick(cls) -> BenchmarkConfig:
        """Small sizes for a fast check; the numbers are noisier."""
        return cls(nlp_pages=40, ocr_pages=4, db_pages=200, query_runs=5, workers=2)


def find_devanagari_font() -> Optional[str]:
    return next((f for f in DEVANAGARI_FONTS if os.path.exists(f)), None)


def ocr_unavailable_reason(font_path: Optional[str], engine: OCRBackend) -> Optional[str]:
    """``None`` when the OCR sections can run, otherwise why they cannot."""
    try:
        engine.check_available()
    except ConfigurationError as exc:
        return f"OCR engine not usable: {exc}"
    if not font_path:
        return "no Devanagari font found"
    if not _has_raqm():
        return "Pillow is missing or has no libraqm, so Devanagari would be rendered incorrectly"
    return None


def _has_raqm() -> bool:
    try:
        from PIL import features
    except ImportError:
        return False
    return bool(features.check("raqm"))


@contextmanager
def _isolated_data_dir(path: Path) -> Iterator[None]:
    """Keep the OCR cache, logs and databases of a run out of the user's data folder."""
    previous = os.environ.get("MANUSCRIPT_DATA_DIR")
    os.environ["MANUSCRIPT_DATA_DIR"] = str(path)
    get_settings.cache_clear()
    _build_backend.cache_clear()
    try:
        yield
    finally:
        dispose_engines()
        if previous is None:
            os.environ.pop("MANUSCRIPT_DATA_DIR", None)
        else:
            os.environ["MANUSCRIPT_DATA_DIR"] = previous
        get_settings.cache_clear()
        _build_backend.cache_clear()


def _summary(metrics: dict) -> dict:
    return {
        "record_accuracy": metrics["record_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "cer": metrics.get("cer"),
        "per_field_f1": {f: metrics["per_field"][f]["f1"] for f in EVALUATED_FIELDS},
        "truth_records": metrics["total_truth"],
        "predicted_records": metrics["total_predicted"],
    }


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def bench_nlp(work: Path, cfg: BenchmarkConfig) -> dict:
    pages = generate_pages(cfg.nlp_pages, seed=cfg.seed)
    gt_dir = work / "nlp_gt"
    write_ground_truth(pages, str(gt_dir))
    started = time.perf_counter()
    report = evaluate_accuracy(str(gt_dir))
    elapsed = time.perf_counter() - started
    result = _summary(next(iter(report["passes"].values())))
    result.update(pages=len(pages), ms_per_page=round(elapsed * 1000 / len(pages), 2))
    return result


def bench_ocr(work: Path, cfg: BenchmarkConfig, font: str, engine: OCRBackend) -> dict:
    """Raw vs preprocessed OCR on the same rendered pages, for each kind of scan defect."""
    pages = generate_pages(cfg.ocr_pages, seed=cfg.seed + 1)
    gt_dir = work / "ocr_gt"
    write_ground_truth(pages, str(gt_dir))
    results: Dict[str, Any] = {}
    for name, degradation in DEGRADATIONS.items():
        image_dir = work / "ocr_images" / name
        for i, page in enumerate(pages):
            render_page(page, str(image_dir / page.file_name), font, degradation, seed=i)
        report = evaluate_accuracy(
            str(gt_dir), str(image_dir), compare_baseline=True, backend=engine
        )
        raw, pre = report["passes"].values()
        results[name] = {"raw": _summary(raw), "preprocessed": _summary(pre)}
        logger.info("OCR %s: done", name)
    return {"pages": len(pages), "degradations": DEGRADATIONS, "results": results}


def bench_queries(work: Path, cfg: BenchmarkConfig) -> dict:
    db = str(work / "bench.db")
    pages = generate_pages(cfg.db_pages, seed=cfg.seed + 2, image_ext=".jpg")
    started = time.perf_counter()
    for page in pages:
        write_records(
            run_nlp_pipeline(page.text, file_name=page.file_name), page.file_name, db_path=db
        )
    load_sec = time.perf_counter() - started
    stats = search.get_stats(db_path=db)

    report = benchmark_queries(runs=cfg.query_runs, db_path=db)
    fuzzy = []
    for name in FUZZY_PROBES:
        times = []
        for _ in range(max(3, cfg.query_runs // 10)):
            rows, ms = search.fuzzy_search(name, db_path=db)
            times.append(ms)
        fuzzy.append(
            {"query": name, "matches": len(rows), "median_ms": round(statistics.median(times), 2)}
        )
    return {
        "documents": stats["documents"],
        "persons": stats["persons"],
        "load_sec": round(load_sec, 1),
        "indexes": report,
        "fuzzy": fuzzy,
    }


def bench_cache(work: Path, engine: OCRBackend) -> dict:
    return benchmark_inference(
        str(work / "ocr_images" / "worn"),
        runs=2,
        max_images=10,
        cache_db=str(work / "cache.db"),
        backend=engine,
    )


def bench_batch(work: Path, cfg: BenchmarkConfig, engine: OCRBackend) -> dict:
    folder = str(work / "ocr_images" / "worn")
    runs = []
    for workers in sorted({1, cfg.workers}):
        summary = run_batch(
            folder,
            workers=workers,
            use_cache=False,
            log_path=str(work / f"batch_{workers}.csv"),
            db_path=str(work / f"batch_{workers}.db"),
            backend=engine,
        )
        runs.append(
            {
                "workers": workers,
                "images": summary.processed,
                "seconds": round(summary.elapsed_sec, 2),
                "images_per_sec": round(summary.processed / summary.elapsed_sec, 2)
                if summary.elapsed_sec
                else 0.0,
            }
        )
    base, best = runs[0]["seconds"], runs[-1]["seconds"]
    return {
        "runs": runs,
        "time_saved_pct": round((base - best) / base * 100, 1) if base else 0.0,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _environment(engine_version: str) -> dict:
    return {
        "package_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "tesseract": engine_version,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


def _tesseract_version() -> str:
    try:
        import pytesseract

        return str(pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001 - version is informational only
        return "unavailable"


def run_benchmarks(
    output_dir: str,
    cfg: Optional[BenchmarkConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
    keep_work_dir: bool = False,
    engine: Optional[OCRBackend] = None,
) -> dict:
    """
    Run every section, write ``results.json`` and ``README.md`` to ``output_dir``.

    ``engine`` defaults to Tesseract with the Hindi model.
    """
    cfg = cfg or BenchmarkConfig()
    say = progress or (lambda _msg: None)
    font = cfg.font_path or find_devanagari_font()
    engine = engine or TesseractBackend(lang="hin")
    skip_ocr = ocr_unavailable_reason(font, engine)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="manuscript-bench-"))
    results: Dict[str, Any] = {"config": asdict(cfg)}
    try:
        with _isolated_data_dir(work / "data"):
            say(f"NLP on {cfg.nlp_pages} clean pages")
            results["nlp"] = bench_nlp(work, cfg)

            say(f"Queries on a database of {cfg.db_pages} pages")
            results["queries"] = bench_queries(work, cfg)

            if skip_ocr:
                say(f"Skipping OCR sections: {skip_ocr}")
                results["ocr"] = results["cache"] = results["batch"] = {"skipped": skip_ocr}
            else:
                assert font is not None  # checked by ocr_unavailable_reason
                say(f"OCR on {cfg.ocr_pages} rendered pages x {len(DEGRADATIONS)} scan conditions")
                results["ocr"] = bench_ocr(work, cfg, font, engine)
                say("OCR cache")
                results["cache"] = bench_cache(work, engine)
                say(f"Batch throughput, 1 vs {cfg.workers} workers")
                results["batch"] = bench_batch(work, cfg, engine)
    finally:
        if keep_work_dir:
            say(f"Work files kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    results["environment"] = _environment(
        _tesseract_version() if isinstance(engine, TesseractBackend) else engine.name
    )
    (out / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "README.md").write_text(render_markdown(results), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def render_markdown(r: dict) -> str:
    cfg, env = r["config"], r["environment"]
    lines = [
        "# Benchmark results",
        "",
        "Generated by `manuscript evaluate benchmark` "
        f"(seed {cfg['seed']}, package {env['package_version']}, {env['date']}).",
        f"Python {env['python']} on {env['platform']}, {env['cpu_count']} CPUs, "
        f"Tesseract {env['tesseract']}.",
        "",
        "All pages are synthetic: invented families written in the ledger's line formats, "
        "printed with a Devanagari font. They make the numbers reproducible and catch "
        "regressions. Real handwritten pages are harder, so expect lower OCR scores on them.",
        "",
    ]

    nlp = r["nlp"]
    lines += [
        "## NLP extraction on clean text",
        "",
        f"{nlp['pages']} pages, {nlp['truth_records']} persons, no OCR. "
        f"{nlp['ms_per_page']} ms per page.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Record accuracy (every field right) | {_pct(nlp['record_accuracy'])} |",
        f"| Macro F1 over fields | {_pct(nlp['macro_f1'])} |",
    ]
    lines += [f"| F1: {f} | {_pct(v)} |" for f, v in nlp["per_field_f1"].items()]
    lines.append("")

    ocr = r["ocr"]
    lines += ["## OCR and preprocessing", ""]
    if "skipped" in ocr:
        lines += [f"Skipped: {ocr['skipped']}.", ""]
    else:
        lines += [
            f"{ocr['pages']} pages rendered under each scan condition, read by Tesseract "
            "(`hin`) from the raw image and after the preprocessing pipeline "
            "(median denoise, background flattening, Otsu, speck removal, deskew, crop).",
            "",
            "| Scan condition | CER raw | CER preprocessed "
            "| Record F1 raw | Record F1 preprocessed |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, res in ocr["results"].items():
            raw, pre = res["raw"], res["preprocessed"]
            lines.append(
                f"| {name} | {_pct(raw['cer'])} | {_pct(pre['cer'])} "
                f"| {_pct(raw['macro_f1'])} | {_pct(pre['macro_f1'])} |"
            )
        lines += [
            "",
            "CER is the character error rate of the OCR text (lower is better). Record F1 is "
            "the macro F1 of the extracted fields after the NLP stage.",
            "",
        ]

    q = r["queries"]
    lines += [
        "## Database queries",
        "",
        f"SQLite database with {q['documents']:,} documents and {q['persons']:,} persons "
        f"(loaded in {q['load_sec']} s). Each row is a search the CLI, API and web app run, "
        "with the ritual join, pagination and total count; mean latency over "
        f"{q['indexes']['runs']} runs.",
        "",
        "| Search | No indexes (ms) | With indexes (ms) | Reduction |",
        "|---|---:|---:|---:|",
    ]
    for row in q["indexes"]["queries"]:
        lines.append(
            f"| {row['query']} | {row['before_ms']:.3f} | {row['after_ms']:.3f} "
            f"| {row['reduction_pct']:.1f}% |"
        )
    lines += [
        f"| **Average** | | | **{q['indexes']['avg_reduction_pct']:.1f}%** |",
        f"| **All searches together** | | | **{q['indexes']['total_reduction_pct']:.1f}%** |",
        "",
        "Name, caste and place filters match substrings (`LIKE '%…%'`), which no B-tree "
        "index can serve; they still gain from the indexed join to rituals.",
        "",
        "Fuzzy name search over every name in the database (median):",
        "",
        "| Query | Matches | Time (ms) |",
        "|---|---:|---:|",
    ]
    lines += [f"| {f['query']} | {f['matches']} | {f['median_ms']} |" for f in q["fuzzy"]]
    lines.append("")

    cache, batch = r["cache"], r["batch"]
    lines += ["## OCR cache and parallel batch processing", ""]
    if "skipped" in cache:
        lines += [f"Skipped: {cache['skipped']}.", ""]
    else:
        lines += [
            f"- **Cache:** {cache['avg_no_cache_ms']:.0f} ms per page without the cache, "
            f"{cache['avg_with_cache_ms']:.1f} ms when the result is cached "
            f"({cache['speedup_pct']:.1f}% less time).",
        ]
        lines += [
            f"- **Batch, {run['workers']} worker(s):** {run['images']} pages in "
            f"{run['seconds']} s ({run['images_per_sec']} pages/s)."
            for run in batch["runs"]
        ]
        lines += [f"- **Parallel time saved:** {batch['time_saved_pct']:.1f}%.", ""]

    lines += [
        "## Reproduce",
        "",
        "```bash",
        "docker build --target benchmark -t manuscript-digitizer:bench .",
        'docker run --rm -v "$PWD/docs/benchmarks:/out" manuscript-digitizer:bench',
        "```",
        "",
    ]
    return "\n".join(lines)
