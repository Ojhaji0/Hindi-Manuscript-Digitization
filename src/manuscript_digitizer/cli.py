"""Command-line interface: ``manuscript <command>``."""

import json
import logging
import sys
from pathlib import Path
from typing import Any, List, NoReturn, Optional, Tuple

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .config import get_settings
from .exceptions import ManuscriptError
from .logging_config import setup_logging

app = typer.Typer(
    name="manuscript",
    help="Digitize handwritten Hindi manuscripts: OCR, entity extraction and search.",
    no_args_is_help=True,
    add_completion=False,
)
evaluate_app = typer.Typer(help="Measure accuracy and performance.", no_args_is_help=True)
ground_truth_app = typer.Typer(
    help="Create and clean ground-truth annotations.", no_args_is_help=True
)
app.add_typer(evaluate_app, name="evaluate")
app.add_typer(ground_truth_app, name="ground-truth")

console = Console()
logger = logging.getLogger("manuscript_digitizer.cli")


def _backend_option() -> Any:
    return typer.Option(
        None, "--backend", "-b", help="OCR engine: google or tesseract (default from settings)."
    )


def _fail(message: str) -> NoReturn:
    console.print(f"[bold red]Error:[/] {message}")
    raise typer.Exit(code=1)


def _require_dir(path: Path, what: str) -> None:
    if not path.is_dir():
        _fail(f"{what} '{path}' is not a directory.")


def _require_db() -> str:
    db_path = get_settings().db_path
    if not Path(db_path).exists():
        _fail(f"Database not found at {db_path}. Run `manuscript process <images>` first.")
    return str(db_path)


# Database ids mean nothing on screen; the export keeps them.
_HIDDEN_COLUMNS = {"person_id", "document_id"}


def _rows_table(rows: List[dict], title: str = "") -> Table:
    # Columns that are empty for every row only cost width; the export keeps them.
    keys = [
        k
        for k in rows[0]
        if k not in _HIDDEN_COLUMNS and any(r.get(k) not in (None, "") for r in rows)
    ]
    table = Table(title=title or None, header_style="bold")
    for key in keys:
        table.add_column(str(key), overflow="fold")
    for row in rows:
        table.add_row(*("" if row.get(k) is None else str(row.get(k)) for k in keys))
    return table


def _write_report(report: dict, output: Optional[Path]) -> None:
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"Report saved to [cyan]{output}[/]")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"manuscript-digitizer {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    log_level: Optional[str] = typer.Option(
        None, "--log-level", help="DEBUG, INFO, WARNING or ERROR (default from settings)."
    ),
    json_logs: bool = typer.Option(False, "--json-logs", help="Emit logs as JSON lines."),
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    # Devanagari output must not crash on consoles or pipes with a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    setup_logging(log_level or settings.log_level, json_logs or settings.log_json)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@app.command("init-db")
def init_db_cmd() -> None:
    """Create the database schema and indexes."""
    from .storage import build_indexes, init_db

    db_path = str(get_settings().db_path)
    init_db(db_path)
    build_indexes(db_path)
    console.print(f"Database ready at [cyan]{db_path}[/]")


@app.command()
def process(
    image_dir: Path = typer.Argument(..., help="Folder with manuscript images."),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-w", min=1, help="Parallel OCR workers."
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Ignore the OCR response cache."),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="Send raw images to OCR."),
    params_file: Optional[Path] = typer.Option(
        None, "--params", help="Preprocessing params JSON (default: saved tuning result)."
    ),
    backend: Optional[str] = _backend_option(),
) -> None:
    """Run OCR + NLP on every image in a folder and store the results."""
    from .batch import run_batch
    from .ocr import get_backend
    from .tuning import load_params

    _require_dir(image_dir, "Image folder")
    get_backend(backend).check_available()  # report setup problems before the progress bar
    if params_file and not params_file.exists():
        _fail(f"Params file not found: {params_file}")
    params = load_params(str(params_file) if params_file else None)
    if params:
        logger.info("Using preprocessing params: %s", params)

    with Progress(
        TextColumn("[bold]Processing"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("images", total=None)

        def on_result(result, index, total):
            progress.update(task, completed=index, total=total)
            if result.status != "success":
                progress.console.print(
                    f"  [yellow]{result.status}[/] {result.file_name}: {result.error_message}"
                )

        summary = run_batch(
            str(image_dir),
            workers=workers,
            use_preprocessing=False if no_preprocess else None,
            use_cache=False if no_cache else None,
            preprocess_params=params or None,
            backend=backend,
            on_result=on_result,
        )

    settings = get_settings()
    table = Table(title="Batch summary", show_header=False)
    for label, value in [
        ("Images found", summary.total),
        ("Already done (skipped)", summary.skipped),
        ("Succeeded", summary.success),
        ("No text", summary.empty),
        ("Failed", summary.failed),
        ("Elapsed", f"{summary.elapsed_sec}s"),
        ("Avg per image", f"{summary.avg_sec_per_image}s"),
        ("Database", str(settings.db_path)),
        ("Log", str(settings.processing_log_path)),
    ]:
        table.add_row(label, str(value))
    console.print(table)
    if summary.failed:
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@app.command()
def search(
    name: Optional[str] = typer.Option(None, "--name", help="Person name (partial match)."),
    fuzzy_name: Optional[str] = typer.Option(
        None,
        "--fuzzy",
        help="Person name, tolerant of spelling and OCR differences; Devanagari or Roman "
        "script (हरि सिंह or 'Hari Singh').",
    ),
    caste: Optional[str] = typer.Option(None, "--caste", help="Caste (partial match)."),
    place: Optional[str] = typer.Option(None, "--place", help="Village / place of origin."),
    years: Optional[Tuple[int, int]] = typer.Option(
        None, "--years", help="Gregorian year range, e.g. --years 1900 1950."
    ),
    family: Optional[str] = typer.Option(None, "--family", help="Family id, e.g. D12-F003."),
    relation: Optional[str] = typer.Option(None, "--relation", help="Relation, e.g. पिता."),
    flagged: bool = typer.Option(
        False, "--flagged", help="Low-confidence records that need review."
    ),
    threshold: float = typer.Option(
        75.0, "--threshold", min=0, max=100, help="Minimum --fuzzy score (0-100)."
    ),
    export: Optional[Path] = typer.Option(None, "--export", help="Save results to .xlsx or .csv."),
) -> None:
    """Search extracted records. Give exactly one filter."""
    from . import search as s

    db = _require_db()
    chosen = [
        (v is not None and v is not False)
        for v in (name, fuzzy_name, caste, place, years, family, relation, flagged)
    ]
    if sum(chosen) != 1:
        _fail(
            "Give exactly one filter: --name, --fuzzy, --caste, --place, --years, --family, "
            "--relation or --flagged."
        )

    if name:
        rows, ms = s.search_by_name(name, db)
    elif fuzzy_name:
        rows, ms = s.fuzzy_search(fuzzy_name, threshold=threshold, db_path=db)
    elif caste:
        rows, ms = s.search_by_caste(caste, db)
    elif place:
        rows, ms = s.search_by_place(place, db)
    elif years:
        rows, ms = s.search_by_date_range(years[0], years[1], db)
    elif family:
        rows, ms = s.search_by_family(family, db)
    elif relation:
        rows, ms = s.search_by_relation(relation, db)
    else:
        rows, ms = s.search_flagged(db)

    if not rows:
        console.print(f"No results ({ms} ms).")
        return
    console.print(_rows_table(rows, f"{len(rows)} result(s) in {ms} ms"))
    if export:
        s.export_rows(rows, str(export))
        console.print(f"Exported {len(rows)} rows to [cyan]{export}[/]")


@app.command()
def tree(
    document: Optional[int] = typer.Option(None, "--document", help="Stored page (document id)."),
    family: Optional[str] = typer.Option(None, "--family", help="Family id, e.g. D12-F003."),
    fmt: str = typer.Option("text", "--format", help="text, dot (Graphviz) or json."),
) -> None:
    """Show the family tree of a stored page or family."""
    from . import family_tree

    db = _require_db()
    if fmt not in ("text", "dot", "json"):
        _fail("--format must be text, dot or json.")
    if document is None and not family:
        _fail("Give --document, --family or both.")
    if document is not None:
        result = family_tree.tree_for_document(document, family_id=family, db_path=db)
    else:
        result = family_tree.tree_for_family(str(family), db_path=db)
    if result is None:
        _fail("No records found.")
    if fmt == "json":
        typer.echo(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif fmt == "dot":
        typer.echo(result.to_dot())
    else:
        typer.echo(result.to_text())


@app.command()
def stats() -> None:
    """Show database summary statistics."""
    from .search import get_stats

    result = get_stats(_require_db())
    table = Table(title="Database statistics", show_header=False)
    for key, value in result.items():
        table.add_row(key.replace("_", " "), str(value))
    console.print(table)


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Interface to bind; 0.0.0.0 for all."),
    port: int = typer.Option(8000, min=1, max=65535),
    reload: bool = typer.Option(False, "--reload", help="Restart on code changes (development)."),
) -> None:
    """Start the REST API (docs at /docs). Needs the 'api' extra."""
    try:
        import uvicorn
    except ImportError:
        _fail(r'The API needs extra packages: pip install "manuscript-digitizer\[api]"')
    console.print(f"API docs at [cyan]http://{host}:{port}/docs[/]")
    uvicorn.run(
        "manuscript_digitizer.api:create_app", factory=True, host=host, port=port, reload=reload
    )


@app.command()
def ui(
    host: str = typer.Option("localhost", help="Interface to bind; 0.0.0.0 for all."),
    port: int = typer.Option(8501, min=1, max=65535),
) -> None:
    """Open the Streamlit web app. Needs the 'ui' extra."""
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        _fail(r'The web app needs extra packages: pip install "manuscript-digitizer\[ui]"')
    app_path = Path(__file__).with_name("ui") / "app.py"
    command = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.address", host, "--server.port", str(port),
    ]  # fmt: skip
    raise typer.Exit(subprocess.call(command))


# ---------------------------------------------------------------------------
# Data tools
# ---------------------------------------------------------------------------


@app.command()
def demo() -> None:
    """Load a few synthetic sample pages into the database, to try search and the web app."""
    from .demo import SAMPLE_PAGES, load_demo_data

    doc_ids = load_demo_data()
    console.print(f"Loaded {len(doc_ids)} sample pages: {', '.join(SAMPLE_PAGES)}")
    console.print(
        "Try: [cyan]manuscript search --fuzzy रामकुमार[/] or [cyan]--fuzzy 'Hari Singh'[/]"
    )


@app.command()
def augment(
    input_dir: Path = typer.Argument(..., help="Folder with original images."),
    output_dir: Path = typer.Argument(..., help="Where augmented images are written."),
    variants: int = typer.Option(5, "--variants", "-n", min=1, help="Variants per image (max 18)."),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducible noise."),
) -> None:
    """Generate rotated / noisy / blurred variants for robustness testing."""
    from .augmentation import AUG_CONFIGS, augment_folder

    _require_dir(input_dir, "Input folder")
    count = augment_folder(
        str(input_dir), str(output_dir), max_variants=min(variants, len(AUG_CONFIGS)), seed=seed
    )
    console.print(f"Generated {count} images in [cyan]{output_dir}[/]")


@app.command()
def tune(
    ground_truth: Path = typer.Option(
        ..., "--ground-truth", "-g", help="Folder with ground-truth JSON."
    ),
    images: Path = typer.Option(..., "--images", "-i", help="Folder with the source images."),
    max_combinations: int = typer.Option(50, "--max-combinations", min=1),
    save: bool = typer.Option(False, "--save", help="Save the best params for `process`."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write the full report as JSON."
    ),
    backend: Optional[str] = _backend_option(),
) -> None:
    """Grid-search preprocessing parameters by OCR character error rate."""
    from .tuning import save_params
    from .tuning import tune as run_tune

    _require_dir(ground_truth, "Ground-truth folder")
    _require_dir(images, "Image folder")

    def on_trial(i, total, params, cer):
        console.print(f"  [{i:>3}/{total}] CER={cer:.4f}  {params}")

    report = run_tune(
        str(ground_truth), str(images), max_combinations, backend=backend, on_trial=on_trial
    )

    table = Table(title="Top 5 parameter sets")
    table.add_column("#")
    table.add_column("CER", justify="right")
    table.add_column("Params")
    for i, trial in enumerate(report["trials"][:5], 1):
        table.add_row(str(i), f"{trial['avg_cer']:.6f}", json.dumps(trial["params"]))
    console.print(table)

    if save:
        console.print(f"Best params saved to [cyan]{save_params(report['best_params'])}[/]")
    _write_report(report, output)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@evaluate_app.command("accuracy")
def evaluate_accuracy_cmd(
    ground_truth: Path = typer.Option(..., "--ground-truth", "-g"),
    images: Optional[Path] = typer.Option(
        None, "--images", "-i", help="Re-run OCR on these images instead of using stored text."
    ),
    compare: bool = typer.Option(
        False, "--compare", help="Compare raw vs preprocessed images (needs --images)."
    ),
    no_preprocess: bool = typer.Option(False, "--no-preprocess"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write the report as JSON."),
    backend: Optional[str] = _backend_option(),
) -> None:
    """Field-level precision / recall / F1 against ground truth."""
    from .evaluation import EVALUATED_FIELDS, evaluate_accuracy
    from .tuning import load_params

    _require_dir(ground_truth, "Ground-truth folder")
    report = evaluate_accuracy(
        str(ground_truth),
        str(images) if images else None,
        use_preprocessing=not no_preprocess,
        preprocess_params=load_params() or None,
        compare_baseline=compare,
        backend=backend,
    )

    for label, m in report["passes"].items():
        table = Table(
            title=f"{label}: record accuracy {m['record_accuracy'] * 100:.1f}%, "
            f"macro F1 {m['macro_f1'] * 100:.1f}%"
        )
        table.add_column("Field")
        for col in ("Precision", "Recall", "F1"):
            table.add_column(col, justify="right")
        for field in EVALUATED_FIELDS:
            fm = m["per_field"][field]
            table.add_row(field, f"{fm['precision']:.4f}", f"{fm['recall']:.4f}", f"{fm['f1']:.4f}")
        console.print(table)
        console.print(
            f"  truth records {m['total_truth']}, predicted {m['total_predicted']}, "
            f"perfect matches {m['perfect_matches']}\n"
        )
    if report["improvement_pct"] is not None:
        console.print(
            f"[bold]Record accuracy change from preprocessing: {report['improvement_pct']:+.1f}%[/]"
        )
    _write_report(report, output)


@evaluate_app.command("benchmark")
def evaluate_benchmark_cmd(
    output: Path = typer.Option(
        Path("docs/benchmarks"), "--output", "-o", help="Folder for results.json and README.md."
    ),
    quick: bool = typer.Option(False, "--quick", help="Small sizes: fast, noisier numbers."),
    seed: int = typer.Option(7, "--seed"),
    workers: int = typer.Option(4, "--workers", min=1, help="Workers for the batch section."),
    font: Optional[Path] = typer.Option(None, "--font", help="Devanagari TrueType font."),
    keep: bool = typer.Option(False, "--keep", help="Keep the generated images and databases."),
) -> None:
    """Run the reproducible benchmark suite on synthetic pages."""
    from .benchmark import BenchmarkConfig, run_benchmarks

    cfg = BenchmarkConfig.quick() if quick else BenchmarkConfig()
    cfg.seed, cfg.workers = seed, workers
    cfg.font_path = str(font) if font else None
    results = run_benchmarks(
        str(output), cfg, progress=lambda msg: console.print(f"[dim]•[/] {msg}"), keep_work_dir=keep
    )
    nlp, queries = results["nlp"], results["queries"]["indexes"]
    console.print(
        f"NLP macro F1 [bold]{nlp['macro_f1'] * 100:.1f}%[/], "
        f"query time with indexes [bold]-{queries['avg_reduction_pct']}%[/]"
    )
    console.print(f"Report written to [cyan]{output / 'README.md'}[/]")


@evaluate_app.command("queries")
def evaluate_queries_cmd(
    runs: int = typer.Option(100, "--runs", min=1, help="Repetitions per query."),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
) -> None:
    """Query latency without vs with database indexes."""
    from .evaluation import benchmark_queries

    report = benchmark_queries(runs=runs, db_path=_require_db())
    table = Table(title=f"Query latency, {runs} runs each")
    table.add_column("Query")
    for col in ("Before (ms)", "After (ms)", "Reduction"):
        table.add_column(col, justify="right")
    for r in report["queries"]:
        table.add_row(
            r["query"],
            f"{r['before_ms']:.4f}",
            f"{r['after_ms']:.4f}",
            f"{r['reduction_pct']:.1f}%",
        )
    console.print(table)
    console.print(f"[bold]Average reduction: {report['avg_reduction_pct']}%[/]")
    _write_report(report, output)


@evaluate_app.command("inference")
def evaluate_inference_cmd(
    images: Path = typer.Option(..., "--images", "-i"),
    runs: int = typer.Option(3, "--runs", min=1),
    max_images: int = typer.Option(10, "--max-images", min=1),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    backend: Optional[str] = _backend_option(),
) -> None:
    """OCR latency without vs with the response cache (runs real OCR calls)."""
    from .evaluation import benchmark_inference

    _require_dir(images, "Image folder")
    report = benchmark_inference(str(images), runs=runs, max_images=max_images, backend=backend)

    table = Table(title=f"OCR latency, {runs} runs each")
    table.add_column("Image")
    for col in ("No cache (ms)", "With cache (ms)", "Speedup"):
        table.add_column(col, justify="right")
    for r in report["images"]:
        table.add_row(
            r["image"],
            f"{r['no_cache_ms']:.2f}",
            f"{r['with_cache_ms']:.2f}",
            f"{r['speedup_pct']:.1f}%",
        )
    console.print(table)
    console.print(f"[bold]Average speedup: {report['speedup_pct']}%[/]")
    _write_report(report, output)


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


@ground_truth_app.command("create")
def ground_truth_create(
    source: Path = typer.Argument(..., help="An image, or a folder of images."),
    output_dir: Path = typer.Option(Path("ground_truth"), "--output-dir", "-o"),
    no_ocr: bool = typer.Option(False, "--no-ocr", help="Write empty templates only."),
    overwrite: bool = typer.Option(False, "--overwrite"),
    backend: Optional[str] = _backend_option(),
) -> None:
    """Write pre-filled annotation templates to correct by hand."""
    from .batch import list_images
    from .ground_truth import create_template

    if source.is_dir():
        targets = list_images(str(source))
    elif source.is_file():
        targets = [str(source)]
    else:
        _fail(f"'{source}' does not exist.")
    if not targets:
        _fail(f"No supported images found in {source}")

    created = sum(
        1
        for img in targets
        if create_template(
            img, str(output_dir), use_ocr=not no_ocr, overwrite=overwrite, backend=backend
        )
    )
    console.print(
        f"Created {created} template(s) in [cyan]{output_dir}[/] "
        f"({len(targets) - created} already existed)."
    )


@ground_truth_app.command("clean")
def ground_truth_clean(
    files: List[Path] = typer.Argument(..., help="Finished annotation JSON files."),
) -> None:
    """Remove helper keys from finished annotations."""
    from .ground_truth import clean_annotation

    for path in files:
        if not path.exists():
            _fail(f"File not found: {path}")
        clean_annotation(str(path))
        console.print(f"Cleaned [cyan]{path}[/]")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@app.command("config")
def show_config() -> None:
    """Show the effective settings (from defaults, .env and environment)."""
    settings = get_settings()
    table = Table(title="Effective settings", show_header=False)
    for key, value in settings.model_dump().items():
        if key == "google_credentials":
            value = "set" if settings.has_google_credentials else "not set"
        elif key == "api_key":
            value = "set" if value else "not set"
        table.add_row(key, str(value))
    console.print(table)


def run() -> None:
    """Console entry point: show pipeline errors as one line instead of a traceback."""
    try:
        app(prog_name="manuscript")
    except ManuscriptError as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        sys.exit(1)
