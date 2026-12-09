"""The benchmark runner, with a fake OCR engine so it runs anywhere."""

from __future__ import annotations

import json
import os

import pytest
from conftest import FakeOCR
from test_synthetic import FONTS

from manuscript_digitizer import benchmark
from manuscript_digitizer.config import get_settings
from manuscript_digitizer.synthetic import DEGRADATIONS

TINY = benchmark.BenchmarkConfig(nlp_pages=6, ocr_pages=2, db_pages=12, query_runs=2, workers=2)


@pytest.fixture
def font():
    pytest.importorskip("PIL")
    path = next((f for f in FONTS if os.path.exists(f)), None)
    if not path:
        pytest.skip("no TrueType font installed")
    return path


def test_without_ocr_the_other_sections_still_run(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "ocr_unavailable_reason", lambda font, engine: "no engine")
    messages = []
    results = benchmark.run_benchmarks(str(tmp_path / "out"), TINY, progress=messages.append)

    assert results["nlp"]["pages"] == 6
    assert results["nlp"]["macro_f1"] >= 0.99
    assert results["queries"]["documents"] == 12
    assert {r["query"] for r in results["queries"]["fuzzy"]} == set(benchmark.FUZZY_PROBES)
    assert results["ocr"] == {"skipped": "no engine"}
    assert any("Skipping OCR" in m for m in messages)

    saved = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert saved["config"]["seed"] == TINY.seed
    report = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "## NLP extraction on clean text" in report
    assert "Skipped: no engine." in report


def test_full_run_with_a_fake_engine(tmp_path, monkeypatch, font):
    monkeypatch.setattr(benchmark, "_has_raqm", lambda: True)
    engine = FakeOCR(default="प्रा0 राम कुमार बेटा श्याम लाल")
    data_dir = get_settings().data_dir

    cfg = benchmark.BenchmarkConfig(**{**TINY.__dict__, "font_path": font})
    results = benchmark.run_benchmarks(
        str(tmp_path / "out"), cfg, engine=engine, keep_work_dir=False
    )

    assert set(results["ocr"]["results"]) == set(DEGRADATIONS)
    clean = results["ocr"]["results"]["clean"]
    assert clean["raw"]["cer"] is not None and clean["preprocessed"]["cer"] is not None
    assert results["cache"]["speedup_pct"] >= 0
    assert [r["workers"] for r in results["batch"]["runs"]] == [1, 2]
    assert results["environment"]["tesseract"] == "fake"
    report = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "| worn |" in report and "Parallel time saved" in report
    # The run used its own data folder and restored the settings afterwards.
    assert get_settings().data_dir == data_dir


def test_unavailable_reasons(monkeypatch):
    engine = FakeOCR()
    assert "font" in benchmark.ocr_unavailable_reason(None, engine)
    monkeypatch.setattr(benchmark, "_has_raqm", lambda: False)
    assert "libraqm" in benchmark.ocr_unavailable_reason("font.ttf", engine)
    monkeypatch.setattr(benchmark, "_has_raqm", lambda: True)
    assert benchmark.ocr_unavailable_reason("font.ttf", engine) is None


def test_quick_config_is_small():
    quick = benchmark.BenchmarkConfig.quick()
    full = benchmark.BenchmarkConfig()
    assert quick.nlp_pages < full.nlp_pages and quick.db_pages < full.db_pages
