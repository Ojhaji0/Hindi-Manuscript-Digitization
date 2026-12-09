"""Synthetic benchmark pages: deterministic, correctly labelled and renderable."""

from __future__ import annotations

import os

import cv2
import pytest

from manuscript_digitizer import synthetic
from manuscript_digitizer.evaluation import evaluate_accuracy, load_ground_truth

FONTS = [
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/Nirmala.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


@pytest.fixture
def font():
    pytest.importorskip("PIL")
    path = next((f for f in FONTS if os.path.exists(f)), None)
    if not path:
        pytest.skip("no TrueType font installed")
    return path


def test_same_seed_same_pages():
    a = synthetic.generate_pages(5, seed=3)
    b = synthetic.generate_pages(5, seed=3)
    assert [p.text for p in a] == [p.text for p in b]
    assert [p.records for p in a] == [p.records for p in b]
    assert [p.text for p in a] != [p.text for p in synthetic.generate_pages(5, seed=4)]


def test_pages_are_well_formed():
    for page in synthetic.generate_pages(30, seed=1):
        assert page.lines[0].startswith("बही ")
        assert page.lines[-1].startswith(("दिनांक", "मिती"))
        names = [r["Given Name"] for r in page.records]
        assert len(names) == len(set(names)), "names must be unique within a page"
        for r in page.records:
            assert r["Gender"] in ("पुरुष", "स्त्री")
            assert r["Caste"] and r["From Which Place"]


def test_ground_truth_round_trips_and_the_pipeline_reads_clean_pages(tmp_path):
    pages = synthetic.generate_pages(25, seed=11)
    synthetic.write_ground_truth(pages, str(tmp_path))
    loaded = load_ground_truth(str(tmp_path))
    assert [g["file_name"] for g in loaded] == [p.file_name for p in pages]
    assert loaded[0]["ocr_text"] == pages[0].text

    metrics = next(iter(evaluate_accuracy(str(tmp_path))["passes"].values()))
    assert metrics["record_accuracy"] == 1.0
    assert metrics["macro_f1"] >= 0.99
    assert metrics["cer"] is None  # no OCR was run


@pytest.mark.parametrize("name", list(synthetic.DEGRADATIONS))
def test_render_every_scan_condition(tmp_path, font, name):
    page = synthetic.generate_pages(1, seed=2)[0]
    path = synthetic.render_page(
        page, str(tmp_path / f"{name}.png"), font, synthetic.DEGRADATIONS[name], seed=1
    )
    img = cv2.imread(path)
    assert img is not None
    assert img.shape[0] > 50 * len(page.lines)
    assert img.mean() < 250  # there is ink on the page
