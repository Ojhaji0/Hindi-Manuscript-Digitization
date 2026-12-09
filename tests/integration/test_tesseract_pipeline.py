"""
Real OCR with Tesseract: image → preprocessing → Tesseract → NLP → database.

Skipped automatically when the Tesseract binary (or, for the Hindi test, the
``hin`` language data and a Devanagari font) is not installed. CI installs both.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from manuscript_digitizer import storage
from manuscript_digitizer.batch import run_batch
from manuscript_digitizer.exceptions import ConfigurationError
from manuscript_digitizer.metrics import character_error_rate
from manuscript_digitizer.ocr import detect_text
from manuscript_digitizer.ocr.tesseract import TesseractBackend

pytestmark = pytest.mark.integration

LATIN_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
DEVANAGARI_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/Nirmala.ttc",
    "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
]


# CI sets REQUIRE_OCR=1 so a broken install fails the build instead of skipping quietly.
REQUIRED = os.getenv("REQUIRE_OCR") == "1"


def skip_or_fail(reason: str) -> None:
    if REQUIRED:
        pytest.fail(f"{reason} (REQUIRE_OCR=1)")
    pytest.skip(reason)


def engine_or_skip(lang: str) -> TesseractBackend:
    backend = TesseractBackend(lang=lang)
    try:
        backend.check_available()
    except ConfigurationError as exc:
        skip_or_fail(f"Tesseract not usable here: {exc}")
    return backend


def find_font(candidates) -> str:
    font = next((f for f in candidates if os.path.exists(f)), None)
    if not font:
        skip_or_fail("No suitable TrueType font installed")
    return str(font)


def render(path: Path, lines, font_path: str) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, 40)
    img = Image.new("RGB", (1000, 80 + 70 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * 70), line, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def test_english_page_round_trip(tmp_path):
    pytest.importorskip("PIL")
    engine = engine_or_skip("eng")
    font = find_font(LATIN_FONT_CANDIDATES)

    page = render(tmp_path / "page.png", ["Ledger page twelve"], font)
    text = detect_text(str(page), use_preprocessing=False, use_cache=False, backend=engine)
    assert "Ledger" in text


def test_hindi_page_through_the_whole_pipeline(tmp_path):
    pytest.importorskip("PIL")
    engine = engine_or_skip("hin")
    font = find_font(DEVANAGARI_FONT_CANDIDATES)

    lines = ["राम कुमार बेटा श्याम लाल"]
    render(tmp_path / "images" / "image00001.png", lines, font)

    text = detect_text(
        str(tmp_path / "images" / "image00001.png"), use_preprocessing=False, backend=engine
    )
    # Synthetic print is easy; a real handwritten page scores far worse.
    assert character_error_rate(lines[0], text.strip()) < 0.2, text

    summary = run_batch(str(tmp_path / "images"), workers=1, backend=engine)
    assert summary.success == 1
    db = str(tmp_path / "data" / "manuscripts.db")
    names = {r["given_name"] for r in storage.query("SELECT given_name FROM persons", db_path=db)}
    assert "राम" in names
