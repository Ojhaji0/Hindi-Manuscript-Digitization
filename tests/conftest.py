"""Shared fixtures: an isolated data directory per test and a fake OCR engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Sequence

import cv2
import numpy as np
import pytest

from manuscript_digitizer import storage
from manuscript_digitizer.config import get_settings
from manuscript_digitizer.ocr import OCRBackend
from manuscript_digitizer.ocr.service import _build_backend


class FakeOCR(OCRBackend):
    """
    Deterministic OCR engine for tests.

    It cannot read pixels: it returns ``responses`` in order, then ``default``. ``calls`` counts real
    recognitions, which is how the tests see whether the cache was used.
    """

    name = "fake"

    def __init__(self, default: str = "", responses: Sequence[str] = ()):
        self.default = default
        self.responses = list(responses)
        self.calls = 0

    def recognize(self, image_bytes: bytes) -> str:
        assert image_bytes, "the service must send non-empty image bytes"
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return self.default


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Point every path at a temporary folder and remove credentials, so tests never
    touch the developer's real database, cache or Google account.
    """
    for key in list(os.environ):
        if key.startswith("MANUSCRIPT_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("MANUSCRIPT_DATA_DIR", str(tmp_path / "data"))
    # A developer's .env must not leak into the tests either.
    monkeypatch.chdir(tmp_path)

    get_settings.cache_clear()
    _build_backend.cache_clear()
    yield get_settings()
    storage.dispose_engines()
    get_settings.cache_clear()
    _build_backend.cache_clear()


@pytest.fixture
def fake_ocr() -> FakeOCR:
    return FakeOCR(default="प्रा0 राम कुमार बेटा श्याम लाल")


def write_page(path: Path, lines: List[str], size=(400, 600), skew: float = 0.0) -> Path:
    """Draw dark text lines on a light page; enough for preprocessing to work on."""
    h, w = size
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (30, 60 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    if skew:
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), skew, 1.0)
        img = cv2.warpAffine(img, matrix, (w, h), borderValue=(235, 235, 235))
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def page_factory(tmp_path: Path) -> Callable[..., Path]:
    def make(name: str = "image00001.png", lines: List[str] = ("page one",), **kw) -> Path:
        return write_page(tmp_path / "images" / name, list(lines), **kw)

    return make


@pytest.fixture
def image_dir(page_factory) -> Path:
    """Three small synthetic pages in one folder."""
    for i in range(1, 4):
        page_factory(f"image{i:05d}.png", [f"page {i}"])
    return page_factory("image00001.png").parent
