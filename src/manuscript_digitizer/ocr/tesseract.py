"""
Tesseract backend: free, offline OCR.

Needs the Tesseract binary plus the Hindi model (``hin.traineddata``) in its
``tessdata`` folder, and ``pip install -e ".[tesseract]"``.
"""

from __future__ import annotations

import os
import shutil
from typing import Optional

import cv2
import numpy as np

from ..exceptions import ConfigurationError, OCRError
from .base import OCRBackend

try:
    import pytesseract

    _PYTESSERACT_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    _PYTESSERACT_AVAILABLE = False

# Where the official Windows installer puts the binary; it is often not on PATH.
_WINDOWS_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _find_tesseract(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt" and os.path.exists(_WINDOWS_DEFAULT):
        return _WINDOWS_DEFAULT
    return None


class TesseractBackend(OCRBackend):
    name = "tesseract"

    def __init__(self, lang: str = "hin", cmd: Optional[str] = None, psm: int = 6):
        self.lang = lang
        self.psm = psm  # 6 = a single uniform block of text, typical for ledger pages
        self.cmd = _find_tesseract(cmd)
        self._verified = False

    @property
    def cache_id(self) -> str:
        return f"{self.name}:{self.lang}:psm{self.psm}"

    def check_available(self) -> None:
        if self._verified:
            return
        if not _PYTESSERACT_AVAILABLE:
            raise ConfigurationError(
                'pytesseract is not installed. Run: pip install -e ".[tesseract]"'
            )
        if not self.cmd:
            raise ConfigurationError(
                "Tesseract binary not found. Install it or set MANUSCRIPT_TESSERACT_CMD."
            )
        pytesseract.pytesseract.tesseract_cmd = self.cmd
        try:
            languages = pytesseract.get_languages(config="")
        except Exception as exc:
            raise ConfigurationError(f"Cannot run Tesseract at {self.cmd}: {exc}") from exc
        missing = [code for code in self.lang.split("+") if code not in languages]
        if missing:
            raise ConfigurationError(
                f"Tesseract language data missing: {', '.join(missing)}. "
                f"Download {missing[0]}.traineddata into the tessdata folder "
                f"(installed: {', '.join(sorted(languages))})."
            )
        self._verified = True

    def recognize(self, image_bytes: bytes) -> str:
        self.check_available()
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OCRError("Could not decode image bytes for Tesseract.")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        try:
            return str(
                pytesseract.image_to_string(image, lang=self.lang, config=f"--psm {self.psm}")
            )
        except Exception as exc:
            raise OCRError(f"Tesseract failed: {exc}") from exc
