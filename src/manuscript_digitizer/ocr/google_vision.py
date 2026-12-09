"""Google Cloud Vision backend (document text detection with a Hindi language hint)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..config import get_settings
from ..exceptions import ConfigurationError, OCRError
from .base import OCRBackend

try:
    from google.api_core import exceptions as gexc
    from google.cloud import vision

    _VISION_AVAILABLE = True
    # Errors worth retrying: the request may succeed a moment later.
    TRANSIENT_ERRORS: tuple = (
        gexc.ServiceUnavailable,
        gexc.DeadlineExceeded,
        gexc.InternalServerError,
        gexc.TooManyRequests,
    )
except ImportError:  # pragma: no cover - depends on the environment
    _VISION_AVAILABLE = False
    TRANSIENT_ERRORS = ()

logger = logging.getLogger(__name__)


class GoogleVisionBackend(OCRBackend):
    name = "google"

    def __init__(self, language_hints: Sequence[str] = ("hi",), max_attempts: int = 3):
        self.language_hints = list(language_hints)
        self.max_attempts = max_attempts
        self._client: Optional[Any] = None
        self._lock = threading.Lock()

    def check_available(self) -> None:
        if not _VISION_AVAILABLE:
            raise ConfigurationError("google-cloud-vision is not installed.")
        if not get_settings().has_google_credentials:
            raise ConfigurationError(
                "Google credentials are not configured. Set GOOGLE_APPLICATION_CREDENTIALS "
                "or MANUSCRIPT_GOOGLE_CREDENTIALS, or use --backend tesseract."
            )

    def _get_client(self) -> Any:
        # One client per backend: gRPC clients are thread-safe and costly to create.
        with self._lock:
            if self._client is None:
                self._client = vision.ImageAnnotatorClient()
            return self._client

    def recognize(self, image_bytes: bytes) -> str:
        self.check_available()
        try:
            return self._recognize_with_retry(image_bytes)
        except OCRError:
            raise
        except Exception as exc:
            raise OCRError(f"Vision API request failed: {exc}") from exc

    def _recognize_with_retry(self, image_bytes: bytes) -> str:
        @retry(
            retry=retry_if_exception_type(TRANSIENT_ERRORS),
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        def _call() -> str:
            response = self._get_client().document_text_detection(
                image=vision.Image(content=image_bytes),
                image_context=vision.ImageContext(language_hints=self.language_hints),
            )
            if response.error.message:
                raise OCRError(f"Vision API error: {response.error.message}")
            if response.text_annotations:
                return str(response.text_annotations[0].description)
            return ""

        return _call()
