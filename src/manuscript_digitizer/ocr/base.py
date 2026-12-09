"""The interface every OCR engine implements."""

from abc import ABC, abstractmethod


class OCRBackend(ABC):
    """
    Turns image bytes (PNG/JPEG/TIFF) into text.

    Implementations must be safe to call from several threads at once, because
    batch processing shares one backend instance across its worker pool.
    """

    #: Short identifier used on the command line and in settings.
    name: str = ""

    @property
    def cache_id(self) -> str:
        """
        Identifies this engine *and* any option that changes its output, so
        cached results from different engines or languages never mix.
        """
        return self.name

    def check_available(self) -> None:  # noqa: B027 - optional hook, no-op by default
        """Raise ``ConfigurationError`` if the engine cannot run in this environment."""

    @abstractmethod
    def recognize(self, image_bytes: bytes) -> str:
        """Return the text found in the image; raise ``OCRError`` on failure."""
