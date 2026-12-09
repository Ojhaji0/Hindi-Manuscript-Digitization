"""Exception hierarchy. Catch ``ManuscriptError`` to handle any pipeline failure."""


class ManuscriptError(Exception):
    """Base class for errors raised by this package."""


class ConfigurationError(ManuscriptError):
    """A required setting, credential or optional dependency is missing."""


class ImageLoadError(ManuscriptError, FileNotFoundError):
    """An image file is missing or cannot be decoded."""


class OCRError(ManuscriptError):
    """The OCR engine failed to return a result."""


class DataError(ManuscriptError, ValueError):
    """Input data (ground truth, image folder, parameters) is unusable."""
