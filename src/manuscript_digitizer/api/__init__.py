"""
Web API. Needs the ``api`` extra: ``pip install "manuscript-digitizer[api]"``.

``uvicorn manuscript_digitizer.api:create_app --factory`` or ``manuscript serve``.
"""

from .app import create_app

__all__ = ["create_app"]
