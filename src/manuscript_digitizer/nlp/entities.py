"""Stage 3: named-entity recognition with the Google Natural Language API (optional)."""

from __future__ import annotations

import logging
from typing import Dict, List

from ..config import get_settings
from .text import NEWLINE_MARKER

try:
    from google.cloud import language_v1

    _NLP_AVAILABLE = True
except ImportError:
    _NLP_AVAILABLE = False

logger = logging.getLogger(__name__)

Entities = Dict[str, List[dict]]


def extract_entities(text: str, nlp_client=None) -> Entities:
    """
    Find PERSON and LOCATION entities in ``text``.

    Returns ``{"persons": [...], "locations": [...]}`` where each item is
    ``{"name": str, "salience": float}``. Without a client or credentials the
    lists are empty and the regex stages carry the extraction on their own.
    """
    result: Entities = {"persons": [], "locations": []}
    if not nlp_client or not _NLP_AVAILABLE or not get_settings().has_google_credentials:
        return result

    plain = text.replace(NEWLINE_MARKER, " ").strip()
    if not plain:
        return result

    try:
        doc = language_v1.types.Document(
            content=plain,
            type_=language_v1.types.Document.Type.PLAIN_TEXT,
            language="hi",
        )
        response = nlp_client.analyze_entities(
            request={"document": doc, "encoding_type": language_v1.types.EncodingType.UTF8}
        )
    except Exception as exc:  # noqa: BLE001 - NER only enriches; extraction continues
        logger.warning("Entity recognition failed, continuing with regex only: %s", exc)
        return result

    for ent in response.entities:
        item = {"name": ent.name.strip(), "salience": ent.salience}
        if ent.type_ == language_v1.types.Entity.Type.PERSON:
            result["persons"].append(item)
        elif ent.type_ == language_v1.types.Entity.Type.LOCATION:
            result["locations"].append(item)
    return result
