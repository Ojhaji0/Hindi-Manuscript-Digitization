"""
NLP pipeline for Hindi manuscript entity recognition and relation extraction.

Stages:
  1. clean_text             (text.py)        normalise whitespace, Devanagari digits
  2. segment_paragraphs     (text.py)        one paragraph per manuscript line
  3. extract_entities       (entities.py)    optional Google NLP named entities
  4. extract_from_paragraph (relations.py)   60+ regex patterns for people and relations
  5. validate_records       (validation.py)  confidence-based review flags
"""

from .entities import extract_entities
from .pipeline import run_nlp_pipeline
from .text import clean_text, segment_paragraphs
from .validation import validate_records

__all__ = [
    "clean_text",
    "extract_entities",
    "run_nlp_pipeline",
    "segment_paragraphs",
    "validate_records",
]
