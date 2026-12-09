"""Stages 1-2 (cleaning and segmentation) and name normalisation helpers."""

from __future__ import annotations

import re
from typing import List

from .patterns import INVALID_PARTICLES

NEWLINE_MARKER = "###NEWLINE###"


def clean_text(raw: str) -> str:
    """Stage 1: keep line breaks as markers, collapse spaces, convert Devanagari digits."""
    text = raw.replace("\r", "")
    text = text.replace("\n", NEWLINE_MARKER)
    text = re.sub(r"[ \t]+", " ", text).strip()
    table = str.maketrans("०१२३४५६७८९", "0123456789")
    return text.translate(table)


def segment_paragraphs(cleaned: str) -> List[str]:
    """Stage 2: one paragraph per manuscript line."""
    parts = cleaned.split(NEWLINE_MARKER)
    return [p.strip() for p in parts if p.strip()]


def clean_name(raw: str) -> str:
    """Strip postpositions and stray punctuation around a name."""
    if not raw:
        return ""
    name = raw.strip()
    for suffix in [" की", " के", " का", " कि", " कु"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)].strip()
    name = re.sub(r"^\s*[^A-Za-zऀ-ॿ\-(\[]+", "", name, flags=re.UNICODE)
    name = re.sub(r"[^A-Za-zऀ-ॿ\s\-()]+$", "", name, flags=re.UNICODE)
    return name.strip("(). ")


def split_conjoined(chunk: str) -> List[str]:
    """Split "राम व श्याम, मोहन" style lists into individual names."""
    if not chunk:
        return []
    norm = re.sub(r"[\s,।;/]+(?:और|तथा)?[\s,।;/]*", " व ", chunk)
    norm = re.sub(r"\s*व\s*", " व ", norm.strip())
    names = []
    for part in norm.split(" व "):
        n = clean_name(part.strip())
        if n and len(n) >= 2 and n.lower() not in INVALID_PARTICLES and not n.isdigit():
            names.append(n)
    return names
