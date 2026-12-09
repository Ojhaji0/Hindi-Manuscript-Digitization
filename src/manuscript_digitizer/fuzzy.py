"""
Spelling-tolerant matching for Devanagari names.

The same name is written many ways in Bahi ledgers and in OCR output:
"रामकुमार" / "राम कुमार", "शंकर" / "शन्कर", "बिजय" / "विजय", "सीता" / "सिता".
``match_key`` reduces a name to a key that ignores those differences, and
``score`` compares two keys with an edit-distance ratio from RapidFuzz.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Mapping, Sequence, Tuple, TypeVar

from rapidfuzz import fuzz, process

K = TypeVar("K")

NUKTA = "़"
HALANT = "्"
ANUSVARA = "ं"

# Characters that sound alike or are swapped by scribes and OCR engines.
_SOUND_ALIKE = str.maketrans(
    {
        "ँ": ANUSVARA,  # chandrabindu
        "श": "स",
        "ष": "स",
        "ब": "व",
        "ण": "न",
        "ी": "ि",  # long and short vowel signs
        "ू": "ु",
        "ई": "इ",
        "ऊ": "उ",
        "ॉ": "ो",
        "ऍ": "ए",
        "ॅ": "े",
    }
)
# A half nasal before a consonant is the same sound as an anusvara: शन्कर = शंकर.
_HALF_NASAL = re.compile(f"[ङञणनम]{HALANT}(?=[क-ह])")
_NOT_LETTER = re.compile(r"[^ऀ-ॿa-z0-9]")


def normalize(text: str) -> str:
    """Unicode-normalize, drop nuktas, lowercase Latin text and remove spaces and punctuation."""
    decomposed = unicodedata.normalize("NFD", text or "")
    without_nukta = decomposed.replace(NUKTA, "")
    composed = unicodedata.normalize("NFC", without_nukta).lower()
    return _NOT_LETTER.sub("", composed)


def match_key(text: str) -> str:
    """A key that two spellings of the same name share."""
    key = _HALF_NASAL.sub(ANUSVARA, normalize(text))
    return key.translate(_SOUND_ALIKE)


def score(a: str, b: str) -> float:
    """Similarity of two names from 0 to 100."""
    ka, kb = match_key(a), match_key(b)
    if not ka or not kb:
        return 0.0
    return float(fuzz.ratio(ka, kb))


def best_matches(
    query: str,
    candidates: Mapping[K, Sequence[str]],
    threshold: float = 75.0,
    limit: int = 50,
) -> List[Tuple[K, float]]:
    """
    Rank candidates against ``query``.

    ``candidates`` maps an id to one or more names for it (for example the given
    name and the full name); a candidate scores as its best-matching name.
    Returns ``(id, score)`` pairs, best first, at or above ``threshold``.
    """
    query_key = match_key(query)
    if not query_key:
        return []

    keys: Dict[Tuple[K, int], str] = {}
    for cid, names in candidates.items():
        for i, name in enumerate(names):
            key = match_key(name)
            if key:
                keys[(cid, i)] = key

    best: Dict[K, float] = {}
    for _key, value, (cid, _i) in process.extract(
        query_key, keys, scorer=fuzz.ratio, score_cutoff=threshold, limit=None
    ):
        if value > best.get(cid, -1.0):
            best[cid] = value

    ranked = sorted(best.items(), key=lambda item: -item[1])
    return [(cid, round(value, 1)) for cid, value in ranked[:limit]]
