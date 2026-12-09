"""
Spelling-tolerant matching for Devanagari names.

The same name is written many ways in Bahi ledgers and in OCR output:
"रामकुमार" / "राम कुमार", "शंकर" / "शन्कर", "बिजय" / "विजय", "सीता" / "सिता".
``match_key`` reduces a name to a key that ignores those differences, and
``score`` compares two keys with an edit-distance ratio from RapidFuzz.

A name typed in Roman script ("Hari Singh", "shyam lal") is compared through
``transliteration.phonetic_key`` instead, which reads both scripts aloud.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Callable, Dict, List, Mapping, Sequence, Tuple, TypeVar

from rapidfuzz import fuzz, process

from .transliteration import has_latin, phonetic_key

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


@lru_cache(maxsize=100_000)  # ledgers repeat the same names over and over
def match_key(text: str) -> str:
    """A key that two spellings of the same name share."""
    key = _HALF_NASAL.sub(ANUSVARA, normalize(text))
    return key.translate(_SOUND_ALIKE)


def key_for(query: str) -> Callable[[str], str]:
    """The key to compare ``query`` with: phonetic for Roman script, else ``match_key``."""
    return phonetic_key if has_latin(query) else match_key


def score(a: str, b: str) -> float:
    """Similarity of two names from 0 to 100, in either script."""
    key = phonetic_key if has_latin(a) or has_latin(b) else match_key
    ka, kb = key(a), key(b)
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
    A query in Roman script ("Hari Singh") is matched phonetically.
    """
    key = key_for(query)
    query_key = key(query)
    if not query_key:
        return []

    # Score each distinct key once: thousands of people share a few hundred names.
    owners: Dict[str, List[K]] = {}
    for cid, names in candidates.items():
        for name in names:
            name_key = key(name)
            if name_key:
                owners.setdefault(name_key, []).append(cid)

    best: Dict[K, float] = {}
    for matched_key, value, _index in process.extract(
        query_key, list(owners), scorer=fuzz.ratio, score_cutoff=threshold, limit=None
    ):
        for cid in owners[matched_key]:
            if value > best.get(cid, -1.0):
                best[cid] = value

    ranked = sorted(best.items(), key=lambda item: -item[1])
    return [(cid, round(value, 1)) for cid, value in ranked[:limit]]
