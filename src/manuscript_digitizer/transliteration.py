"""
Roman-script names: read Devanagari aloud in Latin letters, and match Roman spellings.

People outside the family, and many inside it, type names in Roman script and
spell them as they sound: "Hari Singh", "Shyam Lal", "Balwant", "Seeta". The
ledgers write सिंह, श्याम, बलवंत and सीता. ``romanize`` turns Devanagari into the
Roman spelling a Hindi speaker would write, and ``phonetic_key`` reduces either
script to a key that the common spellings of one name share.

``romanize`` follows Hindi pronunciation rather than the letters. A consonant's
inherent "a" is silent at the end of a word (राम is "ram", not "rama") and between
two syllables that keep their vowels (कमला is "kamla"), but not after a cluster
(पार्वती stays "parvati").
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import List

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}  # fmt: skip
_VOWEL_SIGNS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o",
}  # fmt: skip
_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऍ": "e", "ऑ": "o",
}  # fmt: skip
_HALANT = "्"
_NASALS = {"ं", "ँ"}  # anusvara, chandrabindu
_VISARGA = "ः"
_NUKTA = "़"
_LABIALS = {"प", "फ", "ब", "भ", "म"}
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")


def _sounds(word: str) -> List[List]:
    """
    Split one Devanagari word into ``[consonant, vowel, schwa, letter]`` items.

    ``consonant`` is "" for a vowel letter and "*" for a nasal sign; ``vowel`` is
    None after a halant; ``schwa`` marks the inherent "a" (no vowel sign written).
    """
    out: List[List] = []
    for ch in word:
        if ch in _CONSONANTS:
            out.append([_CONSONANTS[ch], "a", True, ch])
        elif ch in _VOWEL_SIGNS and out and out[-1][0]:
            out[-1][1], out[-1][2] = _VOWEL_SIGNS[ch], False
        elif ch == _HALANT and out and out[-1][0]:
            out[-1][1], out[-1][2] = None, False
        elif ch in _VOWELS:
            out.append(["", _VOWELS[ch], False, ch])
        elif ch in _NASALS:
            out.append(["*", None, False, ch])  # resolved by the next consonant
        elif ch == _VISARGA:
            out.append(["h", None, False, ch])
        elif ch.isdigit() or _LATIN.match(ch):
            out.append([ch.lower(), None, False, ch])
    return out


def _has_vowel(sound: List) -> bool:
    """True for a sound that ends in a vowel (not a nasal, a halant or a visarga)."""
    return sound[1] is not None and sound[0] != "*"


def _is_half(sound: List) -> bool:
    """A consonant written with a halant, the first half of a cluster."""
    return sound[0] not in ("", "*") and sound[1] is None and sound[3] != _VISARGA


def _drop_schwas(sounds: List[List]) -> None:
    """Silence the inherent "a" where Hindi does not say it (in place)."""
    # At the end of a word, unless it follows a cluster: कृष्ण is "krishna".
    if len(sounds) > 1 and sounds[-1][2] and not _is_half(sounds[-2]):
        sounds[-1][1], sounds[-1][2] = None, False
    # Between syllables, V C [a] C V -> V C C V. Right to left, so a deletion
    # further right is seen by the next check.
    for i in range(len(sounds) - 2, 0, -1):
        before, current, after = sounds[i - 1], sounds[i], sounds[i + 1]
        if (
            current[2]
            and _has_vowel(before)  # no cluster before: पार्वती keeps its "a"
            and after[0] not in ("", "*")
            and _has_vowel(after)
        ):
            current[1], current[2] = None, False


def _word_to_latin(word: str) -> str:
    sounds = _sounds(word)
    _drop_schwas(sounds)
    parts: List[str] = []
    for i, (cons, vowel, _schwa, _letter) in enumerate(sounds):
        if cons == "*":
            nxt = sounds[i + 1][3] if i + 1 < len(sounds) else ""
            if nxt in _LABIALS:
                parts.append("m")
            elif nxt == "ह":
                parts.append("ng")  # सिंह -> singh
            else:
                parts.append("n")
            continue
        parts.append(cons + (vowel or ""))
    return "".join(parts)


@lru_cache(maxsize=100_000)
def romanize(text: str) -> str:
    """
    Devanagari in the Roman spelling a Hindi speaker would write.

    ``romanize("हरि सिंह") == "hari singh"``; Latin letters pass through in
    lower case, so text in either script can be given.
    """
    decomposed = unicodedata.normalize("NFD", text or "").replace(_NUKTA, "")
    clean = unicodedata.normalize("NFC", decomposed)
    words = re.findall(r"[ऀ-ॿA-Za-z0-9]+", clean)
    return " ".join(_word_to_latin(w) if _DEVANAGARI.search(w) else w.lower() for w in words)


# Applied in order to each word of a Roman spelling. Each one merges spellings
# of a sound that people write differently; both sides of a comparison go
# through them.
_LOOSE_RULES = [
    (re.compile(r"chh|ch"), "c"),
    (re.compile(r"ph|f"), "f"),
    (re.compile(r"sh"), "s"),
    (re.compile(r"ngh|ng$"), "nh"),  # सिंह: singh, sing
    (re.compile(r"ary$"), "ari"),  # चौधरी: chaudhary, chaudhari
    (re.compile(r"ee"), "i"),
    (re.compile(r"oo"), "u"),
    (re.compile(r"ae"), "ai"),
    (re.compile(r"au|ou"), "o"),  # राठौर = Rathore
    (re.compile(r"([kgtdpbcj])h"), r"\1"),  # aspirates: kh -> k, bh -> b
    (re.compile(r"[bw]"), "v"),
    (re.compile(r"z"), "j"),
    (re.compile(r"q"), "k"),
    (re.compile(r"x"), "ks"),
    (re.compile(r"m(?=[pv])"), "n"),  # anusvara: sambhav = sanbhav
    (re.compile(r"(.)\1+"), r"\1"),  # doubled letters: pappu = papu
]


@lru_cache(maxsize=100_000)
def phonetic_key(text: str) -> str:
    """
    A key shared by the usual spellings of a name, in either script.

    "Hari Singh", "hari sing" and "हरि सिंह" give the same key, as do "Shyam"
    and "श्याम", "Balwant" and "बलवंत", "Seeta" and "सीता".
    """
    words = romanize(text).split()
    for pattern, replacement in _LOOSE_RULES:
        words = [pattern.sub(replacement, word) for word in words]
    return "".join(words)


def has_latin(text: str) -> bool:
    """True when ``text`` contains a Latin letter, so it was typed in Roman script."""
    return bool(_LATIN.search(text or ""))
