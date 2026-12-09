"""
Synthetic Bahi pages with exact ground truth, for reproducible benchmarks.

Real ledger scans cannot be published, so the benchmarks run on generated
pages instead: random (seeded) families written in the ledger's line formats,
together with the records a perfect extractor would return. Rendered to images
and degraded, the same pages measure OCR and preprocessing as well.

The pages are printed text in a known layout. Scores on them show how the
pipeline behaves and catch regressions; they are not a measure of accuracy on
real handwriting, which is lower.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .augmentation import augment_image
from .nlp.dates import convert_hindu_date

MALE_GIVEN = [
    "राम", "श्याम", "हरि", "मोहन", "गोपाल", "शंकर", "रमेश", "दिनेश", "विजय", "अजय",
    "संजय", "फतेह", "बलवंत", "किशन", "गिरधारी", "नारायण", "सूरज", "महेश", "सुरेश",
    "जगदीश", "कैलाश", "प्रेम", "भगवान", "रघुनाथ", "हनुमान", "बद्री",
    "मुकुंद", "लक्ष्मण", "भरत", "उदय", "करण", "माधव", "गोविंद", "केशव", "जीवन",
]  # fmt: skip
MALE_SURNAMES = ["सिंह", "लाल", "कुमार", "प्रसाद", ""]
FEMALE_GIVEN = [
    "सीता", "गीता", "पार्वती", "सरला", "कमला", "गंगा", "शांति", "राधा", "सावित्री",
    "लक्ष्मी", "मीरा", "उमा", "जानकी", "कौशल्या", "सुमित्रा", "रुक्मणी",
]  # fmt: skip
FEMALE_SUFFIXES = ["देवी", "बाई"]
# (caste, subcaste) pairs as the ledgers write them.
CASTES = [
    ("ठाकुर", "राठौर"), ("राजपूत", "तोमर"), ("ब्राह्मण", "शर्मा"), ("जाट", "चौधरी"),
    ("यादव", "अहीर"), ("गुजर", "बघेल"), ("ठाकुर", "सोदिया"), ("राजपूत", "कुशवाहा"),
]  # fmt: skip
PLACES = [
    "ग्वालियर", "आगरा", "मथुरा", "भरतपुर", "झांसी", "भिंड", "मुरैना", "दतिया",
    "धौलपुर", "शिवपुरी", "इटावा", "करौली",
]  # fmt: skip
BAHI_OWNERS = ["खंगार", "पाठक", "जोशी"]
VS_MONTHS = [
    "चैत", "बैसाख", "जेठ", "असाढ़", "सावन", "भादों",
    "क्वार", "कार्तिक", "अगहन", "पूस", "माघ", "फागुन",
]  # fmt: skip
PAKSHAS = ["सुदी", "बदी"]

MALE, FEMALE = "पुरुष", "स्त्री"


@dataclass
class SyntheticPage:
    file_name: str
    lines: List[str]
    # One dict per person, keyed like the ground-truth JSON files.
    records: List[Dict[str, str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def to_ground_truth(self) -> dict:
        return {"file_name": self.file_name, "ocr_text": self.text, "records": self.records}


class _Names:
    """Draws full names that are unique within one page."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set = set()

    def _draw(self, make) -> str:
        for _ in range(1000):
            name = make()
            if name not in self.used:
                self.used.add(name)
                return name
        raise RuntimeError("name pool exhausted")  # pragma: no cover - pools are large

    def male(self) -> str:
        return self._draw(
            lambda: " ".join(
                p for p in (self.rng.choice(MALE_GIVEN), self.rng.choice(MALE_SURNAMES)) if p
            )
        )

    def female(self) -> str:
        return self._draw(
            lambda: f"{self.rng.choice(FEMALE_GIVEN)} {self.rng.choice(FEMALE_SUFFIXES)}"
        )


def _person(name: str, relation: str, gender: str) -> Dict[str, str]:
    return {"Given Name": name, "Relation": relation, "Gender": gender}


def _entry(rng: random.Random, names: _Names) -> Tuple[str, List[Dict[str, str]]]:
    """One ledger line and the persons it names."""
    kind = rng.choice(["lineage", "lineage", "brothers", "wife"])
    if kind == "lineage":
        own, father = names.male(), names.male()
        persons = [
            _person(own, "स्वयं", MALE),
            _person(father, f"पिता ({own} का/की)", MALE),
        ]
        line = f"प्रा0 {own} बेटा {father}"
        if rng.random() < 0.6:
            grandfather = names.male()
            persons.append(_person(grandfather, f"दादा ({own} का/की)", MALE))
            line += f" पोता {grandfather}"
        return line, persons
    if kind == "brothers":
        own = names.male()
        brothers = [names.male() for _ in range(rng.choice([1, 2, 2, 3]))]
        joined = (
            brothers[0] if len(brothers) == 1 else ", ".join(brothers[:-1]) + f" व {brothers[-1]}"
        )
        persons = [_person(own, "स्वयं", MALE)]
        persons += [_person(b, f"भाई ({own} का/की)", MALE) for b in brothers]
        return f"प्रा0 {own} के भाई {joined}", persons
    wife, husband = names.female(), names.male()
    return f"प्रा0 {wife} स्त्री {husband}", [
        _person(wife, f"{husband} की पत्नी", FEMALE),
        _person(husband, f"{wife} के पति", MALE),
    ]


def _date_line(rng: random.Random) -> Tuple[str, str]:
    """A date line and its Gregorian value; Samvat dates are converted with nlp.samvat."""
    if rng.random() < 0.5:
        day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1900, 1975)
        return f"दिनांक {day:02d}/{month:02d}/{year}", f"{year:04d}-{month:02d}-{day:02d}"
    month_name, paksha = rng.choice(VS_MONTHS), rng.choice(PAKSHAS)
    tithi, samvat_year = str(rng.randint(1, 15)), str(rng.randint(1960, 2030))
    gregorian = convert_hindu_date(tithi, f"{month_name} {paksha}", samvat_year)
    return f"मिती {month_name} {paksha} {tithi} सम्बत {samvat_year}", gregorian


def generate_page(index: int, rng: random.Random, image_ext: str = ".png") -> SyntheticPage:
    names = _Names(rng)
    lines = [f"बही {rng.choice(BAHI_OWNERS)} की नम्बर {rng.randint(1, 40)}"]
    records: List[Dict[str, str]] = []
    date_line, gregorian = _date_line(rng)

    for _ in range(rng.choice([1, 1, 2])):
        caste, subcaste = rng.choice(CASTES)
        place = rng.choice(PLACES)
        if rng.random() < 0.5:
            lines.append(f"{caste} ({subcaste}) वासी {place} के")
        else:
            lines.append(f"जात {caste} {subcaste} वासी {place}")
        for _ in range(rng.randint(1, 3)):
            line, persons = _entry(rng, names)
            lines.append(line)
            for p in persons:
                p.update({"Caste": caste, "Subcaste": subcaste, "From Which Place": place})
            records.extend(persons)

    # The ledgers write the ritual date once, at the end of the entry; it applies
    # to everyone on the page.
    lines.append(date_line)
    for r in records:
        r["Date of Ritual (Gregorian)"] = gregorian
    return SyntheticPage(f"synthetic_{index:04d}{image_ext}", lines, records)


def generate_pages(count: int, seed: int = 0, image_ext: str = ".png") -> List[SyntheticPage]:
    """``count`` pages; the same seed always gives the same pages."""
    rng = random.Random(seed)
    return [generate_page(i + 1, rng, image_ext) for i in range(count)]


def write_ground_truth(pages: Sequence[SyntheticPage], folder: str) -> None:
    """One ``<image name>.json`` file per page, in the format ``evaluate accuracy`` reads."""
    os.makedirs(folder, exist_ok=True)
    for page in pages:
        stem = os.path.splitext(page.file_name)[0]
        with open(os.path.join(folder, f"{stem}.json"), "w", encoding="utf-8") as f:
            json.dump(page.to_ground_truth(), f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# Scan defects applied to rendered pages, from clean to hard. "shadow" darkens one
# side of the page (uneven lighting, a curled page); "stains" adds water/oil blots.
DEGRADATIONS: Dict[str, dict] = {
    "clean": {},
    "skewed": {"rotation": 3},
    "faded": {"brightness": 60, "contrast": 0.45},
    "noisy": {"noise_sigma": 40},
    "blurred": {"blur_k": 3},
    "shadow": {"shadow": 0.6},
    "stained": {"stains": 5},
    "worn": {
        "rotation": -2, "brightness": 30, "contrast": 0.7, "noise_sigma": 25, "blur_k": 3,
        "shadow": 0.5,
    },
}  # fmt: skip


def _shadow(img: np.ndarray, strength: float) -> np.ndarray:
    """Darken the page towards one corner, as uneven lighting does."""
    h, w = img.shape[:2]
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    light = 1.0 - strength * np.clip(0.9 * x + 0.5 * y - 0.2, 0, 1)
    return np.clip(img * light[..., None], 0, 255).astype(np.uint8)


def _stains(img: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    import cv2

    out = img.astype(np.float32)
    h, w = img.shape[:2]
    for _ in range(count):
        radius = int(rng.integers(h // 6, h // 3))
        mask = np.zeros((h, w), np.float32)
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(mask, center, radius, 1.0, -1)
        mask = np.asarray(cv2.GaussianBlur(mask, (0, 0), radius / 3))
        out *= (1 - 0.45 * mask)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def render_page(
    page: SyntheticPage,
    path: str,
    font_path: str,
    degradation: Optional[dict] = None,
    seed: int = 0,
    font_size: int = 36,
) -> str:
    """
    Draw the page as dark text on aged-paper background and apply scan defects.

    Devanagari needs Pillow with libraqm for correct shaping; without it the vowel
    signs land in the wrong place and OCR results mean little.
    """
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, font_size)
    line_height = int(font_size * 1.9)
    width = 60 + max(int(font.getlength(line)) for line in page.lines) + 60
    height = 60 + line_height * len(page.lines) + 40
    img = Image.new("RGB", (width, height), (236, 228, 208))
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(page.lines):
        draw.text((60, 50 + i * line_height), line, fill=(40, 30, 25), font=font)

    array = np.ascontiguousarray(np.array(img)[:, :, ::-1])  # RGB → BGR for OpenCV
    degradation = degradation or {}
    rng = np.random.default_rng(seed)
    if degradation.get("shadow"):
        array = _shadow(array, degradation["shadow"])
    if degradation.get("stains"):
        array = _stains(array, degradation["stains"], rng)
    array = augment_image(array, degradation, rng)
    import cv2

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not cv2.imwrite(path, array):
        raise OSError(f"Could not write {path}")
    return path
