"""Public entry point: clean → segment → NER → relation extraction → validate."""

from __future__ import annotations

import re
import warnings
from typing import Dict, List, Optional

from ..models import PersonRecord
from .entities import extract_entities
from .patterns import BAHI_RE, KNOWN_SURNAMES
from .relations import extract_from_paragraph
from .text import NEWLINE_MARKER, clean_text, segment_paragraphs
from .validation import validate_records

# "ठाकुर (राठौर) वासी ग्वालियर के", "जात राजपूत वासी आगरा", "राजपूत तोमर वासी नई दिल्ली"
_PLACE_WORD = r"[^\s(),।]+"
_PLACE_HEADER_RE = re.compile(
    r"^[•'\"\s]*(?:जात\s+)?"
    r"(?P<caste>[^\s(),।]+)"
    r"(?:\s*\((?P<subcaste_paren>[^)]+)\)|\s+(?P<subcaste>(?!वासी\s)[^\s(),।]+))?"
    rf"\s*वासी\s+(?P<place>{_PLACE_WORD}(?:\s+(?!(?:के|का|की|में)\s*$){_PLACE_WORD})?)"
    r"(?:\s+(?:के|का|की|में))?\s*$"
)


def match_place_header(line: str) -> Optional[Dict[str, str]]:
    """Caste, subcaste and place from a header line, or ``None`` if it is not one."""
    m = _PLACE_HEADER_RE.match(line.replace(NEWLINE_MARKER, " ").strip())
    if not m:
        return None
    return {
        "caste": m.group("caste").strip(),
        "subcaste": (m.group("subcaste_paren") or m.group("subcaste") or "").strip(),
        "place": m.group("place").strip(),
    }


def run_nlp_pipeline(
    raw_ocr_text: str,
    file_name: str = "unknown",
    nlp_client=None,
    hc_instance=None,
    bahi_number: str = "",
    confidence_threshold: float = 0.5,
) -> List[PersonRecord]:
    """
    Full NLP pipeline: clean → segment → NER → relation extraction → validate.
    Returns one ``PersonRecord`` per extracted individual.

    ``hc_instance`` is deprecated and ignored: Vikram Samvat dates are converted
    by ``nlp.samvat``. It will be removed in 2.0.
    """
    if hc_instance is not None:
        warnings.warn(
            "hc_instance is ignored: Samvat dates are converted by nlp.samvat. "
            "It will be removed in 2.0.",
            DeprecationWarning,
            stacklevel=2,
        )
    # Stage 1
    cleaned = clean_text(raw_ocr_text)

    # Detect bahi number from full text
    if not bahi_number:
        m_bahi = BAHI_RE.search(cleaned.replace(NEWLINE_MARKER, "\n"))
        if m_bahi:
            bahi_number = f"{m_bahi.group(1)} {m_bahi.group(2)} {m_bahi.group(3)}".strip()

    # Stage 2. The bahi header ("बही खंगार की नम्बर 12") is metadata, not a person.
    paragraphs = [BAHI_RE.sub("", p).strip() for p in segment_paragraphs(cleaned)]

    # Global context carried across paragraphs
    context = {
        "primary": "",
        "caste": "",
        "subcaste": "",
        "place": "",
        "date_text": "",
        "date_greg": "",
        "folio": "",
    }

    all_records: List[PersonRecord] = []
    undated: List[PersonRecord] = []
    individual_counter = 1

    for idx, para in enumerate(paragraphs):
        if not para.strip():
            continue

        # A "caste (subcaste) वासी place" line sets the context for the entries below it.
        header = match_place_header(para)
        if header:
            context.update(header)
            continue

        # Stage 3 – NER on this paragraph
        para_plain = para.replace(NEWLINE_MARKER, " ")
        nlp_ents = extract_entities(para_plain, nlp_client)

        # Stage 4 – relation extraction
        previous_date = (context.get("date_text", ""), context.get("date_greg", ""))
        individuals, context = extract_from_paragraph(para, idx, context, nlp_ents)
        new_date = (context.get("date_text", ""), context.get("date_greg", ""))

        # A line holding only a date ("मिती चैत सुदी 5 सम्बत 1985") closes the entry
        # above it, so it dates the people listed there that have no date yet.
        if not individuals and new_date != previous_date:
            for rec in undated:
                rec.ritual_date_text, rec.ritual_date_gregorian = new_date
            undated = []

        # Assemble full records
        for ind in individuals:
            given = ind.get("Given Name", "")
            surname = ""
            parts = given.split()
            if len(parts) > 1 and parts[-1] in KNOWN_SURNAMES:
                surname = parts[-1]
                given = " ".join(parts[:-1])

            m_img = re.search(r"(\d+)", file_name)
            record = PersonRecord(
                image_no=m_img.group(1) if m_img else file_name,
                file_name=file_name,
                bahi_number=bahi_number,
                folio_number=ind.get("Folio Number", ""),
                individual_id=f"P{individual_counter:04d}",
                given_name=given,
                surname=surname,
                gender=ind.get("Gender", ""),
                relation=ind.get("Relation", ""),
                caste=ind.get("Caste", ""),
                subcaste=ind.get("Subcaste", ""),
                place=ind.get("From Which Place", ""),
                ritual_date_text=ind.get("Date of Ritual", ""),
                ritual_date_gregorian=ind.get("Date of Ritual (Gregorian)", ""),
                whose_ritual=ind.get("Whose Ritual 1", ""),
                family_id=ind.get("Family Id", ""),
                confidence=ind.get("confidence", 0.5),
                additional_info=ind.get("Additional Information 1", ""),
            )
            all_records.append(record)
            if not record.ritual_date_text:
                undated.append(record)
            individual_counter += 1

    # Stage 5 – validate
    return validate_records(all_records, confidence_threshold)
