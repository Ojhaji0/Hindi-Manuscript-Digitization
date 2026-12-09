"""Public entry point: clean → segment → NER → relation extraction → validate."""

from __future__ import annotations

import re
from typing import List

from ..models import PersonRecord
from .entities import extract_entities
from .patterns import BAHI_RE, KNOWN_SURNAMES
from .relations import extract_from_paragraph
from .text import NEWLINE_MARKER, clean_text, segment_paragraphs
from .validation import validate_records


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
    """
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

    # Detect pre-loop caste/subcaste/place header
    if paragraphs:
        csp_candidate = paragraphs[0].lstrip("• '\"").strip()
        m_csp = re.match(
            r"^\s*(?P<caste>[^\s(]+)\s*\((?P<subcaste>[^)]+)\)\s*वासी\s*(?P<place>.+)",
            csp_candidate,
        )
        if not m_csp:
            m_csp = re.match(
                r"^\s*(?P<caste>[A-Za-zऀ-ॿ]+(?:\s+[A-Za-zऀ-ॿ]+)?)\s+वासी\s+(?P<place>.+)",
                csp_candidate,
            )
        if m_csp:
            context["caste"] = m_csp.group("caste").strip()
            context["subcaste"] = m_csp.groupdict().get("subcaste", "").strip() or ""
            context["place"] = m_csp.group("place").strip().rstrip(" के")
            paragraphs[0] = ""

    all_records: List[PersonRecord] = []
    undated: List[PersonRecord] = []
    individual_counter = 1

    for idx, para in enumerate(paragraphs):
        if not para.strip():
            continue

        # Stage 3 – NER on this paragraph
        para_plain = para.replace(NEWLINE_MARKER, " ")
        nlp_ents = extract_entities(para_plain, nlp_client)

        # Stage 4 – relation extraction
        previous_date = (context.get("date_text", ""), context.get("date_greg", ""))
        individuals, context = extract_from_paragraph(para, idx, context, nlp_ents, hc_instance)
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
