"""
Ground-truth annotation helper.

Instead of annotating from scratch, ``create_template``:
  1. Runs OCR + NLP on an image
  2. Writes a pre-filled JSON file with the pipeline's best guess
  3. Leaves the annotator to correct mistakes rather than type everything

``clean_annotation`` strips the helper keys once an annotation is final.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

from .nlp import run_nlp_pipeline
from .ocr import BackendArg, detect_text

logger = logging.getLogger(__name__)

FIELDS_TO_KEEP = [
    "Given Name",
    "Relation",
    "Gender",
    "Caste",
    "Subcaste",
    "From Which Place",
    "Date of Ritual (Gregorian)",
]

INSTRUCTIONS = (
    "STEP 1: Replace 'ocr_text' with the exact text visible in the image. "
    "STEP 2: In 'records', correct any wrong field values. "
    "STEP 3: Add missing people as new record objects. "
    "STEP 4: Run `manuscript ground-truth clean <file>` to remove helper keys. "
    'Leave a field as "" if the information is absent from the image - do not guess.'
)


def create_template(
    image_path: str,
    output_dir: str,
    use_ocr: bool = True,
    overwrite: bool = False,
    backend: BackendArg = None,
) -> Optional[str]:
    """
    Generate a pre-filled ground-truth JSON for one image.
    Returns the created path, or ``None`` if it already existed and was kept.
    """
    file_name = os.path.basename(image_path)
    out_path = os.path.join(output_dir, f"{os.path.splitext(file_name)[0]}.json")

    if os.path.exists(out_path) and not overwrite:
        logger.info("Skipping %s: %s already exists", file_name, out_path)
        return None

    ocr_text = ""
    records = []
    if use_ocr:
        try:
            ocr_text = detect_text(image_path, use_preprocessing=True, backend=backend)
            if ocr_text.strip():
                records = [r.to_dict() for r in run_nlp_pipeline(ocr_text, file_name=file_name)]
            else:
                logger.warning("No text detected in %s", file_name)
        except Exception as exc:  # noqa: BLE001 - fall back to an empty template
            logger.warning("OCR/NLP failed for %s (%s); writing empty template", file_name, exc)

    clean_records = []
    for rec in records:
        entry = {f: rec.get(f, "") for f in FIELDS_TO_KEEP}
        if rec.get("flagged") or rec.get("confidence", 1.0) < 0.6:
            entry["_NEEDS_REVIEW"] = True
        clean_records.append(entry)
    if not clean_records:
        clean_records = [dict.fromkeys(FIELDS_TO_KEEP, "")]

    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "_instructions": INSTRUCTIONS,
                "file_name": file_name,
                "ocr_text": ocr_text,
                "records": clean_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Created %s (%d records pre-filled)", out_path, len(clean_records))
    return out_path


def clean_annotation(json_path: str) -> None:
    """Remove helper keys (_instructions, _NEEDS_REVIEW) before evaluation."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    data.pop("_instructions", None)
    for rec in data.get("records", []):
        rec.pop("_NEEDS_REVIEW", None)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
