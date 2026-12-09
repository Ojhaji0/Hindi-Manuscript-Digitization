"""Stage 5: flag records that need human review."""

from __future__ import annotations

from typing import List

from ..models import PersonRecord


def validate_records(
    records: List[PersonRecord], confidence_threshold: float = 0.5
) -> List[PersonRecord]:
    """Set ``flagged`` on low-confidence records and on names that are clearly not names."""
    for rec in records:
        name = rec.given_name.strip()
        rec.flagged = rec.confidence < confidence_threshold or len(name) < 2 or name.isdigit()
    return records
