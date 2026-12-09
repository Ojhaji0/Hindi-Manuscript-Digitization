"""Ritual date extraction: Gregorian dates and Vikram Samvat (Hindu calendar) dates."""

from __future__ import annotations

import re
from datetime import date
from typing import Optional, Tuple

from .patterns import (
    DATE_DD_MM_YY_RE,
    DATE_DDMMYYYY_RE,
    HINDI_MONTH_MAP,
    PAKSHA_TITHI_RE,
    STANDARD_DATE_RE,
)
from .samvat import KRISHNA, SHUKLA, samvat_to_gregorian

_PAKSHAS = {"सुदी": SHUKLA, "वदी": KRISHNA, "बदी": KRISHNA}

_DATE_KEYWORD_RE = re.compile(r"(?:^|\s)(?:दिनांक|मिती|मिटी|तारीख)(?=\s|$)")


def _expand_year(year: str) -> int:
    """Two-digit years mean the most recent such year that is not in the future."""
    value = int(year)
    if len(year) != 2:
        return value
    this_year = date.today().year
    return 2000 + value if 2000 + value <= this_year else 1900 + value


def convert_hindu_date(day_str: str, month_str: str, year_str: str) -> str:
    """
    Gregorian date (YYYY-MM-DD) of a Vikram Samvat date, or "" if it cannot be read.

    ``month_str`` is the month with its fortnight, such as "चैत सुदी" or "भादों बदी".
    Months are counted purnimanta, as in North Indian ledgers.
    """
    parts = month_str.split()
    if len(parts) != 2 or parts[1] not in _PAKSHAS:
        return ""
    month = HINDI_MONTH_MAP.get(parts[0])
    if not month or not day_str.isdigit() or not year_str.isdigit():
        return ""
    result = samvat_to_gregorian(int(year_str), month, _PAKSHAS[parts[1]], int(day_str))
    return result.isoformat() if result else ""


def extract_date(
    remaining: str,
    date_text: str = "",
    date_greg: str = "",
) -> Tuple[str, str, str]:
    """
    Find a ritual date in ``remaining``.

    ``date_text`` / ``date_greg`` are the values carried over from earlier
    paragraphs and are returned unchanged when no new date is found.
    Returns ``(date_text, date_greg, remaining_without_date)``.
    """
    original_date_text = date_text
    temp_month: Optional[str] = None
    temp_paksha: Optional[str] = None
    temp_day: Optional[str] = None
    temp_year: Optional[str] = None

    m_dmy = DATE_DDMMYYYY_RE.search(remaining)
    m_dmy2 = DATE_DD_MM_YY_RE.search(remaining) if not m_dmy else None

    if m_dmy:
        date_text = m_dmy.group(0)
        try:
            d, mo, yr = int(m_dmy.group("day")), int(m_dmy.group("month")), int(m_dmy.group("year"))
            if 1 <= d <= 31 and 1 <= mo <= 12 and 1900 <= yr <= 2300:
                date_greg = f"{yr:04d}-{mo:02d}-{d:02d}"
        except ValueError:
            pass
        remaining = remaining.replace(date_text, "", 1).strip()
    elif m_dmy2:
        date_text = m_dmy2.group(0)
        try:
            d, mo = int(m_dmy2.group("day")), int(m_dmy2.group("month"))
            yr_s = m_dmy2.group("year")
            yr = _expand_year(yr_s)
            if 1 <= d <= 31 and 1 <= mo <= 12 and 1900 <= yr <= 2300:
                date_greg = f"{yr:04d}-{mo:02d}-{d:02d}"
        except ValueError:
            pass
        remaining = remaining.replace(date_text, "", 1).strip()

    m_std = STANDARD_DATE_RE.search(remaining)
    if m_std and not date_text:
        temp_month = m_std.group("month_name")
        temp_day = m_std.group("day")
        temp_year = m_std.group("year")
        temp_paksha = m_std.group("paksha")
        remaining = remaining.replace(m_std.group(0), "", 1).strip()

    m_pt = PAKSHA_TITHI_RE.match(remaining)
    if m_pt and not date_text:
        temp_paksha = m_pt.group(1)
        raw_d = m_pt.group(2)
        temp_day = "8" if raw_d in ("च", "छ") else raw_d
        remaining = remaining[m_pt.end() :].strip()

    if temp_month and temp_day and temp_year and temp_paksha:
        date_text = f"{temp_month} {temp_paksha} {temp_day} सं. {temp_year}"
        date_greg = convert_hindu_date(temp_day, f"{temp_month} {temp_paksha}", temp_year)

    if date_text != original_date_text or temp_month:
        # Drop the keyword that introduced the date ("दिनांक", "मिती") once it is consumed.
        remaining = _DATE_KEYWORD_RE.sub(" ", remaining).strip()
    return date_text, date_greg, remaining
