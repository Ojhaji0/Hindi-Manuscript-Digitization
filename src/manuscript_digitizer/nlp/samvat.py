"""
Vikram Samvat (Hindu lunisolar calendar) dates to Gregorian dates.

Ledgers date a ritual as month, fortnight, tithi and Samvat year, for example
"चैत सुदी 5 सम्बत 2001". Turning that into a Gregorian date needs the positions
of the Sun and the Moon, because every Hindu month starts at a new moon and
every day carries the tithi (lunar day) that is current at sunrise.

This module computes those positions itself, with the series from Jean Meeus,
*Astronomical Algorithms* (2nd ed.): chapter 25 for the Sun and the main terms
of chapter 47 for the Moon. A tithi depends only on the angle between the
Moon and the Sun, so nutation cancels out, and the truncated series are good to
about 0.01°, about a minute of tithi time. That is close enough for a civil
date, except when a tithi ends within a few minutes of sunrise.

Calendar rules:

- A lunar month runs from one new moon to the next (amanta). It is named
  after the sidereal sign (Lahiri ayanamsa) the Sun is in when it starts: Sun
  in Pisces gives Chaitra. A month in which the Sun enters no new sign is an
  adhik (leap) month and repeats the next month's name.
- The Samvat year starts with Chaitra and is the Gregorian year + 57 at its
  start (Chaitradi Vikram Samvat, as in North India).
- North Indian ledgers count months purnimanta, from full moon to full moon:
  "चैत बदी" (the waning half of Chaitra) is the fortnight *before* Chaitra
  sudi, that is, the waning half of the amanta month Phalguna. Following the
  ledgers, that fortnight closes the Samvat year it is dated in.
- The civil date of a tithi is the day at whose sunrise it is current. A tithi
  that begins after one sunrise and ends before the next (kshaya) gets the
  day in which it falls.

Sunrise is computed for New Delhi by default. Dates around 1600–2200 CE
are supported. Delta T (under two minutes in that range) is ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import List, Optional, Tuple

J2000 = 2451545.0
SYNODIC_MONTH = 29.530588853  # mean days from new moon to new moon
_JD_ORDINAL_OFFSET = 1721424.5  # JD at 0h UT of the day with ordinal 0

# Month names in Samvat order, in the standard spelling used by the NLP stage.
MONTHS = (
    "चैत्र",
    "वैशाख",
    "ज्येष्ठ",
    "आषाढ़",
    "श्रावण",
    "भाद्रपद",
    "आश्विन",
    "कार्तिक",
    "मार्गशीर्ष",
    "पौष",
    "माघ",
    "फाल्गुन",
)

SHUKLA = "shukla"  # सुदी: waxing fortnight, new moon to full moon
KRISHNA = "krishna"  # बदी / वदी: waning fortnight, full moon to new moon


@dataclass(frozen=True)
class Location:
    """Where sunrise is computed: latitude and longitude in degrees, UTC offset in hours."""

    latitude: float
    longitude: float
    utc_offset: float = 5.5


NEW_DELHI = Location(28.6139, 77.2090)

MIN_SAMVAT_YEAR = 1657  # 1600 CE
MAX_SAMVAT_YEAR = 2257  # 2200 CE


# --------------------------------------------------------------------------
# Astronomy


def _sin(deg: float) -> float:
    return math.sin(math.radians(deg))


def _cos(deg: float) -> float:
    return math.cos(math.radians(deg))


def _centuries(jd: float) -> float:
    return (jd - J2000) / 36525.0


def _signed(deg: float) -> float:
    """An angle in (-180, 180]."""
    deg = deg % 360.0
    return deg - 360.0 if deg > 180.0 else deg


def _nutation_in_longitude(t: float) -> float:
    """Main term of the nutation in longitude, in degrees."""
    return -0.00478 * _sin(125.04452 - 1934.136261 * t)


def sun_longitude(jd: float) -> float:
    """Apparent tropical longitude of the Sun in degrees (Meeus chapter 25)."""
    t = _centuries(jd)
    mean_longitude = 280.46646 + 36000.76983 * t + 0.0003032 * t * t
    anomaly = 357.52911 + 35999.05029 * t - 0.0001537 * t * t
    centre = (
        (1.914602 - 0.004817 * t - 0.000014 * t * t) * _sin(anomaly)
        + (0.019993 - 0.000101 * t) * _sin(2 * anomaly)
        + 0.000289 * _sin(3 * anomaly)
    )
    aberration = -0.00569
    return (mean_longitude + centre + aberration + _nutation_in_longitude(t)) % 360.0


# Periodic terms for the Moon's longitude (Meeus table 47.A): multiples of
# D, M, M', F and the coefficient in millionths of a degree.
_MOON_TERMS: Tuple[Tuple[int, int, int, int, int], ...] = (
    (0, 0, 1, 0, 6288774),
    (2, 0, -1, 0, 1274027),
    (2, 0, 0, 0, 658314),
    (0, 0, 2, 0, 213618),
    (0, 1, 0, 0, -185116),
    (0, 0, 0, 2, -114332),
    (2, 0, -2, 0, 58793),
    (2, -1, -1, 0, 57066),
    (2, 0, 1, 0, 53322),
    (2, -1, 0, 0, 45758),
    (0, 1, -1, 0, -40923),
    (1, 0, 0, 0, -34720),
    (0, 1, 1, 0, -30383),
    (2, 0, 0, -2, 15327),
    (0, 0, 1, 2, -12528),
    (0, 0, 1, -2, 10980),
    (4, 0, -1, 0, 10675),
    (0, 0, 3, 0, 10034),
    (4, 0, -2, 0, 8548),
    (2, 1, -1, 0, -7888),
    (2, 1, 0, 0, -6766),
    (1, 0, -1, 0, -5163),
    (1, 1, 0, 0, 4987),
    (2, -1, 1, 0, 4036),
    (2, 0, 2, 0, 3994),
    (4, 0, 0, 0, 3861),
    (2, 0, -3, 0, 3665),
    (0, 1, -2, 0, -2689),
    (2, 0, -1, 2, -2602),
    (2, -1, -2, 0, 2390),
    (1, 0, 1, 0, -2348),
    (2, -2, 0, 0, 2236),
    (0, 1, 2, 0, -2120),
    (0, 2, 0, 0, -2069),
    (2, -2, -1, 0, 2048),
    (2, 0, 1, -2, -1773),
    (2, 0, 0, 2, -1595),
    (4, -1, -1, 0, 1215),
    (0, 0, 2, 2, -1110),
    (3, 0, -1, 0, -892),
    (2, 1, 1, 0, -810),
    (4, -1, -2, 0, 759),
    (0, 2, -1, 0, -713),
    (2, 2, -1, 0, -700),
    (2, 1, -2, 0, 691),
    (2, -1, 0, -2, 596),
    (4, 0, 1, 0, 549),
    (0, 0, 4, 0, 537),
    (4, -1, 0, 0, 520),
    (1, 0, -2, 0, -487),
    (2, 1, 0, -2, -399),
    (0, 0, 2, -2, -381),
    (1, 1, 1, 0, 351),
    (3, 0, -2, 0, -340),
    (4, 0, -3, 0, 330),
    (2, -1, 2, 0, 327),
    (0, 2, 1, 0, -323),
    (1, 1, -1, 0, 299),
    (2, 0, 3, 0, 294),
)


def moon_longitude(jd: float) -> float:
    """Apparent tropical longitude of the Moon in degrees (Meeus chapter 47)."""
    t = _centuries(jd)
    t2, t3, t4 = t * t, t**3, t**4
    mean_longitude = (
        218.3164477 + 481267.88123421 * t - 0.0015786 * t2 + t3 / 538841 - t4 / 65194000
    )
    elongation = 297.8501921 + 445267.1114034 * t - 0.0018819 * t2 + t3 / 545868 - t4 / 113065000
    sun_anomaly = 357.5291092 + 35999.0502909 * t - 0.0001536 * t2 + t3 / 24490000
    moon_anomaly = 134.9633964 + 477198.8675055 * t + 0.0087414 * t2 + t3 / 69699 - t4 / 14712000
    latitude_arg = 93.2720950 + 483202.0175233 * t - 0.0036539 * t2 - t3 / 3526000 + t4 / 863310000
    eccentricity = 1 - 0.002516 * t - 0.0000074 * t2

    total = 0.0
    for d, m, mp, f, coefficient in _MOON_TERMS:
        term = coefficient * _sin(
            d * elongation + m * sun_anomaly + mp * moon_anomaly + f * latitude_arg
        )
        total += term * eccentricity ** abs(m)
    a1 = 119.75 + 131.849 * t
    a2 = 53.09 + 479264.290 * t
    total += 3958 * _sin(a1) + 1962 * _sin(mean_longitude - latitude_arg) + 318 * _sin(a2)
    return (mean_longitude + total / 1e6 + _nutation_in_longitude(t)) % 360.0


def lunar_phase(jd: float) -> float:
    """Angle of the Moon ahead of the Sun, 0–360°: 0 at new moon, 180 at full moon."""
    return (moon_longitude(jd) - sun_longitude(jd)) % 360.0


def tithi_at(jd: float) -> int:
    """The tithi current at ``jd``: 1–15 in the waxing half, 16–30 in the waning half."""
    return int(lunar_phase(jd) // 12.0) + 1


def lahiri_ayanamsa(jd: float) -> float:
    """Lahiri (Chitrapaksha) ayanamsa in degrees, linear in time: good to about 0.01°."""
    return 23.85306 + 1.39722 * _centuries(jd)


def sidereal_sign(jd: float) -> int:
    """The sidereal sign of the Sun: 0 is Aries (Mesha), 11 is Pisces (Meena)."""
    return int(((sun_longitude(jd) - lahiri_ayanamsa(jd)) % 360.0) // 30.0)


def new_moon_near(jd: float) -> float:
    """The new moon nearest to ``jd`` (within half a month), as a Julian day."""
    for _ in range(20):
        step = _signed(lunar_phase(jd)) / (360.0 / SYNODIC_MONTH)
        jd -= step
        if abs(step) < 1e-6:
            break
    return jd


def jd_from_date(day: date) -> float:
    """Julian day at 0h UT of ``day``."""
    return day.toordinal() + _JD_ORDINAL_OFFSET


def local_date(jd: float, location: Location = NEW_DELHI) -> date:
    """The local civil date at ``jd``."""
    return date.fromordinal(math.floor(jd + location.utc_offset / 24.0 - _JD_ORDINAL_OFFSET))


def sunrise(day: date, location: Location = NEW_DELHI) -> float:
    """Julian day of sunrise (upper limb on the horizon, with refraction) on ``day``."""
    jd = jd_from_date(day) + (6.0 - location.longitude / 15.0) / 24.0  # about 6 am local time
    for _ in range(4):
        t = _centuries(jd)
        longitude = sun_longitude(jd)
        obliquity = 23.439291 - 0.0130042 * t
        declination = math.degrees(math.asin(_sin(obliquity) * _sin(longitude)))
        right_ascension = math.degrees(
            math.atan2(_cos(obliquity) * _sin(longitude), _cos(longitude))
        )
        cos_hour_angle = (_sin(-0.833) - _sin(location.latitude) * _sin(declination)) / (
            _cos(location.latitude) * _cos(declination)
        )
        hour_angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_hour_angle))))
        sidereal_time = 280.46061837 + 360.98564736629 * (jd - J2000) + location.longitude
        step = _signed(right_ascension - hour_angle - sidereal_time) / 360.98564736629
        jd += step
        if abs(step) < 1e-6:
            break
    return jd


# --------------------------------------------------------------------------
# Calendar


@dataclass(frozen=True)
class LunarMonth:
    """An amanta month: from the new moon at ``start`` to the one at ``end``."""

    name: int  # index into MONTHS
    adhik: bool
    start: float
    end: float


@lru_cache(maxsize=256)
def _months_of_year(samvat_year: int) -> Tuple[LunarMonth, ...]:
    """The amanta months of a Samvat year, starting with (adhik or nija) Chaitra."""
    gregorian_year = samvat_year - 57
    # The year starts between mid-March and mid-April; start the search before that.
    jd = new_moon_near(jd_from_date(date(gregorian_year, 2, 20)))
    months: List[LunarMonth] = []
    while len(months) < 16:
        end = new_moon_near(jd + SYNODIC_MONTH)
        start_sign, end_sign = sidereal_sign(jd), sidereal_sign(end)
        months.append(LunarMonth((start_sign + 1) % 12, start_sign == end_sign, jd, end))
        jd = end
    first = next(i for i, m in enumerate(months) if m.name == 0)
    year = [months[first]]
    for month in months[first + 1 :]:
        # The next Chaitra starts the next year, unless it follows an adhik Chaitra.
        if month.name == 0 and not (year[-1].name == 0 and year[-1].adhik):
            break
        year.append(month)
    return tuple(year)


def _find_month(samvat_year: int, name: int, adhik: bool) -> Optional[LunarMonth]:
    for month in _months_of_year(samvat_year):
        if month.name == name and month.adhik == adhik:
            return month
    return None


def _date_of_tithi(month: LunarMonth, tithi: int, location: Location) -> date:
    """The civil day whose sunrise falls in ``tithi`` of ``month``, or the kshaya day."""
    day = local_date(month.start, location)
    last = local_date(month.end, location)
    previous: Optional[date] = None
    while day <= last:
        rise = sunrise(day, location)
        if month.start < rise < month.end:
            current = tithi_at(rise)
            if current == tithi:
                return day
            if current > tithi:
                # The tithi began and ended between two sunrises.
                return previous or day - timedelta(days=1)
            previous = day
        day += timedelta(days=1)
    # Amavasya ends at the next new moon; when no sunrise falls in it, it is that day.
    return last


def samvat_to_gregorian(
    samvat_year: int,
    month: str,
    paksha: str,
    tithi: int,
    *,
    purnimanta: bool = True,
    adhik: bool = False,
    location: Location = NEW_DELHI,
) -> Optional[date]:
    """
    Convert a Vikram Samvat date to a Gregorian date.

    ``month`` is a name from ``MONTHS``; ``paksha`` is ``SHUKLA`` or ``KRISHNA``;
    ``tithi`` is 1–15 (15 is purnima in the waxing half, amavasya in the waning
    half; 30 is also accepted for amavasya). With ``purnimanta`` (North Indian
    usage) the waning half of a month is the one before its waxing half.
    ``adhik`` picks the leap month of that name. Returns None for an invalid
    date or a year outside the supported range.
    """
    if month not in MONTHS or paksha not in (SHUKLA, KRISHNA):
        return None
    if not MIN_SAMVAT_YEAR <= samvat_year <= MAX_SAMVAT_YEAR:
        return None
    if paksha == KRISHNA and tithi == 30:
        tithi = 15
    if not 1 <= tithi <= 15:
        return None

    name = MONTHS.index(month)
    if paksha == KRISHNA and purnimanta:
        name = (name - 1) % 12
    lunar_month = _find_month(samvat_year, name, adhik)
    if lunar_month is None:
        return None
    number = tithi if paksha == SHUKLA else 15 + tithi
    return _date_of_tithi(lunar_month, number, location)
