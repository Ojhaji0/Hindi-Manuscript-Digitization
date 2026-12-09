"""Vikram Samvat to Gregorian conversion, checked against published festival dates."""

from datetime import date

import pytest

from manuscript_digitizer.nlp import samvat
from manuscript_digitizer.nlp.samvat import KRISHNA, SHUKLA, samvat_to_gregorian

# (Samvat year, month, paksha, tithi, Gregorian date) from published North Indian
# panchangs. Only festivals kept on the day whose sunrise falls in the tithi are
# used: some festivals follow other rules (Akshaya Tritiya 2023 was kept on
# 22 April, though tritiya began after that day's sunrise and was current at
# the next one).
FESTIVALS = [
    # Chaitra sudi 1: the Samvat new year
    (2077, "चैत्र", SHUKLA, 1, date(2020, 3, 25)),
    (2078, "चैत्र", SHUKLA, 1, date(2021, 4, 13)),
    (2079, "चैत्र", SHUKLA, 1, date(2022, 4, 2)),
    (2080, "चैत्र", SHUKLA, 1, date(2023, 3, 22)),
    (2081, "चैत्र", SHUKLA, 1, date(2024, 4, 9)),
    (2082, "चैत्र", SHUKLA, 1, date(2025, 3, 30)),
    # Ram Navami
    (2080, "चैत्र", SHUKLA, 9, date(2023, 3, 30)),
    (2081, "चैत्र", SHUKLA, 9, date(2024, 4, 17)),
    # Akshaya Tritiya
    (2081, "वैशाख", SHUKLA, 3, date(2024, 5, 10)),
    # Buddha Purnima
    (2079, "वैशाख", SHUKLA, 15, date(2022, 5, 16)),
    (2080, "वैशाख", SHUKLA, 15, date(2023, 5, 5)),
    (2081, "वैशाख", SHUKLA, 15, date(2024, 5, 23)),
    # Guru Purnima
    (2079, "आषाढ़", SHUKLA, 15, date(2022, 7, 13)),
    (2080, "आषाढ़", SHUKLA, 15, date(2023, 7, 3)),
    (2081, "आषाढ़", SHUKLA, 15, date(2024, 7, 21)),
    # Nag Panchami: in 2023 after the adhik (leap) Shravana
    (2080, "श्रावण", SHUKLA, 5, date(2023, 8, 21)),
    (2081, "श्रावण", SHUKLA, 5, date(2024, 8, 9)),
    # Ganesh Chaturthi
    (2079, "भाद्रपद", SHUKLA, 4, date(2022, 8, 31)),
    (2080, "भाद्रपद", SHUKLA, 4, date(2023, 9, 19)),
    (2081, "भाद्रपद", SHUKLA, 4, date(2024, 9, 7)),
    # Vasant Panchami: Magha falls in the next Gregorian year
    (2078, "माघ", SHUKLA, 5, date(2022, 2, 5)),
    (2079, "माघ", SHUKLA, 5, date(2023, 1, 26)),
    (2080, "माघ", SHUKLA, 5, date(2024, 2, 14)),
    # Janmashtami (Bhadrapada badi 8, counted purnimanta)
    (2081, "भाद्रपद", KRISHNA, 8, date(2024, 8, 26)),
    # Devshayani Ekadashi
    (2080, "आषाढ़", SHUKLA, 11, date(2023, 6, 29)),
    (2081, "आषाढ़", SHUKLA, 11, date(2024, 7, 17)),
]


@pytest.mark.parametrize(("year", "month", "paksha", "tithi", "expected"), FESTIVALS)
def test_festival_dates(year, month, paksha, tithi, expected):
    assert samvat_to_gregorian(year, month, paksha, tithi) == expected


def test_adhik_month():
    # 2023 had an adhik Shravana from the new moon of 17 July to that of 16 August.
    assert samvat_to_gregorian(2080, "श्रावण", SHUKLA, 1, adhik=True) == date(2023, 7, 18)
    # A year without a leap month of that name gives no date.
    assert samvat_to_gregorian(2081, "श्रावण", SHUKLA, 1, adhik=True) is None


def test_purnimanta_badi_is_the_fortnight_before_sudi():
    badi = samvat_to_gregorian(2081, "भाद्रपद", KRISHNA, 8)
    sudi = samvat_to_gregorian(2081, "भाद्रपद", SHUKLA, 8)
    assert badi is not None and sudi is not None
    assert 14 <= (sudi - badi).days <= 16
    # Amanta (South / West Indian) counting puts the waning half after the waxing half.
    amanta = samvat_to_gregorian(2081, "भाद्रपद", KRISHNA, 8, purnimanta=False)
    assert amanta is not None and 14 <= (amanta - sudi).days <= 16


def test_chaitra_badi_closes_the_year():
    # Chaitra badi (purnimanta) is the last fortnight of the Samvat year it is dated in.
    last = samvat_to_gregorian(2080, "चैत्र", KRISHNA, 15)
    first = samvat_to_gregorian(2081, "चैत्र", SHUKLA, 1)
    assert last is not None and first is not None
    assert (first - last).days == 1


def test_amavasya_as_30():
    assert samvat_to_gregorian(2081, "कार्तिक", KRISHNA, 30) == samvat_to_gregorian(
        2081, "कार्तिक", KRISHNA, 15
    )


def test_every_tithi_of_a_year_moves_forward():
    days = [
        samvat_to_gregorian(2081, month, paksha, tithi, purnimanta=False)
        for month in samvat.MONTHS
        for paksha in (SHUKLA, KRISHNA)
        for tithi in range(1, 16)
    ]
    assert all(d is not None for d in days)
    gaps = [(b - a).days for a, b in zip(days, days[1:])]
    # Consecutive tithis share a day only when one is kshaya, and skip one when one repeats.
    assert all(0 <= gap <= 2 for gap in gaps)
    assert days[0] == date(2024, 4, 9) and days[-1] < date(2025, 3, 30)


@pytest.mark.parametrize(
    "args",
    [
        (2081, "अनजान", SHUKLA, 5),
        (2081, "चैत्र", "middle", 5),
        (2081, "चैत्र", SHUKLA, 0),
        (2081, "चैत्र", SHUKLA, 16),
        (1500, "चैत्र", SHUKLA, 5),
        (2300, "चैत्र", SHUKLA, 5),
    ],
)
def test_invalid_dates(args):
    assert samvat_to_gregorian(*args) is None


def test_new_moon_and_sunrise():
    # New moon of 10 March 2024, 09:00 UT.
    new_moon = samvat.new_moon_near(samvat.jd_from_date(date(2024, 3, 9)))
    assert abs(new_moon - (samvat.jd_from_date(date(2024, 3, 10)) + 9.0 / 24)) < 0.01
    # Sunrise in New Delhi on 21 June 2024 is at 05:23 IST (23:53 UT the day before).
    rise = samvat.sunrise(date(2024, 6, 21))
    minutes_ut = (rise - samvat.jd_from_date(date(2024, 6, 20))) * 1440
    assert abs(minutes_ut - (23 * 60 + 53)) < 3


PAGE = "प्रा0 हरि सिंह बेटा मोहन सिंह\nमिती चैत सुदी 5 सम्बत 2001"


def test_pipeline_converts_samvat_dates():
    from manuscript_digitizer import run_nlp_pipeline

    records = run_nlp_pipeline(PAGE)
    assert records and {r.ritual_date_gregorian for r in records} == {"1944-03-28"}


def test_hc_instance_is_deprecated_and_ignored():
    from manuscript_digitizer import run_nlp_pipeline

    with pytest.warns(DeprecationWarning, match="hc_instance"):
        records = run_nlp_pipeline(PAGE, hc_instance=object())
    assert records == run_nlp_pipeline(PAGE)
