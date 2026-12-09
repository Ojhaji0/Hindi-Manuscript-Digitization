"""
Regex patterns and lexicons for Bahi (genealogical ledger) text.

Ported from the original prototype notebook. Patterns are compiled once at import.
"""

import re

_LETTER = r"A-Za-zऀ-ॿ"

# Words that are never part of a name: postpositions, conjunctions, kinship terms
# and date / header keywords. Without this list a name pattern happily swallows
# "राम कुमार बेटा" or "सीता देवी स्त्री" as one name.
NON_NAME_WORDS = frozenset(
    {
        # postpositions and conjunctions
        "के",
        "की",
        "का",
        "कि",
        "कु",
        "व",
        "और",
        "तथा",
        # kinship terms
        "बेट",
        "बेटा",
        "बेटी",
        "पोता",
        "पोती",
        "नाती",
        "पिता",
        "दादा",
        "परदादा",
        "माता",
        "मामा",
        "भाई",
        "भतीजा",
        "पत्नी",
        "पति",
        "पतोह",
        "पतोहू",
        "लड़का",
        "लडका",
        "लड़की",
        "स्त्री",
        "साये",
        # headers and dates
        "वासी",
        "जात",
        "मिती",
        "मिटी",
        "दिनांक",
        "सम्बत",
        "सुदी",
        "वदी",
        "बदी",
    }
)
_NON_NAME_RE = "|".join(sorted((re.escape(w) for w in NON_NAME_WORDS), key=len, reverse=True))

NAME_PART = rf"(?!(?:{_NON_NAME_RE})(?![{_LETTER}]))[{_LETTER}]+(?:-[{_LETTER}]+)*"
MULTI_WORD_NAME = rf"{NAME_PART}(?:\s+{NAME_PART}){{0,2}}"
# One or more names joined by commas or व / और / तथा: "गोपाल व मदन तथा किशन".
NAME_LIST = rf"{MULTI_WORD_NAME}(?:\s*(?:,|।|;|/|\s(?:व|और|तथा)\s)\s*{MULTI_WORD_NAME})*"

PRIMARY_MARKERS_RAW = sorted(
    [
        "प्राग साये",
        "प्राग",
        "आदि",
        "प्रा०मु०",
        "प्रा0मु0",
        "प्रा०",
        "प्रा0",
        "प्रत्",
        "प्रगोकल",
        "प्र.",
        "प्र0",
        "प्र。",
        "ठाο",
        "ठाग्र",
        "डा0",
        "मो0",
        "ठाप्पारधी प्र。",
        "प्रारोज",
    ],
    key=len,
    reverse=True,
)

MARKERS_RE = "|".join(re.escape(m.lstrip("'\"• ")) for m in PRIMARY_MARKERS_RAW)
_NAME_CAP = rf"{MULTI_WORD_NAME}(?:\s+स्त्री\s+{MULTI_WORD_NAME})?|{NAME_PART}स्त्री{MULTI_WORD_NAME}|{MULTI_WORD_NAME}"

PRIMARY_PERSON_MARKERS = re.compile(rf"({MARKERS_RE})\s*({_NAME_CAP})")
PRIMARY_PERSON_SELF_REL = re.compile(
    rf"({MARKERS_RE})\s*({_NAME_CAP})\s*(की|का|के)\s*(पतोह‌?|पतोहू‌?|लड़‌?का|लडका|बेटी|लड़की|पत्नी)"
)
IMPLICIT_PRIMARY_BETA_POTA = re.compile(
    rf"^({MULTI_WORD_NAME}(?:\sशर्मा)?)\s+(बेटा|पोता|नाती)\s+({MULTI_WORD_NAME})\s*(?:के)?(?=\s|$)"
)

SELF_REL_TO_ANCESTOR = [
    # "बेटा X" and the abbreviation "बेट X" both name the father.
    ("पिता", re.compile(rf"बेटा?(?![{_LETTER}])\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
    ("दादा", re.compile(rf"पोता\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
    ("परदादा", re.compile(rf"^पो-\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
]
OWNER_OF_REL = [
    ("लड़का", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:लड़‌?का|लडका)\s*({NAME_LIST})")),
    ("बेटी", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:बेटी|लड़की)\s*({NAME_LIST})")),
    ("पत्नी", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:पतोह‌?|पतोहू‌?)\s*({MULTI_WORD_NAME})")),
]
_NLC = rf"({NAME_LIST})"
# "के / की / का <relation> <names>" continues from the current subject.
_POSS = r"(?:के|की|का)"
IMPLIED_SUBJECT_REL = [
    ("भाई", re.compile(rf"^{_POSS}\s+भाई\s*" + _NLC)),
    ("लड़का", re.compile(rf"^{_POSS}\s+(?:लड़‌?का|लडका)\s*" + _NLC)),
    ("बेटा", re.compile(rf"^{_POSS}\s+बेटा\s*" + _NLC)),
    ("बेटी", re.compile(rf"^{_POSS}\s+बेटी\s*" + _NLC)),
    ("लड़की", re.compile(rf"^{_POSS}\s+लड़की\s*" + _NLC)),
    ("पत्नी", re.compile(rf"^{_POSS}\s+पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"^{_POSS}\s+(?:पतोह‌?|पतोहू‌?)\s*({MULTI_WORD_NAME})")),
    ("पिता", re.compile(rf"^{_POSS}\s+पिता\s*({MULTI_WORD_NAME})")),
    ("दादा", re.compile(rf"^{_POSS}\s+दादा\s*({MULTI_WORD_NAME})")),
    ("माता", re.compile(rf"^{_POSS}\s+(?:साये\s+)?माता\s*({MULTI_WORD_NAME})")),
    ("मामा", re.compile(rf"^{_POSS}\s+मामा\s*({MULTI_WORD_NAME})")),
]
IMPLIED_DIRECT_REL = [
    ("भाई", re.compile(rf"^भाई\s*({NAME_LIST})")),
    ("लड़का", re.compile(rf"^लड़का\s*({NAME_LIST})")),
    ("बेटा", re.compile(rf"^बेटा\s*({NAME_LIST})")),
    ("बेटी", re.compile(rf"^बेटी\s*({NAME_LIST})")),
    ("लड़की", re.compile(rf"^लड़की\s*({NAME_LIST})")),
    ("पिता", re.compile(rf"^पिता\s*({MULTI_WORD_NAME})")),
    ("दादा", re.compile(rf"^दादा\s*({MULTI_WORD_NAME})")),
    ("पोता", re.compile(rf"^पोता\s*({MULTI_WORD_NAME})")),
    ("पत्नी", re.compile(rf"^पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"^पतोह‌?\s*({MULTI_WORD_NAME})")),
    ("पतोहू", re.compile(rf"^पतोहू‌?\s*({MULTI_WORD_NAME})")),
    ("भतीजा", re.compile(rf"^भतीजा\s*({NAME_LIST})")),
    ("माता", re.compile(rf"^माता\s*({MULTI_WORD_NAME})")),
    ("मामा", re.compile(rf"^मामा\s*({MULTI_WORD_NAME})")),
]
OWNER_KE_REL = [
    ("भाई", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+भाई\s*({NAME_LIST})")),
    ("लड़का", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+लड़का\s*({NAME_LIST})")),
    ("बेटा", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+बेटा\s*({NAME_LIST})")),
    ("पिता", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+पिता\s*({MULTI_WORD_NAME})")),
    ("पोता", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+पोता\s*({MULTI_WORD_NAME})")),
]
EXPLICIT_PAIR_REL = [
    ("लड़का", re.compile(rf"^({MULTI_WORD_NAME})\s+(?:लड़‌?का|लडका)\s+({MULTI_WORD_NAME})(?=\s|$)")),
    ("बेटा", re.compile(rf"^({MULTI_WORD_NAME})\s+बेटा\s+({MULTI_WORD_NAME})(?=\s|$)")),
    ("भाई", re.compile(rf"^({MULTI_WORD_NAME})\s+भाई\s+({MULTI_WORD_NAME})(?=\s|$)")),
]

INVALID_PARTICLES = NON_NAME_WORDS | {
    "संग",
    "संगे",
    "साथै",
    "साधै",
    "वाल",
    "वाला",
    "वाले",
    "जी",
}
# Last words that mark a woman's name ("सीता देवी", "गंगा बाई").
FEMALE_NAME_SUFFIXES = frozenset({"देवी", "बाई", "कुमारी", "बेगम"})
KNOWN_SURNAMES = {
    "शर्मा",
    "सिंह",
    "कुमार",
    "पाठक",
    "जोशी",
    "शुक्ला",
    "महतो",
    "प्रसाद",
    "लाल",
    "यादव",
    "गुप्ता",
    "वर्मा",
    "देवी",
    "बाई",
    "तिवारी",
    "पाण्डेय",
    "मिश्रा",
    "चौधरी",
    "श्रीवास्तव",
    "खंगार",
    "राठौर",
    "तोमर",
    "सोदिया",
    "बघेले",
    "कुशवाहा",
}
KNOWN_CASTES = [
    "राजपूत",
    "राजावत",
    "ब्राह्मण",
    "शुक्ला",
    "पाठक",
    "जोशी",
    "ठाकुर",
    "गुजर",
    "यादव",
    "बघेल",
    "शर्मा",
    "वर्मा",
]

HINDI_MONTH_MAP = {
    "चैत": "चैत्र",
    "चैत्र": "चैत्र",
    "बैसाख": "वैशाख",
    "वैशाख": "वैशाख",
    "जेठ": "ज्येष्ठ",
    "ज्येष्ठ": "ज्येष्ठ",
    "असाढ़": "आषाढ़",
    "असाढ": "आषाढ़",
    "आषाढ़": "आषाढ़",
    "सावन": "श्रावण",
    "श्रावण": "श्रावण",
    "भादो": "भाद्रपद",
    "भादों": "भाद्रपद",
    "भादौं": "भाद्रपद",
    "भाद्रपद": "भाद्रपद",
    "अश्विन": "आश्विन",
    "कुआर": "आश्विन",
    "क्वार": "आश्विन",
    "कुंवार": "आश्विन",
    "आसोज": "आश्विन",
    "आश्विन": "आश्विन",
    "कातिक": "कार्तिक",
    "कार्तिक": "कार्तिक",
    "अगहन": "मार्गशीर्ष",
    "मार्गशीर्ष": "मार्गशीर्ष",
    "पूस": "पौष",
    "पौष": "पौष",
    "माघ": "माघ",
    "माह": "माघ",
    "फागुन": "फाल्गुन",
    "फाल्गुन": "फाल्गुन",
}
HINDI_MONTH_TO_NUM = {
    "चैत्र": 1,
    "वैशाख": 2,
    "ज्येष्ठ": 3,
    "आषाढ़": 4,
    "श्रावण": 5,
    "भाद्रपद": 6,
    "आश्विन": 7,
    "कार्तिक": 8,
    "मार्गशीर्ष": 9,
    "पौष": 10,
    "माघ": 11,
    "फाल्गुन": 12,
}
# Longest first, so "भादों" is not matched as "भादो" with a stray "ं" left over.
_MONTH_RE = "|".join(re.escape(k) for k in sorted(HINDI_MONTH_MAP, key=len, reverse=True))
STANDARD_DATE_RE = re.compile(
    rf"(?:मिती|मिटी\s*)?\s*(?P<month_name>{_MONTH_RE})"
    r"\s*(?:(?P<paksha>सुदी|वदी|बदी)\s*(?P<day>\d{1,2}))?"
    r"\s*(?:(?:सम्बत्?|सम्बर|सं\.?)\s*(?P<year>\d{4}))?"
)
DATE_DDMMYYYY_RE = re.compile(r"(?:दिनांक\s*)?(?P<day>\d{2})(?P<month>\d{2})/(?P<year>\d{4})")
DATE_DD_MM_YY_RE = re.compile(
    r"(?P<day>\d{1,2})[-./](?P<month>\d{1,2})[-./](?P<year>\d{2}(?:\d{2})?)"
)
PAKSHA_TITHI_RE = re.compile(r"^(सुदी|वदी|बदी)\s*(\d{1,2}|च|छ)")
BAHI_RE = re.compile(r"(बही|वही)\s*([^\s]*(?:\s*की)?)\s*(?:नम्बर|नं\.?|No\.?|नम्वर)\s*([^\s]+)")
FOLIO_RE = re.compile(r"(पद्मा|पन्ना|पत्र)\s*(\d+)", re.IGNORECASE)
