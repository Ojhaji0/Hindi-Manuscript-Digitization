"""
Regex patterns and lexicons for Bahi (genealogical ledger) text.

Ported from the original prototype notebook. Patterns are compiled once at import.
"""

import re

NAME_PART = r"[A-Za-zऀ-ॿ]+(?:-[A-Za-zऀ-ॿ]+)*"
MULTI_WORD_NAME = rf"{NAME_PART}(?:\s+{NAME_PART}){{0,2}}"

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

_MARKERS_RE = "|".join(re.escape(m.lstrip("'\"• ")) for m in PRIMARY_MARKERS_RAW)
_NAME_CAP = rf"{MULTI_WORD_NAME}(?:\s+स्त्री\s+{MULTI_WORD_NAME})?|{NAME_PART}स्त्री{MULTI_WORD_NAME}|{MULTI_WORD_NAME}"

PRIMARY_PERSON_MARKERS = re.compile(rf"({_MARKERS_RE})\s*({_NAME_CAP})")
PRIMARY_PERSON_SELF_REL = re.compile(
    rf"({_MARKERS_RE})\s*({_NAME_CAP})\s*(की|का|के)\s*(पतोह‌?|पतोहू‌?|लड़‌?का|लडका|बेटी|लड़की|पत्नी)"
)
IMPLICIT_PRIMARY_BETA_POTA = re.compile(
    rf"^({MULTI_WORD_NAME}(?:\sशर्मा)?)\s+(बेटा|पोता|नाती)\s+({MULTI_WORD_NAME})\s*(?:के)?(?=\s|$)"
)

SELF_REL_TO_ANCESTOR = [
    ("पिता", re.compile(rf"बेट\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
    ("दादा", re.compile(rf"पोता\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
    ("परदादा", re.compile(rf"^पो-\s*({MULTI_WORD_NAME})(?:\s*कि)?")),
]
OWNER_OF_REL = [
    ("लड़का", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:लड़‌?का|लडका)\s*(.+)")),
    ("बेटी", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:बेटी|लड़की)\s*(.+)")),
    ("पत्नी", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"({MULTI_WORD_NAME})\s+की\s+(?:पतोह‌?|पतोहू‌?)\s*({MULTI_WORD_NAME})")),
]
_NLC = r"(.+)"
IMPLIED_SUBJECT_REL = [
    ("भाई", re.compile(r"^के\s+भाई\s*" + _NLC)),
    ("लड़का", re.compile(r"^के\s+लड़का\s*" + _NLC)),
    ("बेटा", re.compile(r"^के\s+बेटा\s*" + _NLC)),
    ("बेटी", re.compile(r"^की\s+बेटी\s*" + _NLC)),
    ("लड़की", re.compile(r"^की\s+लड़की\s*" + _NLC)),
    ("पत्नी", re.compile(rf"^की\s+पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"^की\s+(?:पतोह‌?|पतोहू‌?)\s*({MULTI_WORD_NAME})")),
    ("माता", re.compile(rf"^के\s+साये\s+माता\s*({MULTI_WORD_NAME})")),
    ("मामा", re.compile(rf"^के\s+मामा\s*({MULTI_WORD_NAME})")),
]
IMPLIED_DIRECT_REL = [
    ("भाई", re.compile(r"^भाई\s*(.+)")),
    ("लड़का", re.compile(r"^लड़का\s*(.+)")),
    ("बेटा", re.compile(r"^बेटा\s*(.+)")),
    ("बेटी", re.compile(r"^बेटी\s*(.+)")),
    ("लड़की", re.compile(r"^लड़की\s*(.+)")),
    ("पिता", re.compile(rf"^पिता\s*({MULTI_WORD_NAME})")),
    ("दादा", re.compile(rf"^दादा\s*({MULTI_WORD_NAME})")),
    ("पोता", re.compile(rf"^पोता\s*({MULTI_WORD_NAME})")),
    ("पत्नी", re.compile(rf"^पत्नी\s*({MULTI_WORD_NAME})")),
    ("पतोह", re.compile(rf"^पतोह‌?\s*({MULTI_WORD_NAME})")),
    ("पतोहू", re.compile(rf"^पतोहू‌?\s*({MULTI_WORD_NAME})")),
    ("भतीजा", re.compile(r"^भतीजा\s*(.+)")),
    ("माता", re.compile(rf"^माता\s*({MULTI_WORD_NAME})")),
    ("मामा", re.compile(rf"^मामा\s*({MULTI_WORD_NAME})")),
]
OWNER_KE_REL = [
    ("भाई", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+भाई\s*(.+)")),
    ("लड़का", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+लड़का\s*(.+)")),
    ("बेटा", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+बेटा\s*(.+)")),
    ("पिता", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+पिता\s*({MULTI_WORD_NAME})")),
    ("पोता", re.compile(rf"^({MULTI_WORD_NAME})\s+के\s+पोता\s*({MULTI_WORD_NAME})")),
]
EXPLICIT_PAIR_REL = [
    ("लड़का", re.compile(rf"^({MULTI_WORD_NAME})\s+(?:लड़‌?का|लडका)\s+({MULTI_WORD_NAME})(?=\s|$)")),
    ("बेटा", re.compile(rf"^({MULTI_WORD_NAME})\s+बेटा\s+({MULTI_WORD_NAME})(?=\s|$)")),
    ("भाई", re.compile(rf"^({MULTI_WORD_NAME})\s+भाई\s+({MULTI_WORD_NAME})(?=\s|$)")),
]

INVALID_PARTICLES = {
    "के",
    "की",
    "का",
    "व",
    "और",
    "तथा",
    "साये",
    "नाती",
    "पिता",
    "लड़का",
    "बेटा",
    "भाई",
    "दादा",
    "पोता",
    "माता",
    "मामा",
    "पत्नी",
    "पतोह",
    "भतीजा",
    "संग",
    "संगे",
    "साथै",
    "साधै",
    "वाल",
    "वाला",
    "वाले",
    "जी",
}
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
    "आषाढ़": "आषाढ़",
    "सावन": "श्रावण",
    "श्रावण": "श्रावण",
    "भादो": "भाद्रपद",
    "भाद्रपद": "भाद्रपद",
    "अश्विन": "आश्विन",
    "कुआर": "आश्विन",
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
_MONTH_RE = "|".join(re.escape(k) for k, v in HINDI_MONTH_MAP.items() if v)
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
BAHI_RE = re.compile(r"(बही|वही)\s*([^\s]*(?:की)?)\s*(?:नम्बर|नं\.?|No\.?|नम्वर)\s*([^\s]+)")
FOLIO_RE = re.compile(r"(पद्मा|पन्ना|पत्र)\s*(\d+)", re.IGNORECASE)
