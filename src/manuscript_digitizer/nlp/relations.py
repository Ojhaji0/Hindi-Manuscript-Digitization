"""Stage 4: relation extraction from one paragraph of a Bahi page."""

from __future__ import annotations

import re
from typing import List, Tuple

from .dates import extract_date
from .patterns import (
    EXPLICIT_PAIR_REL,
    FEMALE_NAME_SUFFIXES,
    FOLIO_RE,
    IMPLICIT_PRIMARY_BETA_POTA,
    IMPLIED_DIRECT_REL,
    IMPLIED_SUBJECT_REL,
    INVALID_PARTICLES,
    MARKERS_RE,
    MULTI_WORD_NAME,
    NAME_PART,
    OWNER_KE_REL,
    OWNER_OF_REL,
    PRIMARY_PERSON_MARKERS,
    PRIMARY_PERSON_SELF_REL,
    SELF_REL_TO_ANCESTOR,
)
from .text import clean_name, split_conjoined

# "जात राजपूत तोमर": caste, then an optional subcaste that is not a primary marker.
_CASTE_LINE_RE = re.compile(rf"जात\s+({NAME_PART})(?:\s+(?!{MARKERS_RE})({NAME_PART}))?")

MALE_RELATIONS = frozenset(
    {"भाई", "लड़का", "बेटा", "पिता", "दादा", "पोता", "मामा", "परदादा", "भतीजा", "पति"}
)
FEMALE_RELATIONS = frozenset({"बेटी", "लड़की", "पत्नी", "पतोह", "पतोहू", "माता"})


def is_female_name(name: str) -> bool:
    """True for names ending in a word such as देवी or बाई."""
    parts = name.split()
    return len(parts) > 1 and parts[-1] in FEMALE_NAME_SUFFIXES


def gender_for_relation(relation_word: str) -> str:
    if relation_word in MALE_RELATIONS:
        return "पुरुष"
    if relation_word in FEMALE_RELATIONS:
        return "स्त्री"
    return ""


def confidence_score(match_type: str) -> float:
    scores = {
        "nlp_entity": 0.92,
        "explicit_marker": 0.85,
        "implicit_marker": 0.70,
        "regex_owner": 0.75,
        "regex_implied": 0.65,
        "regex_pair": 0.80,
        "orphan": 0.30,
    }
    return scores.get(match_type, 0.50)


def extract_from_paragraph(
    para_text: str,
    para_idx: int,
    context: dict,
    nlp_entities: dict,
    hc=None,
) -> Tuple[List[dict], dict]:
    """
    Extract all individual records from a single paragraph.
    Returns (records_list, updated_context).
    """
    individuals = []
    added = set()
    ctx = dict(context)

    text = para_text.lstrip("• ").strip().strip("'\"")
    text = re.sub(r"^\s*(?:\d+\.\s*|\d+\s+)", "", text).strip()

    family_id = f"F{para_idx + 1:03d}"

    # Detect folio
    m_folio = FOLIO_RE.search(text)
    if m_folio:
        ctx["folio"] = f"{m_folio.group(1)} {m_folio.group(2)}"
        text = text[: m_folio.start()] + text[m_folio.end() :]

    # Detect caste/place header on this line
    line_caste, line_subcaste, line_place = (
        ctx.get("caste", ""),
        ctx.get("subcaste", ""),
        ctx.get("place", ""),
    )
    m_jat = _CASTE_LINE_RE.match(text)
    if m_jat:
        line_caste = m_jat.group(1).strip()
        line_subcaste = (m_jat.group(2) or "").strip()
        text = text[m_jat.end() :].strip()
        # A caste line applies to the entries that follow it.
        ctx["caste"], ctx["subcaste"] = line_caste, line_subcaste

    # Enrich location from NLP if not already found
    if not line_place and nlp_entities.get("locations"):
        top_loc = max(nlp_entities["locations"], key=lambda x: x["salience"])
        line_place = top_loc["name"]

    # Detect primary person marker
    m_psr = PRIMARY_PERSON_SELF_REL.search(text)
    m_pm = PRIMARY_PERSON_MARKERS.search(text)
    marker_match = None
    if m_psr and m_pm:
        marker_match = m_psr if m_psr.start() <= m_pm.start() else m_pm
    elif m_psr:
        marker_match = m_psr
    elif m_pm:
        marker_match = m_pm

    primary_name = ""
    primary_is_female = False
    father_name = ""
    husband_name = ""
    wife_name = ""
    confidence_type = "orphan"

    text_after_marker = text

    if marker_match:
        confidence_type = "explicit_marker"
        primary_name = clean_name(marker_match.group(2).strip())
        # In "प्रा0 रामदीन की लड़का सुरेश" the relation describes the names that
        # follow, so extraction resumes at "की लड़का ..." rather than after it.
        resume_at = marker_match.end(2) if marker_match is m_psr else marker_match.end()
        text_after_marker = text[resume_at:].strip()

        m_stri = re.match(rf"^({MULTI_WORD_NAME})\s+स्त्री\s+({MULTI_WORD_NAME})$", primary_name)
        if m_stri:
            wife_name = clean_name(m_stri.group(1))
            husband_name = clean_name(m_stri.group(2))
            primary_name = wife_name
            primary_is_female = True
        else:
            primary_is_female = is_female_name(primary_name)
    else:
        m_imp = IMPLICIT_PRIMARY_BETA_POTA.match(text)
        if m_imp:
            confidence_type = "implicit_marker"
            primary_name = clean_name(m_imp.group(1))
            rel_word = m_imp.group(2)
            ancestor = clean_name(m_imp.group(3))
            if rel_word == "बेटा":
                father_name = ancestor
            else:
                ctx["grandfather"] = ancestor
            text_after_marker = text[m_imp.end() :].strip()

    # Seed primary name from NLP entities if regex failed
    if not primary_name and nlp_entities.get("persons"):
        top_person = max(nlp_entities["persons"], key=lambda x: x["salience"])
        primary_name = top_person["name"]
        confidence_type = "nlp_entity"

    if primary_name:
        ctx["primary"] = primary_name
        ctx["caste"] = line_caste
        ctx["subcaste"] = line_subcaste
        ctx["place"] = line_place
        ctx["date_text"] = ctx.get("date_text", "")
        ctx["date_greg"] = ctx.get("date_greg", "")

        gender = "स्त्री" if primary_is_female else "पुरुष"
        rel_str = "स्वयं"
        if primary_is_female and husband_name:
            rel_str = f"{husband_name} की पत्नी"
        elif father_name:
            rel_str = f"{father_name} का बेटा"

        key = (primary_name.lower(), rel_str)
        if key not in added:
            individuals.append(
                {
                    "Given Name": primary_name,
                    "Relation": rel_str,
                    "Gender": gender,
                    "confidence": confidence_score(confidence_type),
                    "_is_primary": True,
                    "Family Id": family_id,
                }
            )
            added.add(key)

        if husband_name:
            hk = (husband_name.lower(), f"{primary_name} के पति")
            if hk not in added:
                individuals.append(
                    {
                        "Given Name": husband_name,
                        "Relation": f"{primary_name} के पति",
                        "Gender": "पुरुष",
                        "confidence": confidence_score("explicit_marker"),
                        "_is_primary": False,
                        "Family Id": family_id,
                    }
                )
                added.add(hk)

        if father_name:
            fk = (father_name.lower(), f"पिता ({primary_name} का)")
            if fk not in added:
                individuals.append(
                    {
                        "Given Name": father_name,
                        "Relation": f"पिता ({primary_name} का)",
                        "Gender": "पुरुष",
                        "confidence": confidence_score("explicit_marker"),
                        "_is_primary": False,
                        "Family Id": family_id,
                    }
                )
                added.add(fk)

    # Iterative relation extraction
    remaining = text_after_marker
    active_subject = ctx.get("primary", "")
    ITER_LIMIT = 15

    for _ in range(ITER_LIMIT):
        remaining = remaining.lstrip(", ").strip()
        if not remaining:
            break

        matched = False
        all_pattern_groups = [
            ("self_ancestor", SELF_REL_TO_ANCESTOR),
            ("owner_of", OWNER_OF_REL),
            ("owner_ke", OWNER_KE_REL),
            ("implied_ke_ki", IMPLIED_SUBJECT_REL),
            ("implied_direct", IMPLIED_DIRECT_REL),
            ("explicit_pair", EXPLICIT_PAIR_REL),
        ]

        for group_name, patterns in all_pattern_groups:
            for rel_kw, pat in patterns:
                use_search = group_name in ("owner_of", "owner_ke")
                m = pat.search(remaining) if use_search else pat.match(remaining)
                if not m:
                    continue

                names_to_add = []
                owner = active_subject
                conf = confidence_score("regex_implied")

                if group_name == "self_ancestor":
                    raw_anc = m.group(1).strip() if m.lastindex and m.group(1) else ""
                    names_to_add = [raw_anc] if raw_anc else []
                    conf = confidence_score("regex_owner")

                elif group_name in ("owner_of", "owner_ke"):
                    owner_raw = clean_name(m.group(1))
                    related_chunk = m.group(2).strip()
                    if owner_raw and owner_raw.lower() != active_subject.lower():
                        ok = (owner_raw.lower(), "अभिभावक")
                        if ok not in added:
                            individuals.append(
                                {
                                    "Given Name": owner_raw,
                                    "Relation": "अभिभावक",
                                    "Gender": "पुरुष",
                                    "confidence": confidence_score("regex_owner"),
                                    "_is_primary": False,
                                    "Family Id": family_id,
                                }
                            )
                            added.add(ok)
                    owner = owner_raw or active_subject
                    names_to_add = split_conjoined(related_chunk)
                    conf = confidence_score("regex_owner")

                elif group_name in ("implied_ke_ki", "implied_direct"):
                    chunk = m.group(1).strip()
                    if pat.pattern.endswith(rf"({MULTI_WORD_NAME})"):
                        names_to_add = [chunk]
                    else:
                        names_to_add = split_conjoined(chunk)

                elif group_name == "explicit_pair":
                    p1 = clean_name(m.group(1))
                    p2 = clean_name(m.group(2))
                    if p1 and p2:
                        r1 = f"पिता ({p2} का)" if rel_kw in ("लड़का", "बेटा") else f"भाई ({p2} का)"
                        r2 = f"{rel_kw} ({p1} का/की)"
                        g1, g2 = "पुरुष", "पुरुष"
                        for nm, rl, gn in [(p1, r1, g1), (p2, r2, g2)]:
                            k = (nm.lower(), rl)
                            if k not in added:
                                individuals.append(
                                    {
                                        "Given Name": nm,
                                        "Relation": rl,
                                        "Gender": gn,
                                        "confidence": confidence_score("regex_pair"),
                                        "_is_primary": False,
                                        "Family Id": family_id,
                                    }
                                )
                                added.add(k)
                    names_to_add = []
                    conf = confidence_score("regex_pair")

                for raw_n in names_to_add:
                    for n in split_conjoined(raw_n) if len(names_to_add) == 1 else [raw_n]:
                        fn = clean_name(n)
                        if not fn or len(fn) < 2 or fn.lower() in INVALID_PARTICLES or fn.isdigit():
                            continue
                        rel_s = f"{rel_kw} ({owner} का/की)"
                        gdr = gender_for_relation(rel_kw)
                        k = (fn.lower(), rel_s)
                        if k not in added:
                            individuals.append(
                                {
                                    "Given Name": fn,
                                    "Relation": rel_s,
                                    "Gender": gdr,
                                    "confidence": conf,
                                    "_is_primary": False,
                                    "Family Id": family_id,
                                }
                            )
                            added.add(k)

                remaining = remaining[m.end() :].strip()
                matched = True
                break
            if matched:
                break

        if not matched:
            break

    # Date extraction from remaining text
    date_text, date_greg, remaining = extract_date(
        remaining, ctx.get("date_text", ""), ctx.get("date_greg", ""), hc
    )

    ctx["date_text"] = date_text
    ctx["date_greg"] = date_greg

    # Attach date, caste, place to all individuals from this paragraph
    for ind in individuals:
        ind.setdefault("Caste", ctx.get("caste", ""))
        ind.setdefault("Subcaste", ctx.get("subcaste", ""))
        ind.setdefault("From Which Place", ctx.get("place", ""))
        ind.setdefault("Date of Ritual", date_text)
        ind.setdefault("Date of Ritual (Gregorian)", date_greg)
        ind.setdefault("Folio Number", ctx.get("folio", ""))
        ind.setdefault(
            "Whose Ritual 1", ctx.get("primary", "") if not ind.get("_is_primary") else ""
        )
        ind.setdefault("Additional Information 1", "")
        if ind is individuals[-1] and remaining:
            ind["Additional Information 1"] = remaining

    # Orphan line
    if not individuals and remaining:
        individuals.append(
            {
                "Given Name": remaining,
                "Relation": "उल्लेखित (शेष)",
                "Gender": "",
                "Caste": ctx.get("caste", ""),
                "Subcaste": ctx.get("subcaste", ""),
                "From Which Place": ctx.get("place", ""),
                "Date of Ritual": date_text,
                "Date of Ritual (Gregorian)": date_greg,
                "Folio Number": ctx.get("folio", ""),
                "Whose Ritual 1": ctx.get("primary", ""),
                "confidence": confidence_score("orphan"),
                "_is_primary": False,
                "Family Id": family_id,
                "Additional Information 1": remaining,
            }
        )

    return individuals, ctx
