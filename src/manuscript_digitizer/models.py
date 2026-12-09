"""Typed records passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping

# Human-readable labels used in ground-truth files and spreadsheet exports.
# They match the column names of the original project's Excel output.
FIELD_LABELS: Dict[str, str] = {
    "image_no": "Image No",
    "file_name": "File Name",
    "bahi_number": "Bahi Number",
    "folio_number": "Folio Number",
    "individual_id": "Individual ID",
    "given_name": "Given Name",
    "surname": "Surname",
    "gender": "Gender",
    "relation": "Relation",
    "caste": "Caste",
    "subcaste": "Subcaste",
    "place": "From Which Place",
    "ritual_date_text": "Date of Ritual",
    "ritual_date_gregorian": "Date of Ritual (Gregorian)",
    "whose_ritual": "Whose Ritual 1",
    "family_id": "Family Id",
    "confidence": "confidence",
    "flagged": "flagged",
    "additional_info": "Additional Information 1",
}
LABEL_TO_FIELD: Dict[str, str] = {label: name for name, label in FIELD_LABELS.items()}


@dataclass
class PersonRecord:
    """One individual extracted from a manuscript page."""

    file_name: str = ""
    image_no: str = ""
    bahi_number: str = ""
    folio_number: str = ""
    individual_id: str = ""
    given_name: str = ""
    surname: str = ""
    gender: str = ""
    relation: str = ""
    caste: str = ""
    subcaste: str = ""
    place: str = ""
    ritual_date_text: str = ""
    ritual_date_gregorian: str = ""
    whose_ritual: str = ""
    family_id: str = ""
    confidence: float = 0.5
    flagged: bool = False
    additional_info: str = ""

    @property
    def has_ritual(self) -> bool:
        return bool(self.ritual_date_text or self.ritual_date_gregorian or self.whose_ritual)

    def to_dict(self, labels: bool = True) -> Dict[str, Any]:
        """Dict keyed by display labels (default) or by attribute names."""
        data = asdict(self)
        if not labels:
            return data
        return {FIELD_LABELS[k]: v for k, v in data.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PersonRecord:
        """Build from a dict keyed by labels or attribute names; unknown keys are ignored."""
        known = {f.name for f in fields(cls)}
        values: Dict[str, Any] = {}
        for key, value in data.items():
            name = LABEL_TO_FIELD.get(key, key)
            if name in known:
                values[name] = value
        return cls(**values)
