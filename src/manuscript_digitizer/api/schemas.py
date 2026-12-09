"""Request and response models of the web API."""

from __future__ import annotations

from typing import Generic, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class Health(BaseModel):
    status: str = "ok"
    version: str
    ocr_backend: str
    database: str


class Stats(BaseModel):
    documents: int
    persons: int
    dated_rituals: int
    unique_locations: int
    flagged_records: int
    avg_confidence: float
    query_time_ms: float


class Person(BaseModel):
    """A stored person with its ritual and source document."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "person_id": 12,
                "individual_id": "I012",
                "given_name": "राम कुमार",
                "surname": "",
                "gender": "पुरुष",
                "relation": "स्वयं",
                "caste": "राजपूत",
                "subcaste": "तोमर",
                "place": "आगरा",
                "family_id": "D12-F003",
                "confidence": 0.85,
                "flagged": False,
                "ritual_date_gregorian": "1945-03-15",
                "file_name": "image00042.jpg",
                "bahi_number": "12",
            }
        }
    )

    person_id: int
    individual_id: Optional[str] = None
    given_name: Optional[str] = None
    surname: Optional[str] = None
    gender: Optional[str] = None
    relation: Optional[str] = None
    caste: Optional[str] = None
    subcaste: Optional[str] = None
    place: Optional[str] = None
    family_id: Optional[str] = None
    confidence: float = 0.5
    flagged: bool = False
    additional_info: Optional[str] = None
    ritual_date_text: Optional[str] = None
    ritual_date_gregorian: Optional[str] = None
    whose_ritual: Optional[str] = None
    document_id: Optional[int] = None
    file_name: Optional[str] = None
    bahi_number: Optional[str] = None
    folio_number: Optional[str] = None


class ScoredPerson(Person):
    score: float = Field(description="Name similarity from 0 to 100.")


class Page(BaseModel, Generic[T]):
    total: int
    limit: int
    offset: int
    items: List[T]


class DocumentSummary(BaseModel):
    id: int
    file_name: str
    bahi_number: Optional[str] = None
    folio_number: Optional[str] = None
    processed_at: float
    record_count: int


class DocumentDetail(DocumentSummary):
    persons: List[Person]


class TreePerson(BaseModel):
    id: str = Field(description="Node id within this tree, such as p0.")
    name: str
    gender: str = ""
    generation: int = Field(description="0 for the eldest generation shown.")
    person_ids: List[int] = Field(description="Stored person records with this name.")


class TreeLink(BaseModel):
    source: str = Field(description="The parent, or the elder of two relatives.")
    target: str
    kind: str = Field(description="parent, spouse, sibling or relative.")
    label: str = Field("", description="The relation word of a relative link, such as दादा.")


class FamilyTree(BaseModel):
    """A family tree built from the relations recorded on a page."""

    people: List[TreePerson]
    links: List[TreeLink]
    generations: int
    dot: str = Field(description="The same tree as Graphviz DOT.")


class ExtractedRecord(BaseModel):
    """A record straight out of the NLP pipeline (not stored yet)."""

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
    # Numbered per page; once stored it becomes "D<document_id>-<family_id>".
    family_id: str = ""
    bahi_number: str = ""
    folio_number: str = ""
    confidence: float = 0.5
    flagged: bool = False
    additional_info: str = ""


class ExtractTextRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=100_000,
        description="Manuscript text, for example OCR output.",
        examples=["बही नम्बर 12\nजात राजपूत तोमर\nराम कुमार बेटा श्याम लाल वासी आगरा"],
    )
    file_name: str = Field(default="text-input", max_length=256)


class ExtractionResult(BaseModel):
    file_name: str
    text: str = Field(description="The text the records were extracted from.")
    records: List[ExtractedRecord]
    stored: bool = False
    document_id: Optional[int] = None
    elapsed_ms: float


class ErrorResponse(BaseModel):
    detail: str
