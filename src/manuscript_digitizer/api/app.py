"""
FastAPI service: search the extracted records and run the pipeline over HTTP.

Start it with ``manuscript serve`` and open http://127.0.0.1:8000/docs.
Every endpoint except ``/health`` needs an ``X-API-Key`` header matching
``MANUSCRIPT_API_KEY``. Without a key the API refuses requests, unless
``MANUSCRIPT_API_OPEN=true`` is set for synthetic demo data.
"""

from __future__ import annotations

import hmac
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from sqlalchemy import text

from .. import __version__, family_tree, search, storage
from ..batch import extract_from_image, make_nlp_client
from ..config import SUPPORTED_IMAGE_EXTENSIONS, get_settings
from ..exceptions import ConfigurationError, DataError, ImageLoadError, ManuscriptError, OCRError
from ..models import PersonRecord
from ..nlp import run_nlp_pipeline
from ..ocr import get_backend
from .schemas import (
    DocumentDetail,
    DocumentSummary,
    ErrorResponse,
    ExtractedRecord,
    ExtractionResult,
    ExtractTextRequest,
    FamilyTree,
    Health,
    Page,
    Person,
    ScoredPerson,
    Stats,
)

logger = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# How each package error reaches the client.
_ERROR_STATUS = {
    ConfigurationError: 503,  # OCR engine or credentials not set up on the server
    OCRError: 502,  # the OCR engine failed
    ImageLoadError: 422,
    DataError: 422,
}


def require_api_key(key: Optional[str] = Depends(_api_key_header)) -> None:
    """
    Allow the request only when the right key is sent.

    The records hold real people's names, castes and family links, so the API is
    closed by default: with no key configured it answers 503, unless
    ``MANUSCRIPT_API_OPEN=true`` opens it for synthetic demo data.
    """
    settings = get_settings()
    expected = settings.api_key
    if expected is None:
        if settings.api_open:
            return
        raise HTTPException(
            status_code=503,
            detail="API is locked: set MANUSCRIPT_API_KEY on the server "
            "(or MANUSCRIPT_API_OPEN=true for demo data only)",
        )
    if not key or not hmac.compare_digest(key, expected.get_secret_value()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


# Attached to every endpoint that returns or creates records.
_protected = [Depends(require_api_key)]


@lru_cache(maxsize=1)
def _nlp_client():
    """The optional Google NLP client, built once per process."""
    return make_nlp_client()


def _extracted(records: List[PersonRecord]) -> List[ExtractedRecord]:
    return [ExtractedRecord.model_validate(asdict(r)) for r in records]


def _persons(rows: List[dict]) -> List[Person]:
    return [Person.model_validate(r) for r in rows]


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    storage.init_db()
    yield
    storage.dispose_engines()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Hindi Manuscript Digitizer API",
        version=__version__,
        description=(
            "Search genealogical records extracted from handwritten Hindi (Bahi) "
            "manuscripts, and run the OCR + NLP pipeline on new pages."
        ),
        lifespan=_lifespan,
        responses={422: {"model": ErrorResponse}},
    )

    @app.middleware("http")
    async def timing(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            "%s %s -> %d in %.1f ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(ManuscriptError)
    async def manuscript_error(_request: Request, exc: ManuscriptError) -> JSONResponse:
        status = next((code for cls, code in _ERROR_STATUS.items() if isinstance(exc, cls)), 500)
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    # ------------------------------------------------------------------ meta

    @app.get("/health", response_model=Health, tags=["meta"])
    def health() -> Health:
        """Liveness and database check."""
        try:
            with storage.get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            database = "ok"
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            logger.warning("Database check failed: %s", exc)
            database = "unavailable"
        return Health(
            status="ok" if database == "ok" else "degraded",
            version=__version__,
            ocr_backend=get_settings().ocr_backend,
            database=database,
        )

    @app.get("/stats", response_model=Stats, tags=["meta"], dependencies=_protected)
    def stats() -> Any:
        """Record counts and average extraction confidence."""
        return search.get_stats()

    # --------------------------------------------------------------- persons

    @app.get(
        "/persons", response_model=Page[Person], tags=["persons"], dependencies=_protected
    )
    def list_persons(
        name: Optional[str] = Query(None, description="Part of the given name or surname."),
        caste: Optional[str] = None,
        place: Optional[str] = None,
        relation: Optional[str] = Query(None, examples=["पिता"]),
        family_id: Optional[str] = None,
        gender: Optional[str] = Query(None, examples=["पुरुष"]),
        flagged: Optional[bool] = Query(None, description="Only records that need review."),
        year_from: Optional[int] = Query(None, ge=1, le=9999),
        year_to: Optional[int] = Query(None, ge=1, le=9999),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> Any:
        """Persons matching every filter given (exact substrings; see `/persons/fuzzy`)."""
        filters = search.PersonFilters(
            name=name,
            caste=caste,
            place=place,
            relation=relation,
            family_id=family_id,
            gender=gender,
            flagged=flagged,
            year_from=year_from,
            year_to=year_to,
        )
        rows, total = search.find_persons(filters, limit=limit, offset=offset)
        return Page[Person](total=total, limit=limit, offset=offset, items=_persons(rows))

    @app.get(
        "/persons/fuzzy",
        response_model=List[ScoredPerson],
        tags=["persons"],
        dependencies=_protected,
    )
    def fuzzy_persons(
        name: str = Query(..., min_length=1, examples=["रामकुमार", "Hari Singh"]),
        threshold: float = Query(75.0, ge=0, le=100),
        limit: int = Query(20, ge=1, le=200),
    ) -> Any:
        """
        Spelling-tolerant name search, best match first.

        "रामकुमार" finds "राम कुमार", "शन्कर" finds "शंकर", "बिजय" finds "विजय".
        A name in Roman script is matched by sound: "Hari Singh" finds "हरि सिंह".
        """
        rows, _ = search.fuzzy_search(name, threshold=threshold, limit=limit)
        return rows

    @app.get(
        "/persons/{person_id}",
        response_model=Person,
        responses={404: {"model": ErrorResponse}},
        tags=["persons"],
        dependencies=_protected,
    )
    def get_person(person_id: int) -> Any:
        row = search.get_person(person_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Person {person_id} not found")
        return row

    @app.get(
        "/families/{family_id}",
        response_model=List[Person],
        responses={404: {"model": ErrorResponse}},
        tags=["persons"],
        dependencies=_protected,
    )
    def get_family(family_id: str) -> Any:
        """Everyone recorded under one family id."""
        rows, _ = search.search_by_family(family_id)
        if not rows:
            raise HTTPException(status_code=404, detail=f"Family {family_id} not found")
        return rows

    @app.get(
        "/families/{family_id}/tree",
        response_model=FamilyTree,
        responses={404: {"model": ErrorResponse}},
        tags=["persons"],
        dependencies=_protected,
    )
    def get_family_tree(family_id: str) -> Any:
        """One family as a tree: who is whose parent, spouse or brother."""
        tree = family_tree.tree_for_family(family_id)
        if tree is None:
            raise HTTPException(status_code=404, detail=f"Family {family_id} not found")
        return {**tree.to_dict(), "dot": tree.to_dot()}

    # ------------------------------------------------------------- documents

    @app.get(
        "/documents",
        response_model=Page[DocumentSummary],
        tags=["documents"],
        dependencies=_protected,
    )
    def list_documents(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> Any:
        rows, total = search.list_documents(limit=limit, offset=offset)
        return {"total": total, "limit": limit, "offset": offset, "items": rows}

    @app.get(
        "/documents/{document_id}",
        response_model=DocumentDetail,
        responses={404: {"model": ErrorResponse}},
        tags=["documents"],
        dependencies=_protected,
    )
    def get_document(document_id: int) -> Any:
        doc = search.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document {document_id} not found")
        return doc

    @app.get(
        "/documents/{document_id}/tree",
        response_model=FamilyTree,
        responses={404: {"model": ErrorResponse}},
        tags=["documents"],
        dependencies=_protected,
    )
    def get_document_tree(
        document_id: int,
        family_id: Optional[str] = Query(None, description="Only this family, e.g. D12-F003."),
    ) -> Any:
        """Every family on one page as a single tree; people named twice are joined."""
        tree = family_tree.tree_for_document(document_id, family_id=family_id)
        if tree is None:
            raise HTTPException(status_code=404, detail=f"No records for document {document_id}")
        return {**tree.to_dict(), "dot": tree.to_dot()}

    # ------------------------------------------------------------ extraction

    @app.post(
        "/extract/text",
        response_model=ExtractionResult,
        dependencies=_protected,
        tags=["extraction"],
    )
    def extract_text(body: ExtractTextRequest) -> ExtractionResult:
        """Run the NLP stage on text you already have. Nothing is stored."""
        started = time.perf_counter()
        nlp_client = _nlp_client()
        records = run_nlp_pipeline(
            body.text,
            file_name=body.file_name,
            nlp_client=nlp_client,
            confidence_threshold=get_settings().confidence_threshold,
        )
        return ExtractionResult(
            file_name=body.file_name,
            text=body.text,
            records=_extracted(records),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    @app.post(
        "/extract/image",
        response_model=ExtractionResult,
        dependencies=_protected,
        responses={
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            502: {"model": ErrorResponse, "description": "The OCR engine failed."},
            503: {"model": ErrorResponse, "description": "OCR is not set up on the server."},
        },
        tags=["extraction"],
    )
    def extract_image(
        file: UploadFile = File(..., description="A scanned manuscript page."),
        store: bool = Query(False, description="Save the records to the database."),
        preprocess: bool = Query(True, description="Clean up the image before OCR."),
    ) -> ExtractionResult:
        """OCR an uploaded page and extract its records; optionally store them."""
        settings = get_settings()
        file_name = Path(file.filename or "upload").name
        suffix = Path(file_name).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{suffix or file_name}'. "
                f"Use one of: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}",
            )
        limit_bytes = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit_bytes + 1)
        if len(data) > limit_bytes:
            raise HTTPException(
                status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB"
            )
        if not data:
            raise HTTPException(status_code=422, detail="The uploaded file is empty")

        engine = get_backend()
        engine.check_available()
        started = time.perf_counter()
        nlp_client = _nlp_client()

        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(data)
            raw_text, records = extract_from_image(
                tmp_path,
                file_name=file_name,
                nlp_client=nlp_client,
                use_preprocessing=preprocess,
                use_cache=settings.use_cache,
                confidence_threshold=settings.confidence_threshold,
                backend=engine,
            )
        finally:
            os.unlink(tmp_path)

        document_id = storage.write_records(records, file_name=file_name) if store else None
        return ExtractionResult(
            file_name=file_name,
            text=raw_text,
            records=_extracted(records),
            stored=store,
            document_id=document_id,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    return app
