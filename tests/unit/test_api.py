"""The REST API, driven through FastAPI's test client with a fake OCR engine."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from conftest import FakeOCR
from fastapi.testclient import TestClient

from manuscript_digitizer import storage
from manuscript_digitizer.api import create_app
from manuscript_digitizer.exceptions import ConfigurationError, OCRError
from manuscript_digitizer.models import PersonRecord

PAGE_TEXT = "जात राजपूत तोमर वासी आगरा\nप्रा0 राम कुमार बेटा श्याम लाल"


@pytest.fixture
def client(isolated_settings, monkeypatch):
    # The API is closed without a key; these tests use synthetic records, so open it.
    monkeypatch.setattr(isolated_settings, "api_open", True)
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def filled(client):
    storage.write_records(
        [
            PersonRecord(
                given_name="राम",
                surname="सिंह",
                caste="राजपूत",
                place="आगरा",
                family_id="F001",
                ritual_date_gregorian="1945-03-15",
                confidence=0.9,
            ),
            PersonRecord(
                given_name="श्याम",
                relation="पिता (राम का)",
                caste="राजपूत",
                family_id="F001",
                confidence=0.8,
            ),
            PersonRecord(
                given_name="सीता",
                caste="ठाकुर",
                place="ग्वालियर",
                family_id="F002",
                confidence=0.3,
                flagged=True,
            ),
        ],
        file_name="image00001.jpg",
        folio_number="पन्ना 3",
    )
    return client


@pytest.fixture
def engine(monkeypatch):
    fake = FakeOCR(PAGE_TEXT)
    monkeypatch.setattr("manuscript_digitizer.api.app.get_backend", lambda: fake)
    return fake


def png_bytes(page_factory) -> bytes:
    return page_factory("upload.png", ["page"]).read_bytes()


class TestMeta:
    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["database"] == "ok"
        assert body["ocr_backend"] == "google"

    def test_health_reports_database_failure(self, client, monkeypatch):
        def broken(*_a, **_kw):
            raise RuntimeError("down")

        monkeypatch.setattr(storage, "get_engine", broken)
        body = client.get("/health").json()
        assert (body["status"], body["database"]) == ("degraded", "unavailable")

    def test_timing_header(self, client):
        assert float(client.get("/health").headers["X-Process-Time-Ms"]) >= 0

    def test_stats(self, filled):
        body = filled.get("/stats").json()
        assert (body["documents"], body["persons"], body["flagged_records"]) == (1, 3, 1)

    def test_openapi_lists_every_route(self, client):
        paths = set(client.get("/openapi.json").json()["paths"])
        assert {"/persons", "/persons/fuzzy", "/extract/text", "/extract/image"} <= paths
        assert {"/families/{family_id}/tree", "/documents/{document_id}/tree"} <= paths


class TestPersons:
    def test_list_and_filters(self, filled):
        body = filled.get("/persons").json()
        assert (body["total"], body["limit"], body["offset"]) == (3, 50, 0)
        body = filled.get("/persons", params={"caste": "राजपूत", "year_from": 1940}).json()
        assert [p["given_name"] for p in body["items"]] == ["राम"]
        assert body["items"][0]["file_name"] == "image00001.jpg"
        body = filled.get("/persons", params={"flagged": True}).json()
        assert [p["given_name"] for p in body["items"]] == ["सीता"]
        assert body["items"][0]["flagged"] is True

    def test_pagination_bounds_are_validated(self, filled):
        assert filled.get("/persons", params={"limit": 0}).status_code == 422
        assert filled.get("/persons", params={"limit": 2, "offset": 2}).json()["total"] == 3

    def test_fuzzy(self, filled):
        rows = filled.get("/persons/fuzzy", params={"name": "रामसिंह"}).json()
        assert rows[0]["given_name"] == "राम"
        assert rows[0]["score"] == 100
        assert filled.get("/persons/fuzzy").status_code == 422
        rows = filled.get("/persons/fuzzy", params={"name": "Ram Singh"}).json()
        assert [(r["given_name"], r["score"]) for r in rows] == [("राम", 100)]

    def test_get_person(self, filled):
        person_id = filled.get("/persons").json()["items"][0]["person_id"]
        assert filled.get(f"/persons/{person_id}").json()["given_name"] == "राम"
        missing = filled.get("/persons/999")
        assert missing.status_code == 404
        assert "999" in missing.json()["detail"]

    def test_family(self, filled):
        rows = filled.get("/families/D1-F001").json()
        assert [r["given_name"] for r in rows] == ["राम", "श्याम"]
        assert filled.get("/families/F999").status_code == 404

    def test_family_tree(self, filled):
        tree = filled.get("/families/D1-F001/tree").json()
        names = {p["id"]: p["name"] for p in tree["people"]}
        # "पिता (राम का)" names राम by his given name; the tree joins it to राम सिंह.
        assert sorted(names.values()) == ["राम सिंह", "श्याम"]
        assert [(names[x["source"]], names[x["target"]], x["kind"]) for x in tree["links"]] == [
            ("श्याम", "राम सिंह", "parent")
        ]
        assert tree["generations"] == 2
        assert tree["dot"].startswith("digraph family")
        assert filled.get("/families/F999/tree").status_code == 404


class TestDocuments:
    def test_list_and_detail(self, filled):
        page = filled.get("/documents").json()
        assert page["total"] == 1
        doc = page["items"][0]
        assert (doc["file_name"], doc["record_count"]) == ("image00001.jpg", 3)
        detail = filled.get(f"/documents/{doc['id']}").json()
        assert detail["folio_number"] == "पन्ना 3"
        assert len(detail["persons"]) == 3
        assert filled.get("/documents/999").status_code == 404

    def test_document_tree(self, filled):
        doc_id = filled.get("/documents").json()["items"][0]["id"]
        tree = filled.get(f"/documents/{doc_id}/tree").json()
        assert len(tree["people"]) == 3  # राम सिंह, श्याम and सीता from family F002
        one = filled.get(f"/documents/{doc_id}/tree", params={"family_id": f"D{doc_id}-F002"})
        assert [p["name"] for p in one.json()["people"]] == ["सीता"]
        assert filled.get("/documents/999/tree").status_code == 404


class TestExtractText:
    def test_extracts_without_storing(self, client):
        body = client.post("/extract/text", json={"text": PAGE_TEXT}).json()
        names = {f"{r['given_name']} {r['surname']}": r for r in body["records"]}
        assert names["राम कुमार"]["caste"] == "राजपूत"
        assert names["राम कुमार"]["subcaste"] == "तोमर"
        assert names["राम कुमार"]["place"] == "आगरा"
        assert names["श्याम लाल"]["relation"].startswith("पिता")
        assert body["stored"] is False
        assert client.get("/stats").json()["persons"] == 0

    def test_empty_text_is_rejected(self, client):
        assert client.post("/extract/text", json={"text": ""}).status_code == 422


class TestExtractImage:
    def test_ocr_extract_and_store(self, client, engine, page_factory):
        response = client.post(
            "/extract/image",
            params={"store": True},
            files={"file": ("page.png", png_bytes(page_factory), "image/png")},
        )
        body = response.json()
        assert response.status_code == 200, body
        assert body["text"] == PAGE_TEXT
        assert body["stored"] is True
        assert body["file_name"] == "page.png"
        assert engine.calls == 1
        detail = client.get(f"/documents/{body['document_id']}").json()
        assert detail["file_name"] == "page.png"
        assert len(detail["persons"]) == len(body["records"]) == 2

    def test_without_store_nothing_is_saved(self, client, engine, page_factory):
        files = {"file": ("page.png", png_bytes(page_factory), "image/png")}
        body = client.post("/extract/image", files=files).json()
        assert body["document_id"] is None
        assert client.get("/stats").json()["documents"] == 0

    def test_blank_page_gives_no_records(self, client, engine, page_factory):
        engine.default = "   "
        files = {"file": ("page.png", png_bytes(page_factory), "image/png")}
        assert client.post("/extract/image", files=files).json()["records"] == []

    def test_unsupported_type(self, client, engine):
        response = client.post("/extract/image", files={"file": ("notes.txt", b"hi")})
        assert response.status_code == 415

    def test_too_large(self, client, engine, monkeypatch, isolated_settings):
        monkeypatch.setattr(isolated_settings, "max_upload_mb", 1)
        big = b"\0" * (1024 * 1024 + 1)
        response = client.post("/extract/image", files={"file": ("big.png", big)})
        assert response.status_code == 413

    def test_empty_file(self, client, engine):
        assert client.post("/extract/image", files={"file": ("e.png", b"")}).status_code == 422

    def test_undecodable_image(self, client, engine):
        response = client.post("/extract/image", files={"file": ("bad.png", b"not an image")})
        assert response.status_code == 422

    @pytest.mark.parametrize(
        ("error", "status"),
        [(ConfigurationError("no credentials"), 503), (OCRError("quota exceeded"), 502)],
    )
    def test_ocr_errors_map_to_status_codes(self, client, monkeypatch, page_factory, error, status):
        class Broken(FakeOCR):
            def check_available(self):
                if isinstance(error, ConfigurationError):
                    raise error

            def recognize(self, image_bytes):
                raise error

        monkeypatch.setattr("manuscript_digitizer.api.app.get_backend", lambda: Broken())
        files = {"file": ("page.png", png_bytes(page_factory), "image/png")}
        response = client.post("/extract/image", files=files)
        assert response.status_code == status
        assert response.json()["detail"] == str(error)


class TestApiKey:
    @pytest.fixture
    def locked(self, monkeypatch, isolated_settings):
        from pydantic import SecretStr

        monkeypatch.setattr(isolated_settings, "api_key", SecretStr("s3cret"))
        with TestClient(create_app()) as test_client:
            yield test_client

    def test_write_endpoints_need_the_key(self, locked):
        body = {"text": PAGE_TEXT}
        assert locked.post("/extract/text", json=body).status_code == 401
        assert (
            locked.post("/extract/text", json=body, headers={"X-API-Key": "nope"}).status_code
            == 401
        )
        assert (
            locked.post("/extract/text", json=body, headers={"X-API-Key": "s3cret"}).status_code
            == 200
        )

    @pytest.mark.parametrize(
        "path",
        [
            "/stats",
            "/persons",
            "/persons/fuzzy?name=राम",
            "/persons/1",
            "/families/F001",
            "/families/F001/tree",
            "/documents",
            "/documents/1",
            "/documents/1/tree",
        ],
    )
    def test_record_endpoints_need_the_key(self, locked, path):
        assert locked.get(path).status_code == 401
        assert locked.get(path, headers={"X-API-Key": "nope"}).status_code == 401
        assert locked.get(path, headers={"X-API-Key": "s3cret"}).status_code in (200, 404)

    def test_health_stays_open(self, locked):
        assert locked.get("/health").status_code == 200


class TestClosedByDefault:
    @pytest.fixture
    def closed(self, isolated_settings):
        assert isolated_settings.api_key is None and not isolated_settings.api_open
        with TestClient(create_app()) as test_client:
            yield test_client

    def test_without_a_key_records_are_refused(self, closed):
        assert closed.get("/persons").status_code == 503
        assert closed.post("/extract/text", json={"text": PAGE_TEXT}).status_code == 503
        assert "MANUSCRIPT_API_KEY" in closed.get("/stats").json()["detail"]

    def test_health_works_without_a_key(self, closed):
        assert closed.get("/health").status_code == 200
