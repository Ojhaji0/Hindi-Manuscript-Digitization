"""OCR service, cache and the two engines (with their network/binary parts faked)."""

from __future__ import annotations

import types

import cv2
import numpy as np
import pytest
from conftest import FakeOCR

from manuscript_digitizer.exceptions import ConfigurationError, OCRError
from manuscript_digitizer.ocr import (
    cache,
    detect_text,
    detect_text_batch,
    encode_for_ocr,
    get_backend,
)
from manuscript_digitizer.ocr import google_vision as gv
from manuscript_digitizer.ocr import tesseract as tess


class TestCache:
    def test_set_get_delete(self, tmp_path):
        db = str(tmp_path / "c.db")
        cache.init_cache(db)
        assert cache.cache_get("k", db) is None
        cache.cache_set("k", "h", "fake", "राम", db)
        assert cache.cache_get("k", db) == "राम"
        cache.cache_set("k", "h", "fake", "श्याम", db)  # replace
        assert cache.cache_get("k", db) == "श्याम"
        cache.cache_delete("k", db)
        assert cache.cache_get("k", db) is None

    def test_hash_depends_on_content(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        a.write_bytes(b"one")
        b.write_bytes(b"two")
        assert cache.hash_file(str(a)) != cache.hash_file(str(b))
        assert len(cache.hash_file(str(a))) == 32

    def test_fingerprint(self):
        assert cache.preprocessing_fingerprint(False, {"blur_kernel": 7}) == "raw"
        default = cache.preprocessing_fingerprint(True, None)
        assert default.startswith("pre:")
        # Explicit defaults are the same settings as no params at all.
        assert cache.preprocessing_fingerprint(True, {"blur_kernel": 3}) == default
        assert cache.preprocessing_fingerprint(True, {"blur_kernel": 7}) != default

    def test_key_combines_parts(self):
        assert cache.make_cache_key("h", "tesseract:hin:psm6", "raw") == "h|tesseract:hin:psm6|raw"


class TestService:
    def test_backend_resolution(self):
        engine = FakeOCR()
        assert get_backend(engine) is engine
        assert get_backend("tesseract").name == "tesseract"
        assert get_backend("GOOGLE").name == "google"
        assert get_backend().name == "google"  # the default setting
        assert get_backend("google") is get_backend("google")  # built once

    def test_unknown_backend(self):
        with pytest.raises(ConfigurationError, match="Unknown OCR backend"):
            get_backend("abbyy")

    def test_backend_follows_settings(self, monkeypatch):
        from manuscript_digitizer.config import get_settings

        monkeypatch.setenv("MANUSCRIPT_OCR_BACKEND", "tesseract")
        monkeypatch.setenv("MANUSCRIPT_TESSERACT_LANG", "eng")
        get_settings.cache_clear()
        engine = get_backend()
        assert (engine.name, engine.lang) == ("tesseract", "eng")

    def test_encode_raw_and_preprocessed(self, page_factory):
        page = page_factory()
        assert encode_for_ocr(str(page), use_preprocessing=False) == page.read_bytes()
        png = encode_for_ocr(str(page), use_preprocessing=True)
        decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        assert decoded.ndim == 2  # binarised

    def test_cache_hit_skips_the_engine(self, page_factory):
        page, engine = page_factory(), FakeOCR("राम")
        assert detect_text(str(page), backend=engine) == "राम"
        assert detect_text(str(page), backend=engine) == "राम"
        assert engine.calls == 1

    def test_preprocessing_choice_has_its_own_cache_entry(self, page_factory):
        page, engine = page_factory(), FakeOCR(responses=["processed", "raw"])
        assert detect_text(str(page), use_preprocessing=True, backend=engine) == "processed"
        assert detect_text(str(page), use_preprocessing=False, backend=engine) == "raw"
        assert detect_text(str(page), use_preprocessing=True, backend=engine) == "processed"
        assert engine.calls == 2

    def test_engines_do_not_share_cache(self, page_factory):
        class OtherOCR(FakeOCR):
            name = "other"

        page = page_factory()
        detect_text(str(page), backend=FakeOCR("from fake"))
        assert detect_text(str(page), backend=OtherOCR("from other")) == "from other"

    def test_no_cache(self, page_factory):
        page, engine = page_factory(), FakeOCR("x")
        detect_text(str(page), use_cache=False, backend=engine)
        detect_text(str(page), use_cache=False, backend=engine)
        assert engine.calls == 2

    def test_batch(self, image_dir):
        paths = sorted(str(p) for p in image_dir.iterdir())
        result = detect_text_batch(paths, backend=FakeOCR("t"), max_workers=2)
        assert result == dict.fromkeys(paths, "t")


# ---------------------------------------------------------------------------
# Google Cloud Vision, with the client library replaced by a fake
# ---------------------------------------------------------------------------


class FakeVisionClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def document_text_detection(self, image, image_context):
        self.requests.append((image, image_context))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def vision_response(text="", error=""):
    annotations = [types.SimpleNamespace(description=text)] if text else []
    return types.SimpleNamespace(
        error=types.SimpleNamespace(message=error), text_annotations=annotations
    )


@pytest.fixture
def vision(monkeypatch):
    """Install a fake ``vision`` module and credentials; return a client factory."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "fake.json")
    monkeypatch.setattr("time.sleep", lambda s: None)  # no real back-off waits
    holder = {}

    def install(*outcomes):
        holder["client"] = FakeVisionClient(outcomes)
        fake_module = types.SimpleNamespace(
            ImageAnnotatorClient=lambda: holder["client"],
            Image=lambda content: ("image", content),
            ImageContext=lambda language_hints: ("ctx", language_hints),
        )
        monkeypatch.setattr(gv, "vision", fake_module)
        return holder["client"]

    return install


@pytest.mark.skipif(not gv._VISION_AVAILABLE, reason="google-cloud-vision not installed")
class TestGoogleVision:
    def test_returns_full_text_with_language_hint(self, vision):
        client = vision(vision_response("राम कुमार"))
        assert gv.GoogleVisionBackend().recognize(b"img") == "राम कुमार"
        image, ctx = client.requests[0]
        assert image == ("image", b"img")
        assert ctx == ("ctx", ["hi"])

    def test_empty_page(self, vision):
        vision(vision_response())
        assert gv.GoogleVisionBackend().recognize(b"img") == ""

    def test_retries_transient_errors(self, vision):
        client = vision(gv.gexc.ServiceUnavailable("busy"), vision_response("ok"))
        assert gv.GoogleVisionBackend(max_attempts=3).recognize(b"img") == "ok"
        assert len(client.requests) == 2

    def test_gives_up_after_max_attempts(self, vision):
        client = vision(*[gv.gexc.DeadlineExceeded("slow")] * 5)
        with pytest.raises(OCRError, match="slow"):
            gv.GoogleVisionBackend(max_attempts=2).recognize(b"img")
        assert len(client.requests) == 2

    def test_permanent_errors_are_not_retried(self, vision):
        client = vision(gv.gexc.PermissionDenied("no"), vision_response("never"))
        with pytest.raises(OCRError, match="no"):
            gv.GoogleVisionBackend().recognize(b"img")
        assert len(client.requests) == 1

    def test_api_error_in_response(self, vision):
        vision(vision_response(error="bad image"))
        with pytest.raises(OCRError, match="bad image"):
            gv.GoogleVisionBackend().recognize(b"img")

    def test_client_is_created_once(self, vision):
        vision(vision_response("a"), vision_response("b"))
        backend = gv.GoogleVisionBackend()
        backend.recognize(b"1")
        first = backend._client
        backend.recognize(b"2")
        assert backend._client is first

    def test_missing_credentials(self):
        with pytest.raises(ConfigurationError, match="credentials"):
            gv.GoogleVisionBackend().check_available()

    def test_missing_library(self, monkeypatch):
        monkeypatch.setattr(gv, "_VISION_AVAILABLE", False)
        with pytest.raises(ConfigurationError, match="not installed"):
            gv.GoogleVisionBackend().check_available()


# ---------------------------------------------------------------------------
# Tesseract, with pytesseract replaced by a fake
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_pytesseract(monkeypatch):
    calls = {}

    def image_to_string(image, lang, config):
        calls.update(shape=image.shape, lang=lang, config=config)
        return "पाठ"

    fake = types.SimpleNamespace(
        pytesseract=types.SimpleNamespace(tesseract_cmd=None),
        get_languages=lambda config: ["eng", "hin", "osd"],
        image_to_string=image_to_string,
    )
    monkeypatch.setattr(tess, "pytesseract", fake, raising=False)
    monkeypatch.setattr(tess, "_PYTESSERACT_AVAILABLE", True)
    return calls


def png_bytes(color: bool = True) -> bytes:
    img = np.full((20, 30, 3) if color else (20, 30), 200, np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


class TestTesseract:
    def test_recognize(self, fake_pytesseract):
        backend = tess.TesseractBackend(lang="hin", cmd="tesseract-bin", psm=4)
        assert backend.recognize(png_bytes()) == "पाठ"
        assert fake_pytesseract == {"shape": (20, 30, 3), "lang": "hin", "config": "--psm 4"}
        assert tess.pytesseract.pytesseract.tesseract_cmd == "tesseract-bin"

    def test_grayscale_input(self, fake_pytesseract):
        tess.TesseractBackend(cmd="t").recognize(png_bytes(color=False))
        assert fake_pytesseract["shape"] == (20, 30)

    def test_cache_id_includes_language_and_mode(self):
        assert tess.TesseractBackend(lang="hin+eng", cmd="t", psm=6).cache_id == (
            "tesseract:hin+eng:psm6"
        )

    def test_missing_language_data(self, fake_pytesseract):
        with pytest.raises(ConfigurationError, match=r"san\.traineddata"):
            tess.TesseractBackend(lang="hin+san", cmd="t").check_available()

    def test_missing_binary(self, fake_pytesseract, monkeypatch):
        monkeypatch.setattr(tess, "_find_tesseract", lambda explicit: None)
        with pytest.raises(ConfigurationError, match="binary not found"):
            tess.TesseractBackend().check_available()

    def test_missing_pytesseract(self, monkeypatch):
        monkeypatch.setattr(tess, "_PYTESSERACT_AVAILABLE", False)
        with pytest.raises(ConfigurationError, match="pytesseract"):
            tess.TesseractBackend(cmd="t").check_available()

    def test_broken_binary(self, fake_pytesseract):
        def boom(config):
            raise OSError("cannot execute")

        tess.pytesseract.get_languages = boom
        with pytest.raises(ConfigurationError, match="cannot execute"):
            tess.TesseractBackend(cmd="t").check_available()

    def test_undecodable_bytes(self, fake_pytesseract):
        with pytest.raises(OCRError, match="decode"):
            tess.TesseractBackend(cmd="t").recognize(b"not an image")

    def test_engine_failure_is_wrapped(self, fake_pytesseract):
        def fail(*a, **k):
            raise RuntimeError("crash")

        tess.pytesseract.image_to_string = fail
        with pytest.raises(OCRError, match="crash"):
            tess.TesseractBackend(cmd="t").recognize(png_bytes())

    def test_find_binary(self, monkeypatch):
        assert tess._find_tesseract("/opt/tess") == "/opt/tess"
        monkeypatch.setattr(tess.shutil, "which", lambda name: "/usr/bin/tesseract")
        assert tess._find_tesseract(None) == "/usr/bin/tesseract"
        monkeypatch.setattr(tess.shutil, "which", lambda name: None)
        monkeypatch.setattr(tess, "_WINDOWS_DEFAULT", "/nonexistent/tesseract.exe")
        assert tess._find_tesseract(None) is None
