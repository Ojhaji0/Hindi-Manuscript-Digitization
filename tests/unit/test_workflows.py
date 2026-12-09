"""Batch processing, evaluation, tuning and ground-truth templates (fake OCR)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
from conftest import FakeOCR

from manuscript_digitizer import batch, evaluation, ground_truth, storage, tuning
from manuscript_digitizer.exceptions import ConfigurationError, DataError
from manuscript_digitizer.models import PersonRecord
from manuscript_digitizer.ocr import OCRBackend

PAGE_TEXT = "राजपूत वासी आगरा\nप्रा0 राम कुमार बेटा श्याम लाल"


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestBatch:
    def test_processes_folder_into_database(self, image_dir, isolated_settings):
        engine = FakeOCR(PAGE_TEXT)
        results = []
        summary = batch.run_batch(
            str(image_dir), workers=2, backend=engine, on_result=lambda r, i, n: results.append(r)
        )

        assert (summary.total, summary.success, summary.failed) == (3, 3, 0)
        assert summary.processed == 3
        assert len(results) == 3
        db = str(isolated_settings.db_path)
        persons = storage.query("SELECT given_name, caste FROM persons", db_path=db)
        assert len(persons) == 6  # two people on each of three pages
        assert {p["caste"] for p in persons} == {"राजपूत"}
        log = read_log(isolated_settings.processing_log_path)
        assert {row["status"] for row in log} == {"success"}

    def test_resume_skips_completed_images(self, image_dir):
        engine = FakeOCR(PAGE_TEXT)
        batch.run_batch(str(image_dir), backend=engine)
        again = batch.run_batch(str(image_dir), backend=engine)
        assert (again.skipped, again.processed) == (3, 0)
        assert engine.calls == 3

    def test_empty_and_failed_pages_are_reported(self, image_dir, isolated_settings):
        class Flaky(OCRBackend):
            name = "flaky"

            def recognize(self, image_bytes):
                self.n = getattr(self, "n", 0) + 1
                if self.n == 1:
                    return "   "
                if self.n == 2:
                    raise RuntimeError("scanner exploded")
                return PAGE_TEXT

        summary = batch.run_batch(str(image_dir), workers=1, backend=Flaky())
        assert (summary.success, summary.empty, summary.failed) == (1, 1, 1)
        failed = next(r for r in summary.results if r.status == "failed")
        assert "scanner exploded" in failed.error_message
        # Failed and empty pages are retried on the next run.
        retry = batch.run_batch(str(image_dir), backend=FakeOCR(PAGE_TEXT))
        assert (retry.skipped, retry.success) == (1, 2)

    def test_engine_is_checked_before_any_work(self, image_dir, isolated_settings):
        class Unavailable(FakeOCR):
            def check_available(self):
                raise ConfigurationError("no engine")

        with pytest.raises(ConfigurationError):
            batch.run_batch(str(image_dir), backend=Unavailable())
        assert not isolated_settings.processing_log_path.exists()

    def test_empty_folder(self, tmp_path):
        (tmp_path / "none").mkdir()
        summary = batch.run_batch(str(tmp_path / "none"), backend=FakeOCR())
        assert summary.total == 0
        assert summary.avg_sec_per_image == 0.0

    def test_list_images_filters_extensions(self, image_dir):
        (image_dir / "notes.txt").write_text("x")
        (image_dir / "scan.JPG").write_bytes(b"")
        names = [
            p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for p in batch.list_images(str(image_dir))
        ]
        assert names == ["image00001.png", "image00002.png", "image00003.png", "scan.JPG"]


@pytest.fixture
def gt_dir(tmp_path):
    folder = tmp_path / "gt"
    folder.mkdir()
    (folder / "TEMPLATE.json").write_text("{}", encoding="utf-8")
    annotation = {
        "file_name": "image00001.png",
        "ocr_text": PAGE_TEXT,
        "records": [
            # Annotators write the full name; the pipeline splits off the surname.
            {"Given Name": "राम कुमार", "Relation": "स्वयं", "Caste": "राजपूत"},
            {"Given Name": "श्याम लाल", "Relation": "पिता (राम कुमार का/की)", "Gender": "पुरुष"},
            {"Given Name": "गीता", "Relation": "बहन"},  # the pipeline cannot find her
        ],
    }
    (folder / "image00001.json").write_text(json.dumps(annotation), encoding="utf-8")
    return folder


class TestEvaluation:
    def test_ground_truth_loader_skips_template(self, gt_dir):
        assert [s["file_name"] for s in evaluation.load_ground_truth(str(gt_dir))] == [
            "image00001.png"
        ]

    def test_accuracy_from_stored_text(self, gt_dir):
        report = evaluation.evaluate_accuracy(str(gt_dir), use_preprocessing=False)
        (m,) = report["passes"].values()

        assert (m["total_truth"], m["total_predicted"], m["perfect_matches"]) == (3, 2, 2)
        assert m["record_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
        name = m["per_field"]["Given Name"]
        assert (name["precision"], name["recall"]) == (1.0, pytest.approx(2 / 3, abs=1e-4))
        # Only annotated fields count towards macro F1.
        assert set(m["scored_fields"]) == {"Given Name", "Relation", "Caste", "Gender"}

    def test_wrong_value_counts_as_false_positive_and_negative(self, gt_dir):
        data = json.loads((gt_dir / "image00001.json").read_text(encoding="utf-8"))
        data["records"][0]["Caste"] = "ठाकुर"
        (gt_dir / "image00001.json").write_text(json.dumps(data), encoding="utf-8")

        (m,) = evaluation.evaluate_accuracy(str(gt_dir))["passes"].values()
        assert m["per_field"]["Caste"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    def test_compare_reruns_ocr_per_pass(self, gt_dir, page_factory):
        page = page_factory("image00001.png")
        engine = FakeOCR(responses=["कुछ नहीं", PAGE_TEXT])
        report = evaluation.evaluate_accuracy(
            str(gt_dir), str(page.parent), compare_baseline=True, backend=engine
        )
        baseline, optimized = report["passes"].values()
        assert engine.calls == 2  # the two passes do not share a cache entry
        assert optimized["record_accuracy"] > baseline["record_accuracy"]
        assert report["improvement_pct"] is None  # baseline was 0

    def test_errors(self, tmp_path, gt_dir):
        (tmp_path / "empty").mkdir()
        with pytest.raises(DataError):
            evaluation.evaluate_accuracy(str(tmp_path / "empty"))
        with pytest.raises(DataError):
            evaluation.evaluate_accuracy(str(gt_dir), compare_baseline=True)

    def test_query_benchmark_restores_indexes(self, tmp_path):
        db = str(tmp_path / "b.db")
        storage.write_records([PersonRecord(given_name="राम")], file_name="a.jpg", db_path=db)
        report = evaluation.benchmark_queries(runs=2, db_path=db)
        assert [q["query"] for q in report["queries"]] == [
            label for label, _ in evaluation._benchmark_queries(db)
        ]
        assert "total_reduction_pct" in report
        indexes = storage.query(
            "SELECT COUNT(*) AS n FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'",
            db_path=db,
        )[0]["n"]
        assert indexes == len(storage.INDEX_NAMES)

    def test_inference_benchmark_uses_cache_on_warm_runs(self, image_dir):
        engine = FakeOCR("t")
        report = evaluation.benchmark_inference(str(image_dir), runs=2, backend=engine)
        assert len(report["images"]) == 3
        assert engine.calls == 3 * 2  # only the cold runs reach the engine

    def test_inference_benchmark_needs_images(self, tmp_path):
        (tmp_path / "none").mkdir()
        with pytest.raises(DataError):
            evaluation.benchmark_inference(str(tmp_path / "none"), backend=FakeOCR())


class TestTuning:
    def test_finds_params_with_lowest_cer(self, gt_dir, page_factory):
        page_factory("image00001.png")

        class PrefersOtsu(FakeOCR):
            """Reads every other trial perfectly, so some params score a CER of 0."""

            def recognize(self, image_bytes):
                self.calls += 1
                return PAGE_TEXT if self.calls % 2 else "गलत"

        trials = []
        report = tuning.tune(
            str(gt_dir),
            str(page_factory("image00001.png").parent),
            max_combinations=4,
            backend=PrefersOtsu(),
            on_trial=lambda *a: trials.append(a),
        )
        assert len(trials) == 4
        assert report["best_cer"] == 0.0
        assert report["trials"][0]["avg_cer"] <= report["trials"][-1]["avg_cer"]
        assert report["total_combinations"] == math.prod(len(v) for v in tuning.PARAM_GRID.values())

    def test_failed_ocr_scores_worst(self, gt_dir, page_factory):
        class Broken(FakeOCR):
            def recognize(self, image_bytes):
                raise RuntimeError("x")

        page = page_factory("image00001.png")
        report = tuning.tune(str(gt_dir), str(page.parent), max_combinations=1, backend=Broken())
        assert report["best_cer"] == 1.0

    def test_needs_samples(self, gt_dir, tmp_path):
        with pytest.raises(DataError):
            tuning.tune(str(gt_dir), str(tmp_path), backend=FakeOCR())

    def test_save_and_load_params(self, isolated_settings):
        assert tuning.load_params() == {}
        path = tuning.save_params({"blur_kernel": 5})
        assert path == isolated_settings.best_params_path
        assert tuning.load_params() == {"blur_kernel": 5}


class TestGroundTruth:
    def test_template_prefilled_from_ocr(self, page_factory, tmp_path):
        page = page_factory("image00007.png")
        out = ground_truth.create_template(
            str(page), str(tmp_path / "gt"), backend=FakeOCR(PAGE_TEXT)
        )
        data = json.loads(Path(out).read_text(encoding="utf-8"))

        assert data["file_name"] == "image00007.png"
        assert data["ocr_text"] == PAGE_TEXT
        assert [r["Given Name"] for r in data["records"]] == ["राम", "श्याम"]
        assert set(data["records"][0]) == set(ground_truth.FIELDS_TO_KEEP)

    def test_existing_file_is_kept_unless_overwrite(self, page_factory, tmp_path):
        page = page_factory()
        args = (str(page), str(tmp_path / "gt"))
        assert ground_truth.create_template(*args, use_ocr=False)
        assert ground_truth.create_template(*args, use_ocr=False) is None
        assert ground_truth.create_template(*args, use_ocr=False, overwrite=True)

    def test_ocr_failure_writes_empty_template(self, page_factory, tmp_path):
        class Broken(FakeOCR):
            def recognize(self, image_bytes):
                raise RuntimeError("x")

        out = ground_truth.create_template(str(page_factory()), str(tmp_path), backend=Broken())
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["records"] == [dict.fromkeys(ground_truth.FIELDS_TO_KEEP, "")]

    def test_low_confidence_records_are_marked_and_cleaned(self, page_factory, tmp_path):
        out = ground_truth.create_template(
            str(page_factory()), str(tmp_path), backend=FakeOCR("कुछ भी नहीं")
        )
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert data["records"][0]["_NEEDS_REVIEW"] is True

        ground_truth.clean_annotation(out)
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        assert "_instructions" not in data
        assert "_NEEDS_REVIEW" not in data["records"][0]
