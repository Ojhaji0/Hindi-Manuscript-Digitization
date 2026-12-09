"""The ``manuscript`` command line, driven through Typer's test runner."""

from __future__ import annotations

import json
import sys

import pytest
from conftest import FakeOCR
from rich.console import Console
from typer.testing import CliRunner

from manuscript_digitizer import cli, storage
from manuscript_digitizer.models import PersonRecord

PAGE_TEXT = "राजपूत वासी आगरा\nप्रा0 राम कुमार बेटा श्याम लाल"


@pytest.fixture
def run(monkeypatch):
    runner = CliRunner()
    monkeypatch.setenv("COLUMNS", "200")  # keep rich tables from wrapping
    # CI sets FORCE_COLOR, which makes rich write ANSI codes into the captured output
    # and split the words the tests look for. The module console reads it at import.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setattr(cli, "console", Console())

    def invoke(*args):
        return runner.invoke(cli.app, [str(a) for a in args])

    return invoke


@pytest.fixture
def fake_engine(monkeypatch):
    """Make every --backend name resolve to one shared fake engine."""
    engine = FakeOCR(PAGE_TEXT)
    monkeypatch.setattr("manuscript_digitizer.ocr.service._build_backend", lambda name: engine)
    return engine


@pytest.fixture
def filled_db(isolated_settings):
    storage.write_records(
        [
            PersonRecord(given_name="राम", caste="राजपूत", place="आगरा", family_id="F001"),
            PersonRecord(given_name="श्याम", relation="पिता", ritual_date_gregorian="1945-01-01"),
            PersonRecord(given_name="?", confidence=0.2, flagged=True),
        ],
        file_name="image00001.jpg",
        db_path=str(isolated_settings.db_path),
    )


def test_help_and_version(run):
    assert "process" in run("--help").output
    result = run("--version")
    assert result.exit_code == 0
    assert "manuscript-digitizer" in result.output


def test_config_hides_credentials(run, monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "secret-key.json")
    result = run("config")
    assert result.exit_code == 0
    assert "secret-key.json" not in result.output
    assert "ocr_backend" in result.output


def test_init_db(run, isolated_settings):
    assert run("init-db").exit_code == 0
    assert isolated_settings.db_path.exists()


class TestProcess:
    def test_end_to_end(self, run, image_dir, fake_engine, isolated_settings):
        result = run("process", image_dir, "--backend", "fake", "--workers", 2)
        assert result.exit_code == 0, result.output
        assert "Succeeded" in result.output
        assert fake_engine.calls == 3
        assert (
            len(storage.query("SELECT * FROM persons", db_path=str(isolated_settings.db_path))) == 6
        )

    def test_failures_give_exit_code_2(self, run, image_dir, fake_engine):
        fake_engine.responses = []

        def boom(image_bytes):
            raise RuntimeError("scanner exploded")

        fake_engine.recognize = boom
        result = run("process", image_dir)
        assert result.exit_code == 2
        assert "scanner exploded" in result.output

    def test_missing_folder(self, run, tmp_path):
        result = run("process", tmp_path / "nope")
        assert result.exit_code == 1
        assert "not a directory" in result.output

    def test_missing_params_file(self, run, image_dir, fake_engine, tmp_path):
        result = run("process", image_dir, "--params", tmp_path / "missing.json")
        assert result.exit_code == 1
        assert "Params file not found" in result.output

    def test_unavailable_engine_fails_before_work(self, run, image_dir):
        # The default engine is Google and the tests have no credentials.
        result = run("process", image_dir)
        assert result.exit_code != 0
        assert "credentials" in str(result.exception)


class TestSearch:
    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            (["--name", "रा"], "राम"),
            (["--caste", "राजपूत"], "राम"),
            (["--place", "आगरा"], "राम"),
            (["--years", "1940", "1950"], "श्याम"),
            (["--family", "D1-F001"], "राम"),
            (["--relation", "पिता"], "श्याम"),
            (["--flagged"], "1 result"),
            (["--fuzzy", "रम"], "राम"),
        ],
    )
    def test_filters(self, run, filled_db, args, expected):
        result = run("search", *args)
        assert result.exit_code == 0, result.output
        assert expected in result.output

    def test_no_results(self, run, filled_db):
        assert "No results" in run("search", "--name", "कोई नहीं").output

    def test_exactly_one_filter(self, run, filled_db):
        assert run("search").exit_code == 1
        assert run("search", "--name", "राम", "--caste", "राजपूत").exit_code == 1

    def test_export(self, run, filled_db, tmp_path):
        out = tmp_path / "out.csv"
        assert run("search", "--name", "राम", "--export", out).exit_code == 0
        assert out.exists()

    def test_needs_database(self, run):
        result = run("search", "--name", "राम")
        assert result.exit_code == 1
        assert "Database not found" in result.output

    def test_fuzzy_threshold(self, run, filled_db):
        assert "No results" in run("search", "--fuzzy", "रम", "--threshold", 100).output

    def test_fuzzy_in_roman_script(self, run, filled_db):
        result = run("search", "--fuzzy", "Shyam")
        assert result.exit_code == 0, result.output
        assert "श्याम" in result.output

    def test_stats(self, run, filled_db):
        result = run("stats")
        assert result.exit_code == 0
        assert "persons" in result.output


class TestTree:
    @pytest.fixture
    def demo_db(self, run):
        assert run("demo").exit_code == 0

    def test_text(self, run, demo_db):
        result = run("tree", "--document", 1)
        assert result.exit_code == 0, result.output
        assert "└── मोहन सिंह" in result.output
        assert "हरि सिंह ⚭ सीता देवी" in result.output

    def test_one_family_as_json(self, run, demo_db):
        result = run("tree", "--family", "D1-F007", "--format", "json")
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert {p["name"] for p in data["people"]} == {"राम कुमार", "श्याम लाल", "विजय"}

    def test_dot(self, run, demo_db):
        result = run("tree", "--document", 1, "--family", "D1-F004", "--format", "dot")
        assert result.exit_code == 0, result.output
        assert result.output.startswith("digraph family")

    @pytest.mark.parametrize(
        "args, message",
        [
            ((), "Give --document"),
            (("--document", 1, "--format", "svg"), "--format must be"),
            (("--document", 99), "No records found"),
        ],
    )
    def test_errors(self, run, demo_db, args, message):
        result = run("tree", *args)
        assert result.exit_code == 1
        assert message in result.output


def test_augment(run, image_dir, tmp_path):
    result = run("augment", image_dir, tmp_path / "aug", "-n", 2)
    assert result.exit_code == 0
    assert "Generated 6 images" in result.output


def write_ground_truth(folder):
    folder.mkdir()
    (folder / "image00001.json").write_text(
        json.dumps(
            {
                "file_name": "image00001.png",
                "ocr_text": PAGE_TEXT,
                "records": [{"Given Name": "राम कुमार", "Relation": "स्वयं"}],
            }
        ),
        encoding="utf-8",
    )
    return folder


class TestEvaluateCommands:
    def test_accuracy_writes_report(self, run, tmp_path):
        gt = write_ground_truth(tmp_path / "gt")
        report = tmp_path / "reports" / "acc.json"
        result = run("evaluate", "accuracy", "-g", gt, "-o", report)
        assert result.exit_code == 0, result.output
        assert "record accuracy 100.0%" in result.output
        assert json.loads(report.read_text(encoding="utf-8"))["passes"]

    def test_compare(self, run, tmp_path, image_dir, fake_engine):
        gt = write_ground_truth(tmp_path / "gt")
        result = run("evaluate", "accuracy", "-g", gt, "-i", image_dir, "--compare")
        assert result.exit_code == 0, result.output
        assert "Baseline" in result.output

    def test_queries(self, run, filled_db):
        result = run("evaluate", "queries", "--runs", 2)
        assert result.exit_code == 0
        assert "Average reduction" in result.output

    def test_inference(self, run, image_dir, fake_engine):
        result = run("evaluate", "inference", "-i", image_dir, "--runs", 1)
        assert result.exit_code == 0
        assert "Average speedup" in result.output

    def test_tune_and_save(self, run, tmp_path, image_dir, fake_engine, isolated_settings):
        gt = write_ground_truth(tmp_path / "gt")
        result = run("tune", "-g", gt, "-i", image_dir, "--max-combinations", 2, "--save")
        assert result.exit_code == 0, result.output
        assert isolated_settings.best_params_path.exists()


class TestGroundTruthCommands:
    def test_create_and_clean(self, run, image_dir, tmp_path, fake_engine):
        out = tmp_path / "gt"
        result = run("ground-truth", "create", image_dir, "-o", out)
        assert result.exit_code == 0
        assert "Created 3 template(s)" in result.output

        files = sorted(out.iterdir())
        assert run("ground-truth", "clean", *files).exit_code == 0
        assert "_instructions" not in files[0].read_text(encoding="utf-8")

    def test_create_single_file_without_ocr(self, run, image_dir, tmp_path):
        result = run(
            "ground-truth", "create", image_dir / "image00001.png", "--no-ocr", "-o", tmp_path
        )
        assert "Created 1 template(s)" in result.output

    def test_create_missing_source(self, run, tmp_path):
        assert run("ground-truth", "create", tmp_path / "nope").exit_code == 1

    def test_clean_missing_file(self, run, tmp_path):
        assert run("ground-truth", "clean", tmp_path / "nope.json").exit_code == 1


def test_entry_point_prints_one_line_errors(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["manuscript", "process", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        cli.run()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "Error:" in out
    assert "Traceback" not in out


class TestWebCommands:
    def test_serve_runs_uvicorn_with_the_app_factory(self, run, monkeypatch):
        pytest.importorskip("uvicorn")
        calls = []
        monkeypatch.setattr("uvicorn.run", lambda *a, **kw: calls.append((a, kw)))
        result = run("serve", "--port", 9000)
        assert result.exit_code == 0, result.output
        ((args, kwargs),) = calls
        assert args == ("manuscript_digitizer.api:create_app",)
        assert kwargs["factory"] is True
        assert kwargs["port"] == 9000

    def test_serve_without_extra(self, run, monkeypatch):
        monkeypatch.setitem(sys.modules, "uvicorn", None)
        result = run("serve")
        assert result.exit_code == 1
        assert "[api]" in result.output

    def test_ui_launches_streamlit_on_the_bundled_app(self, run, monkeypatch):
        pytest.importorskip("streamlit")
        calls = []
        monkeypatch.setattr("subprocess.call", lambda cmd: calls.append(cmd) or 0)
        result = run("ui", "--port", 8600)
        assert result.exit_code == 0, result.output
        (cmd,) = calls
        assert cmd[1:4] == ["-m", "streamlit", "run"]
        assert cmd[4].endswith("app.py")
        assert cmd[-4:] == ["--server.address", "localhost", "--server.port", "8600"]

    def test_ui_can_listen_on_all_interfaces(self, run, monkeypatch):
        pytest.importorskip("streamlit")
        calls = []
        monkeypatch.setattr("subprocess.call", lambda cmd: calls.append(cmd) or 0)
        assert run("ui", "--host", "0.0.0.0").exit_code == 0
        assert calls[0][-4:-2] == ["--server.address", "0.0.0.0"]


def test_demo_loads_the_sample_pages(run):
    result = run("demo")
    assert result.exit_code == 0, result.output
    assert "Loaded 3 sample pages" in result.output

    result = run("search", "--fuzzy", "रामकुमार")
    assert result.exit_code == 0, result.output
    assert "राम" in result.output

    def test_ui_without_extra(self, run, monkeypatch):
        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
        result = run("ui")
        assert result.exit_code == 1
        assert "[ui]" in result.output


def test_config_hides_the_api_key(run, monkeypatch):
    monkeypatch.setenv("MANUSCRIPT_API_KEY", "s3cret")
    from manuscript_digitizer.config import get_settings

    get_settings.cache_clear()
    result = run("config")
    assert "s3cret" not in result.output
    assert "api_key" in result.output
