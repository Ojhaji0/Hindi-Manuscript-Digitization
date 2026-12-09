# Contributing

## Set up

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,tesseract,api,ui]"
pre-commit install
```

## Before opening a pull request

```bash
pytest -m "not integration" --cov   # unit tests, coverage must stay above 85%
ruff check . && ruff format --check .
mypy
```

`pre-commit` runs the linters on every commit. CI runs all of the above on Python 3.8 to
3.13 and Windows, plus the Tesseract integration tests, the Docker smoke test and a quick
benchmark run.

## Improving extraction

Most fixes to the NLP rules start from a line that is read wrongly:

1. Add the line and the records you expect to `tests/unit/test_nlp_pipeline.py`.
2. Change the patterns in `src/manuscript_digitizer/nlp/` until the test passes.
3. Run `manuscript evaluate benchmark --quick` to check nothing else got worse.

If the line comes from a real ledger, invent the names before committing it.

## Benchmarks

`docs/benchmarks/` is generated. Regenerate it with the Docker benchmark target (see the
README in that folder) whenever a change affects preprocessing, OCR, extraction or
queries, and commit the result with the change.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`,
`test:`, `refactor:`, `perf:`, `build:`, `ci:`.
