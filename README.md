# Hindi Manuscript Digitization

[![CI](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/ci.yml/badge.svg)](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Ojhaji0/Hindi-Manuscript-Digitization/graph/badge.svg)](https://codecov.io/gh/Ojhaji0/Hindi-Manuscript-Digitization)
![Python](https://img.shields.io/badge/python-3.8%20%7C%203.10%20%7C%203.12%20%7C%203.13-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2)](https://mypy-lang.org/)

An end-to-end OCR and NLP pipeline for digitizing handwritten Hindi manuscripts (Bahi records — genealogical/ritual ledgers). Processes scanned images through image preprocessing, Google Cloud Vision OCR, entity recognition, relation extraction, and stores structured results in a searchable SQLite database.

---

## Project Structure

```
Hindi-Manuscript-Digitization/
├── src/manuscript_digitizer/
│   ├── preprocessing.py   # 5-step OpenCV image preprocessing
│   ├── ocr/               # Pluggable OCR engines + result cache
│   │   ├── base.py        #   OCRBackend interface
│   │   ├── google_vision.py  # Google Cloud Vision, with retries
│   │   ├── tesseract.py   #   Tesseract 5, offline
│   │   ├── cache.py       #   SQLite cache keyed by image + engine + preprocessing
│   │   └── service.py     #   detect_text(), engine selection
│   ├── nlp/               # 5-stage NLP pipeline
│   │   ├── patterns.py    #   60+ regex patterns and lexicons
│   │   ├── text.py        #   cleaning, segmentation, name helpers
│   │   ├── entities.py    #   optional Google NLP named entities
│   │   ├── relations.py   #   people and family relations per line
│   │   ├── dates.py       #   Gregorian and Vikram Samvat dates
│   │   ├── validation.py  #   review flags
│   │   └── pipeline.py    #   run_nlp_pipeline()
│   ├── models.py          # PersonRecord dataclass
│   ├── exceptions.py      # ManuscriptError hierarchy
│   ├── storage.py         # SQLite schema, writes, indexes
│   ├── batch.py           # Folder-level parallel processing with resume
│   ├── search.py          # Query functions + Excel/CSV export
│   ├── evaluation.py      # Accuracy (F1) and latency benchmarks
│   ├── tuning.py          # Grid search over preprocessing parameters
│   ├── augmentation.py    # Image augmentation for robustness testing
│   ├── ground_truth.py    # Pre-filled annotation templates
│   ├── metrics.py         # CER, precision / recall / F1
│   ├── config.py          # Settings from environment / .env
│   ├── logging_config.py  # Console or JSON logging
│   └── cli.py             # `manuscript` command-line interface
├── tests/
│   ├── unit/              # Fast tests, no network: OCR engines are faked
│   └── integration/       # Real Tesseract OCR on rendered Hindi pages
├── .github/workflows/     # CI: lint, tests on 5 Python/OS combinations, OCR integration
├── notebooks/exploration/ # Original prototype notebooks
├── ground_truth/          # Annotation format (TEMPLATE.json)
├── data/                  # Runtime output: database, OCR cache, logs (git-ignored)
├── pyproject.toml
└── .env.example
```

---

## Setup

Python 3.10 or newer is recommended (3.8 still runs, but Google's client libraries warn on it).

### 1. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux / Mac: source .venv/bin/activate
pip install -e .                    # core (Google Vision)
pip install -e ".[tesseract]"       # + offline Tesseract engine
pip install -e ".[dev,tesseract]"   # + lint, type-check and test tools
```

This installs the package and the `manuscript` command. `python -m manuscript_digitizer` works too.

### 2. Configure

```bash
cp .env.example .env
```

Set `MANUSCRIPT_GOOGLE_CREDENTIALS` (or the standard `GOOGLE_APPLICATION_CREDENTIALS`) to your
service-account JSON key. Every other setting has a sensible default; run `manuscript config`
to see the values in effect.

You need two APIs enabled in Google Cloud Console:
- **Cloud Vision API** — for OCR
- **Cloud Natural Language API** — for entity recognition (optional; regex stages run without it)

### 3. Choose an OCR engine

| Engine | `--backend` | Needs | Notes |
|---|---|---|---|
| Google Cloud Vision | `google` (default) | service-account key | Best on handwriting; transient API errors are retried with backoff |
| Tesseract 5 | `tesseract` | Tesseract binary + `hin.traineddata` | Free and offline; weaker on handwriting |

Pick one per command (`manuscript process images/ --backend tesseract`) or set
`MANUSCRIPT_OCR_BACKEND`. For Tesseract, download
[`hin.traineddata`](https://github.com/tesseract-ocr/tessdata_best) into Tesseract's `tessdata`
folder. On Windows the default install location is found automatically; elsewhere set
`MANUSCRIPT_TESSERACT_CMD` if `tesseract` is not on `PATH`.

---

## Pipeline Architecture

```
Image File
    │
    ▼
[Stage 1] preprocessing.py
  Grayscale → Denoise → Adaptive Binarize → Deskew → Border Crop
    │
    ▼
[Stage 2] ocr/
  OCRBackend: Google Cloud Vision (Hindi hint, retries) or Tesseract (offline)
  + cache keyed by image hash, engine and preprocessing settings
    │
    ▼
[Stage 3] nlp/text.py — clean_text()
  Whitespace normalization, Devanagari digit conversion
    │
    ▼
[Stage 4] nlp/text.py — segment_paragraphs()
  Split by newline markers into paragraph blocks
    │
    ▼
[Stage 5] nlp/entities.py — extract_entities()
  Google Natural Language API: identifies PERSON and LOCATION entities
    │
    ▼
[Stage 6] nlp/relations.py — extract_from_paragraph()
  60+ regex patterns: primary person markers, family relationships,
  ritual details, caste/subcaste, dates (Gregorian + Hindu calendar)
    │
    ▼
[Stage 7] nlp/validation.py — validate_records()
  Confidence scoring (0.0–1.0), low-confidence records flagged
    │
    ▼
[Stage 8] storage.py
  SQLite: documents, persons, rituals, locations tables
  Indexed on name, caste, place, date, family_id
```

---

## Usage

```bash
manuscript --help                 # all commands
manuscript --log-level DEBUG ...  # more detail; add --json-logs for JSON lines
```

### Process a folder of images

```bash
manuscript process images/ --workers 4
```

Runs preprocessing → OCR → NLP → database for every image. Images already marked successful in
the processing log are skipped, so an interrupted run can simply be restarted. If tuned
preprocessing parameters were saved (see below) they are used automatically.

Options: `--backend google|tesseract`, `--workers N`, `--no-cache`, `--no-preprocess`,
`--params params.json`. Re-processing an image replaces its earlier records, so the database
never holds duplicates.

### Use it from Python

```python
from manuscript_digitizer import detect_text, run_nlp_pipeline, write_records

ocr_text = detect_text("path/to/image.jpg", backend="tesseract")
records = run_nlp_pipeline(ocr_text, file_name="image.jpg")  # list[PersonRecord]
write_records(records, file_name="image.jpg")
```

Adding an OCR engine means subclassing `manuscript_digitizer.ocr.OCRBackend` (implement
`recognize(image_bytes) -> str`) and registering it in `ocr/service.py`.

### Search the database

```bash
manuscript search --name "राम कुमार"
manuscript search --caste "राजपूत"
manuscript search --place "आगरा"
manuscript search --years 1900 1950
manuscript search --family F042
manuscript search --relation "पिता"
manuscript search --flagged                       # low-confidence records for review
manuscript search --name "राम" --export results.xlsx   # or .csv
manuscript stats
```

### Augment images for robustness testing

```bash
manuscript augment images/ augmented/ --variants 5
```

Variants per image: rotation (±2°, ±5°, 10°), brightness, contrast, Gaussian noise, blur.

### Tune preprocessing hyperparameters

```bash
manuscript tune --ground-truth ground_truth/ --images images/ --save
```

Grid-searches blur kernel, adaptive-threshold block size and constant, deskew tolerance and
Otsu vs adaptive thresholding, scored by OCR character error rate. `--save` stores the best set
for `manuscript process`.

### Evaluate accuracy and benchmark

```bash
# Field-level precision / recall / F1 against ground truth (uses the stored ocr_text)
manuscript evaluate accuracy --ground-truth ground_truth/

# Re-run OCR on the images, raw vs preprocessed
manuscript evaluate accuracy --ground-truth ground_truth/ --images images/ --compare

# Query latency without vs with indexes
manuscript evaluate queries --runs 100

# OCR latency without vs with the response cache
manuscript evaluate inference --images images/
```

Every evaluate command accepts `--output report.json` to save the full results.

---

## Ground Truth Annotation

Ground truth files are manually verified records used to measure accuracy. See the [Ground Truth Guide](#ground-truth-guide) section below.

### Quick start — auto-generate templates

Instead of typing from scratch, generate templates. The command runs the pipeline, pre-fills a JSON with its best guess, and you just **correct the mistakes**:

```bash
manuscript ground-truth create image00015.jpg --output-dir ground_truth/
manuscript ground-truth create images/ --output-dir ground_truth/   # whole folder
manuscript ground-truth create images/ --no-ocr                      # empty templates
```

Open each JSON, fix wrong fields, then remove the helper keys:

```bash
manuscript ground-truth clean ground_truth/*.json
```

### Ground Truth Guide

Each file in `ground_truth/` corresponds to one manuscript image.

**File naming:** `image00015.json` for `image00015.jpg`

**Format:**

```json
{
  "file_name": "image00015.jpg",
  "ocr_text": "राजपूत वासी आगरा प्रा0 राम कुमार बेटा श्याम लाल...",
  "records": [
    {
      "Given Name": "राम कुमार",
      "Relation": "स्वयं",
      "Gender": "पुरुष",
      "Caste": "राजपूत",
      "Subcaste": "",
      "From Which Place": "आगरा",
      "Date of Ritual (Gregorian)": "1945-03-15"
    },
    {
      "Given Name": "श्याम लाल",
      "Relation": "पिता (राम कुमार का)",
      "Gender": "पुरुष",
      "Caste": "राजपूत",
      "Subcaste": "",
      "From Which Place": "आगरा",
      "Date of Ritual (Gregorian)": "1945-03-15"
    }
  ]
}
```

**Fields to fill in each record:**

| Field | What to write | Example |
|---|---|---|
| `Given Name` | Person's first/given name only | `राम कुमार` |
| `Relation` | Their relationship in the record | `स्वयं`, `पिता (राम का)` |
| `Gender` | `पुरुष` or `स्त्री` | `पुरुष` |
| `Caste` | Caste name | `राजपूत` |
| `Subcaste` | Subcaste if mentioned, else `""` | `राठौर` |
| `From Which Place` | Village/place | `आगरा` |
| `Date of Ritual (Gregorian)` | Date in YYYY-MM-DD, or `""` if absent | `1945-03-15` |

**Tips:**
- The `ocr_text` field should be the **exact raw text** you see in the image (as you would read it). This is used to measure OCR Character Error Rate.
- Leave a field as `""` if the information is genuinely absent from the image — do not guess.
- Aim for 30–50 annotated images for statistically meaningful accuracy numbers.

---

## Output Database Schema

The pipeline writes to `data/manuscripts.db` (SQLite):

```sql
TABLE documents    -- one row per processed image
TABLE persons      -- one row per extracted individual
TABLE rituals      -- ritual dates linked to each person
TABLE locations    -- normalized unique place names
```

**Indexes** on: `persons.given_name`, `persons.caste`, `persons.place`, `persons.family_id`, `rituals.ritual_date_gregorian` — these produce the query speed improvement measured by `manuscript evaluate queries`.

---

## Extracted Fields

Each person record contains:

| Field | Description |
|---|---|
| Individual ID | Unique identifier (P0001, P0002, ...) |
| Given Name | Person's given/first name |
| Surname | Extracted surname if present |
| Gender | पुरुष / स्त्री |
| Relation | Relationship to the primary person in the record |
| Caste | Caste name |
| Subcaste | Subcaste if mentioned |
| From Which Place | Village or town of origin |
| Date of Ritual | Original date text from manuscript |
| Date of Ritual (Gregorian) | Converted to YYYY-MM-DD |
| Whose Ritual 1 | Primary person the ritual belongs to |
| Family Id | Groups related individuals within a document block |
| confidence | Extraction confidence score (0.0–1.0) |
| flagged | True if below confidence threshold (needs review) |

---

## Performance Notes

- **Caching:** `data/ocr_cache.db` stores OCR results keyed by image MD5 hash, OCR engine and preprocessing settings. Re-processing the same images skips OCR entirely, while changing the engine or the preprocessing parameters correctly triggers a fresh call.
- **Parallel OCR:** `manuscript process` uses `ThreadPoolExecutor` (default 4 workers) since Vision API calls are network I/O-bound. Increase `--workers` for faster batch processing on large datasets.
- **Resume capability:** `data/processing_log.csv` tracks processed files. Re-running `manuscript process` skips already-successful images automatically.
- **Indexes:** Database indexes are built after bulk insert (faster writes), then queries run against indexed columns for fast retrieval.

---

## Development

```bash
pip install -e ".[dev,tesseract]"
pre-commit install           # run ruff and mypy on every commit
pre-commit run --all-files   # or run them now
```

| Tool | Purpose | Run alone |
|---|---|---|
| ruff | lint + import sorting + formatting | `ruff check .` / `ruff format .` |
| mypy | static type checking | `mypy` |
| pytest | unit and integration tests, with coverage | `pytest --cov` |

Configuration for all of them lives in `pyproject.toml`. Errors raised by the package derive from
`manuscript_digitizer.exceptions.ManuscriptError`; the CLI prints them as one-line messages.

### Tests

```bash
pytest -m "not integration" --cov   # unit tests: ~220 tests, a few seconds, no network
pytest -m integration               # real Tesseract OCR (skipped if it is not installed)
```

- **Unit tests** never call Google or Tesseract. A fake OCR engine stands in, so the cache,
  batch resume, evaluation and CLI are all tested offline. The Vision client and pytesseract
  are replaced with fakes to test retries, error handling and configuration checks.
- **NLP regression tests** pin down the extraction rules on real Bahi phrasing: names that stop
  at kinship words, `स्त्री` entries, conjoined names (`अजय व विजय`), caste lines and dates.
- **Integration tests** render a Hindi line with a Devanagari font, OCR it with Tesseract and
  run it through the whole pipeline into SQLite. They need `tesseract`, `hin.traineddata`
  and a Devanagari font; set `REQUIRE_OCR=1` to make a missing install fail instead of skip.
- Every test gets its own temporary data folder and no Google credentials, so a local `.env`
  or database is never touched.

### Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request:

| Job | What it checks |
|---|---|
| Lint and type check | `ruff check`, `ruff format --check`, `mypy` on the oldest supported Python |
| Tests | unit tests with coverage on Python 3.8, 3.10, 3.12, 3.13 (Ubuntu) and 3.12 (Windows); coverage must stay above 85% |
| OCR integration | installs Tesseract with Hindi data and runs the integration tests |

Dependabot opens monthly update PRs for Python packages and GitHub Actions.
