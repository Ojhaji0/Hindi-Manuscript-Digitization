# Hindi Manuscript Digitization

[![CI](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/ci.yml/badge.svg)](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/ci.yml)
[![Docker](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/docker.yml/badge.svg)](https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/actions/workflows/docker.yml)
[![codecov](https://codecov.io/gh/Ojhaji0/Hindi-Manuscript-Digitization/graph/badge.svg)](https://codecov.io/gh/Ojhaji0/Hindi-Manuscript-Digitization)
![Python](https://img.shields.io/badge/python-3.8%20%7C%203.10%20%7C%203.12%20%7C%203.13-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2)](https://mypy-lang.org/)

An end-to-end OCR and NLP pipeline for digitizing handwritten Hindi manuscripts (Bahi records — genealogical/ritual ledgers). Processes scanned images through image preprocessing, Google Cloud Vision OCR, entity recognition, relation extraction, and stores structured results in a searchable database (SQLite by default, PostgreSQL through SQLAlchemy).

The records can be searched from the command line, a REST API (FastAPI) or a web app (Streamlit),
with spelling-tolerant name search that matches "रामकुमार" to "राम कुमार" and "शन्कर" to "शंकर",
and names typed in Roman script by sound: "Hari Singh" finds "हरि सिंह", "Balwant" finds "बलवंत".
Each page's entries are rebuilt into a family tree: the ledger writes "हरि सिंह बेटा मोहन सिंह
पोता गोपाल सिंह", and the tree shows गोपाल सिंह → मोहन सिंह → हरि सिंह.
One Docker image runs the API, the web app and the CLI, with Tesseract's Hindi model built in;
`docker compose up` adds PostgreSQL.

---

## Results

Measured with `manuscript evaluate benchmark` on synthetic ledger pages (seed 7; full tables,
method and limits in [docs/benchmarks](docs/benchmarks/README.md)). Real ledgers cannot be
published, so the pages are generated and printed; handwritten pages score lower on OCR.

| | Result |
|---|---|
| OCR under scan defects (Tesseract `hin`) | Preprocessing keeps the character error rate at **1.3%** under noise, shadow, stains and wear, where raw OCR reaches 30–96% |
| End-to-end extraction on damaged pages | Record F1 **~80%** with preprocessing vs 15–46% raw (shadowed, stained, noisy, worn pages) |
| NLP extraction on clean text | **100%** F1 on 500 pages / 3,289 persons (regression baseline) |
| Database searches, 34,000 persons | **68%** lower latency on average with indexes (up to 93% for document lookups) |
| Fuzzy name search, 34,000 persons | **6–12 ms** per query |
| OCR result cache | **99%** less time on repeated pages (178 ms → 1.4 ms) |
| Parallel batch processing | **52%** less wall time with 4 workers |

The remaining OCR errors are mostly digits ("1" read as "4"), which cost dates and keep
record F1 near 80% even on clean pages.

See also: [architecture and design decisions](docs/architecture.md) ·
[changelog](CHANGELOG.md) · [contributing](CONTRIBUTING.md).

---

## Project Structure

```
Hindi-Manuscript-Digitization/
├── src/manuscript_digitizer/
│   ├── preprocessing.py   # 7-step OpenCV image preprocessing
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
│   │   ├── samvat.py      #   Samvat → Gregorian from Sun and Moon positions
│   │   ├── validation.py  #   review flags
│   │   └── pipeline.py    #   run_nlp_pipeline()
│   ├── models.py          # PersonRecord dataclass
│   ├── exceptions.py      # ManuscriptError hierarchy
│   ├── orm.py             # SQLAlchemy models: documents, persons, rituals, locations
│   ├── storage.py         # Engines, sessions, transactional writes, indexes
│   ├── batch.py           # Folder-level parallel processing with resume
│   ├── search.py          # Filtered, paginated and fuzzy search + Excel/CSV export
│   ├── family_tree.py     # Family trees from the stored relations (DOT, JSON, text)
│   ├── fuzzy.py           # Devanagari spelling-tolerant name matching (RapidFuzz)
│   ├── transliteration.py # Devanagari → Roman with Hindi schwa deletion; phonetic keys
│   ├── api/               # FastAPI service: search and extraction endpoints
│   ├── ui/app.py          # Streamlit web app
│   ├── demo.py            # Synthetic sample pages for demos
│   ├── synthetic.py       # Seeded ledger-page generator + renderer with scan defects
│   ├── benchmark.py       # Reproducible benchmark suite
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
├── .github/workflows/     # CI, Docker build + publish, demo deployment
├── docs/                  # Architecture notes and generated benchmark results
├── docker/                # Container entrypoint and health check
├── deploy/huggingface/    # Hugging Face Space card for the hosted demo
├── streamlit_app.py       # Entry point for Streamlit Community Cloud
├── packages.txt           # System packages (Tesseract) for Streamlit Community Cloud
├── Dockerfile             # Multi-stage image: API, web app and CLI
├── docker-compose.yml     # PostgreSQL + API + web app
├── notebooks/exploration/ # Original prototype notebooks
├── ground_truth/          # Annotation format (TEMPLATE.json)
├── data/                  # Runtime output: database, OCR cache, logs (git-ignored)
├── pyproject.toml
└── .env.example
```

---

## Quick Start with Docker

```bash
docker compose up --build
```

| | |
|---|---|
| Web app | http://localhost:8501 |
| API docs | http://localhost:8000/docs |

This starts PostgreSQL, the REST API and the Streamlit app, and loads three synthetic
sample pages so search has something to find. OCR uses Tesseract with the Hindi model, so no
cloud account is needed. Set `MANUSCRIPT_DEMO_DATA=false` to start with an empty database.
The API answers only with an `X-API-Key` header: set `MANUSCRIPT_API_KEY` in `.env` first
(see [REST API](#rest-api)).

The image also works on its own, with a SQLite file in the `/app/data` volume:

```bash
docker build -t manuscript-digitizer .
docker run -p 8000:8000 -v manuscripts:/app/data manuscript-digitizer                # API
docker run -p 8501:8501 -v manuscripts:/app/data -e MANUSCRIPT_SERVICE=ui manuscript-digitizer
docker run -v manuscripts:/app/data -v "$PWD/images:/images" manuscript-digitizer     process /images --backend tesseract                                              # any CLI command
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
pip install -e ".[api,ui]"          # + REST API and web app
pip install -e ".[postgres]"        # + PostgreSQL driver
pip install -e ".[dev,tesseract,api,ui]"   # everything, plus lint, type-check and test tools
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
  Grayscale → Median denoise → Background flattening → Otsu → Speck removal → Deskew → Crop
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
[Stage 8] storage.py + orm.py
  SQLAlchemy 2.0: documents, persons, rituals, locations tables
  Indexed on name, caste, place, date, family_id
    │
    ▼
[Search] search.py, fuzzy.py  →  CLI · REST API (api/) · web app (ui/)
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
manuscript search --family D12-F003             # family F003 of document 12
manuscript search --relation "पिता"
manuscript search --flagged                       # low-confidence records for review
manuscript search --fuzzy "रामकुमार"              # spelling-tolerant, ranked by similarity
manuscript search --fuzzy "शन्कर" --threshold 85
manuscript search --fuzzy "Hari Singh"           # Roman script, matched by sound
manuscript search --name "राम" --export results.xlsx   # or .csv
manuscript stats
```

### Family trees

```bash
manuscript tree --document 1                      # every family on a page
manuscript tree --family D1-F003 --format json   # or --format dot for Graphviz
```

```
गोपाल सिंह
└── मोहन सिंह
    └── हरि सिंह ⚭ सीता देवी
राम कुमार  (भाई: श्याम लाल, विजय)
```

The same page in the web app's **Family tree** tab (drawn from the DOT output):

<p align="center">
  <img src="docs/images/family-tree.png" alt="Family tree of a sample page: गोपाल सिंह is the father of मोहन सिंह, who is the father of हरि सिंह, married to सीता देवी; राम कुमार with his brothers श्याम लाल and विजय" width="520">
</p>

The NLP writes each person's tie as text, such as "पिता (हरि सिंह का/की)".
[`family_tree.py`](src/manuscript_digitizer/family_tree.py) reads those ties back into parent,
spouse and brother links and adds the links the ledger implies but never writes. A grandfather
whose grandson's father is named becomes that father's father. Brothers share any parent named
for one of them. People are matched by name within a page, so a man named as a son in one entry
and as a husband in the next is drawn once. Ties the tree cannot place, such as a maternal uncle,
are drawn as labelled dotted lines.

`--name` is an exact substring match. `--fuzzy` compares a normalized form of the name that
ignores spacing, nukta, long/short vowel signs, half nasals (न्/ं) and the ब/व, श/ष/स and ण/न
swaps common in Bahi spelling and OCR output, then ranks by edit-distance similarity (0–100).

A `--fuzzy` name with Latin letters is compared by sound.
[`transliteration.py`](src/manuscript_digitizer/transliteration.py) writes each Devanagari
name the way a Hindi speaker would spell it in Roman script. It drops the inherent "a" where
Hindi does not say it, so राम is "ram", कमला "kamla" and पार्वती "parvati". It then reduces both
spellings to a phonetic key that merges the usual variants: sh/s, ee/i, oo/u, w/v/b, ph/f, x/ks,
au/o, aspirated letters, doubled letters and "singh"/"sing". The tests check 40 names as people
commonly type them, such as "Seeta Devi", "Laxmi Narayan", "Chhote Lal" and "Rathore". Each one
ranks its own ledger name first. The web app also shows every search result in Roman script.

### REST API

```bash
export MANUSCRIPT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
manuscript serve                  # http://127.0.0.1:8000/docs for interactive docs
manuscript serve --host 0.0.0.0 --port 8080
```

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness, version, database check |
| GET | `/stats` | Record counts and average confidence |
| GET | `/persons` | Filter by name, caste, place, relation, family, gender, flag, year range; paginated |
| GET | `/persons/fuzzy?name=` | Spelling-tolerant name search with scores |
| GET | `/persons/{id}`, `/families/{family_id}` | One person, or a whole family |
| GET | `/documents`, `/documents/{id}` | Processed pages and the persons found on each |
| GET | `/families/{family_id}/tree`, `/documents/{id}/tree` | Family tree as people, links and Graphviz DOT |
| POST | `/extract/text` | Run the NLP stage on text; nothing is stored |
| POST | `/extract/image?store=true` | Upload a page: OCR + NLP, optionally saved |

```bash
curl -H "X-API-Key: $MANUSCRIPT_API_KEY" "http://127.0.0.1:8000/persons/fuzzy?name=रामकुमार"
curl -X POST http://127.0.0.1:8000/extract/text      -H "X-API-Key: $MANUSCRIPT_API_KEY"      -H "Content-Type: application/json"      -d '{"text": "जात राजपूत तोमर वासी आगरा
प्रा0 राम कुमार बेटा श्याम लाल"}'
```

Every endpoint except `/health` needs an `X-API-Key` header matching `MANUSCRIPT_API_KEY`,
because the records hold people's names, castes and family links. With no key set the API
answers 503; `MANUSCRIPT_API_OPEN=true` opens it, and is meant only for synthetic demo data. Uploads are limited to `MANUSCRIPT_MAX_UPLOAD_MB` (15 MB by default) and to image types.
OCR set-up problems return 503 and OCR engine failures 502, with the reason in `detail`.

### Web app

```bash
manuscript demo                   # optional: load three synthetic sample pages
manuscript ui                     # http://localhost:8501
```

Four tabs: **Extract** (paste text or upload a page, review the records and their family tree,
save them), **Search** (fuzzy name plus caste, place, relation, year and review filters, CSV
download), **Family tree** (draw a stored page or one family, download it as DOT) and
**Database** (counts and processed documents). Text extraction works without any OCR engine.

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
# The whole reproducible suite on synthetic pages → docs/benchmarks/
manuscript evaluate benchmark            # add --quick for a fast, smaller run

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
The benchmark needs Tesseract with Hindi data, a Devanagari font and Pillow with libraqm for its
OCR sections; the Docker `benchmark` target has all three
(see [docs/benchmarks](docs/benchmarks/README.md)).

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

The pipeline writes to `data/manuscripts.db` (SQLite) by default. The schema is defined with
SQLAlchemy in `orm.py`, so `MANUSCRIPT_DATABASE_URL=postgresql+psycopg://user:pass@host/db`
switches to PostgreSQL (install the `postgres` extra) with no code changes.

```sql
TABLE documents    -- one row per processed image
TABLE persons      -- one row per extracted individual
TABLE rituals      -- ritual dates linked to each person
TABLE locations    -- normalized unique place names
```

**Indexes** on `persons(given_name, surname)`, `persons.caste`, `persons.place`,
`persons.family_id`, `persons.flagged`, `rituals.ritual_date_gregorian`, `rituals.family_id`,
`locations.normalized_name` and the foreign keys `persons.document_id`, `rituals.person_id` and
`rituals.document_id`. Databases created by an older version get missing indexes on first start,
and their page-local family ids are prefixed with the document id.
`manuscript evaluate queries` measures each search with and without them.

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
| Date of Ritual (Gregorian) | YYYY-MM-DD; Vikram Samvat dates are converted (see below) |
| Whose Ritual 1 | Primary person the ritual belongs to |
| Family Id | Groups related individuals within a document block; numbered per page (F001, F002, ...) and stored as `D<document id>-F003` so it is unique across the database |
| confidence | Extraction confidence score (0.0–1.0) |
| flagged | True if below confidence threshold (needs review) |

**Vikram Samvat dates.** Ledgers date rituals by month, fortnight, tithi (lunar day) and
Samvat year, such as "चैत सुदी 5 सम्बत 2001". [`nlp/samvat.py`](src/manuscript_digitizer/nlp/samvat.py)
converts them to Gregorian dates without any data file or dependency. It computes the
positions of the Sun and the Moon (series from Meeus, *Astronomical Algorithms*), finds the
new moons and the sidereal sign changes that name each month and mark leap (adhik) months,
and takes the tithi current at sunrise in New Delhi. Months are counted purnimanta, as in
North Indian ledgers, so "बदी" is the fortnight before "सुदी". Checked against the Swiss
Ephemeris: the Sun–Moon angle is within 0.011° from 1600 to 2200, and 4,998 of 5,000 random
dates fall on the same day (the other two are tithis that end within minutes of sunrise).
Published festival dates, including the adhik Shravana of 2023, are in the tests.

---

## Performance Notes

- **Caching:** `data/ocr_cache.db` stores OCR results keyed by image MD5 hash, OCR engine and preprocessing settings. Re-processing the same images skips OCR entirely, while changing the engine or the preprocessing parameters correctly triggers a fresh call.
- **Parallel OCR:** `manuscript process` uses `ThreadPoolExecutor` (default 4 workers) since Vision API calls are network I/O-bound. Increase `--workers` for faster batch processing on large datasets.
- **Resume capability:** `data/processing_log.csv` tracks processed files. Re-running `manuscript process` skips already-successful images automatically.
- **Indexes:** Indexes are created with the schema and back every search filter. `manuscript evaluate queries` drops them for a full-scan baseline, then rebuilds them.
- **Fuzzy search:** RapidFuzz scores all names in C++; normalization runs once per name per query.

---

## Development

```bash
pip install -e ".[dev,tesseract,api,ui]"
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
pytest -m "not integration" --cov   # unit tests: ~300 tests, about 15 seconds, no network
pytest -m integration               # real Tesseract OCR (skipped if it is not installed)
```

- **Unit tests** never call Google or Tesseract. A fake OCR engine stands in, so the cache,
  batch resume, evaluation and CLI are all tested offline. The Vision client and pytesseract
  are replaced with fakes to test retries, error handling and configuration checks.
- **NLP regression tests** pin down the extraction rules on real Bahi phrasing: names that stop
  at kinship words, `स्त्री` entries, conjoined names (`अजय व विजय`), caste lines and dates.
- **API and web app tests** drive every endpoint through FastAPI's `TestClient` (validation,
  pagination, upload limits, API key, error codes) and run the Streamlit app headless with
  `AppTest`: extract the sample text, save it, then find it again with a fuzzy search.
- **Integration tests** render a Hindi line with a Devanagari font, OCR it with Tesseract and
  run it through the whole pipeline into SQLite. They need `tesseract`, `hin.traineddata`
  and a Devanagari font; set `REQUIRE_OCR=1` to make a missing install fail instead of skip.
- Every test gets its own temporary data folder and no Google credentials, so a local `.env`
  or database is never touched.

### Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request and every push to `main`:

| Job | What it checks |
|---|---|
| Lint and type check | `ruff check`, `ruff format --check`, `mypy` on the oldest supported Python |
| Tests | unit tests with coverage on Python 3.8, 3.10, 3.12, 3.13 (Ubuntu) and 3.12 (Windows); coverage must stay above 85% |
| OCR integration | installs Tesseract with Hindi data and runs the integration tests |

[`.github/workflows/docker.yml`](.github/workflows/docker.yml) builds the image, starts the API and
the web app from it and checks them over HTTP (health, stats, a misspelled-name search). Pushes to
`main` and version tags publish the image to the GitHub Container Registry as
`ghcr.io/ojhaji0/manuscript-digitizer`.

Dependabot opens monthly update PRs for Python packages, GitHub Actions and the Docker base image.

---

## Deployment

### Hosted demo on Streamlit Community Cloud (free)

[`streamlit_app.py`](streamlit_app.py) is the entry point for
[Streamlit Community Cloud](https://share.streamlit.io). Community Cloud installs the package
with the Tesseract and web-app extras from `requirements.txt`, and Tesseract with its Hindi
model from `packages.txt`. One-time setup:

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Choose **Create app → Deploy a public app from GitHub**, pick this repository, branch
   `main` and main file `streamlit_app.py`.
3. Deploy. The app redeploys on every push to `main`.

The app uses Tesseract and loads the three sample pages at start-up. Its disk is not
persistent: saved records disappear when the app restarts.

### Hosted demo on Hugging Face Spaces

[`.github/workflows/deploy-demo.yml`](.github/workflows/deploy-demo.yml) publishes the web app
to a Hugging Face Space (Docker SDK) on every version tag, or on demand from the Actions tab.
Docker Spaces need a Hugging Face PRO account. One-time setup:

1. Create a Hugging Face access token with **write** permission.
2. In the GitHub repository, add it under *Settings → Secrets and variables → Actions* as the
   secret `HF_TOKEN`, and add a variable `HF_SPACE` with the Space id, such as
   `your-hf-user/hindi-manuscript-digitizer`. The Space is created on the first run.
3. Run the **Deploy demo** workflow.

The Space builds the same Dockerfile, serves the web app on port 7860 and loads the sample
pages at start-up. Its disk is not persistent: saved records disappear when the Space restarts.

### Your own server

Copy `.env.example` to `.env`, set `POSTGRES_PASSWORD` and `MANUSCRIPT_API_KEY`, and run
`docker compose up -d`. Put a reverse proxy with TLS (Caddy, nginx) in front of ports 8000
and 8501. Every container has a health check, logs are JSON lines, and the database is
created and indexed on first start.
