# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security
- The REST API is closed by default. Every endpoint except `/health`, reads
  included, needs an `X-API-Key` header matching `MANUSCRIPT_API_KEY`; with no
  key set it answers 503. `MANUSCRIPT_API_OPEN=true` opens it for synthetic
  demo data only.
- The exploration notebooks no longer hold OCR text of real ledger pages: their
  outputs are cleared and the real names, places and local file paths in their
  code are replaced with made-up samples.
- `.gitignore` keeps page scans, real ground-truth files and tree exports out of
  Git, and a pre-commit hook (nbstripout) strips notebook outputs on commit.

### Added
- Family trees. `family_tree.py` rebuilds each page's families from the stored
  relations: parent, spouse and brother links, the links the ledger implies
  (a grandfather is the named father's father; brothers share parents) and
  generation numbers. Shown in a new **Family tree** tab of the web app and
  under each extraction, served at `/families/{family_id}/tree` and
  `/documents/{id}/tree`, and printed by `manuscript tree` as text, JSON or
  Graphviz DOT.
- Roman-script name search. A fuzzy query with Latin letters ("Hari Singh",
  "shyaam", "Balwant") is matched by sound: `transliteration.py` romanizes
  Devanagari names with Hindi schwa deletion (राम → ram, कमला → kamla) and
  reduces both spellings to a phonetic key. Works in the web app, the
  `/persons/fuzzy` endpoint and `manuscript search --fuzzy`; the web app's
  results also show each name in Roman script.

## [1.1.0] - 2026-12-09

### Added
- Vikram Samvat dates are converted to Gregorian dates by a new module,
  `nlp/samvat.py`, with no dependency. It computes the Sun and the Moon
  (Meeus), names months by the sidereal sign at each new moon, detects adhik
  (leap) months and takes the tithi current at sunrise, with purnimanta months
  as in North Indian ledgers. Checked against the Swiss Ephemeris (Sun–Moon
  angle within 0.011° over 1600–2200; 4,998 of 5,000 random dates on the same
  day) and against published festival dates. Before, these dates kept only
  their text, so the web app showed no dated rituals for the sample pages.
- Free hosted demo on Streamlit Community Cloud: `streamlit_app.py` loads the
  sample pages and runs the web app with Tesseract, and `packages.txt` installs
  Tesseract with its Hindi model. Hugging Face now needs a PRO account for
  Docker Spaces; that workflow stays for those who have one.

### Changed
- `requirements.txt` installs the `tesseract` and `ui` extras.

### Deprecated
- The `hc_instance` argument of `run_nlp_pipeline` is ignored and warns; it will
  be removed in 2.0.

### Removed
- The optional `hindu_calendar` integration, which ignored the fortnight and was
  never installed by any extra, with its `hc_instance` / `hc` parameters on the
  internal helpers `extract_from_image`, `process_image`,
  `extract_from_paragraph` and `extract_date`.

### Fixed
- Family ids are unique across the database. The NLP numbers families per page
  (F001, F002, ...), so every page had an "F001" and a family lookup returned
  unrelated people from every page. Stored ids now carry the document id
  (`D12-F003`); databases written by 1.0.0 are migrated on first start.
  A family lookup on 34,000 persons now takes 0.8 ms instead of 106 ms, and the
  benchmark's average search gain with indexes rose from 56% to 68%.

## [1.0.0] - 2026-12-09

The prototype notebooks have become an installable, tested and deployable package.

### Added
- `manuscript` command-line interface: `process`, `search`, `stats`, `serve`, `ui`,
  `demo`, `augment`, `tune`, `evaluate` and `ground-truth` commands.
- Pluggable OCR engines: Google Cloud Vision (with retries) and offline Tesseract,
  behind one interface, with a result cache keyed by image, engine and preprocessing.
- SQLAlchemy 2.0 storage: SQLite by default, PostgreSQL through `MANUSCRIPT_DATABASE_URL`;
  transactional writes, so re-processing a page never leaves duplicates.
- Spelling-tolerant Devanagari name search (RapidFuzz on normalized names): "रामकुमार"
  finds "राम कुमार", "शन्कर" finds "शंकर".
- REST API (FastAPI) with filtered and paginated search, family and document lookups,
  text and image extraction, optional API key and upload limits.
- Streamlit web app: extract, search and database tabs.
- Docker image (API, web app and CLI; Tesseract Hindi built in), `docker compose` stack
  with PostgreSQL, and a Hugging Face Spaces deployment workflow.
- Reproducible benchmark suite on synthetic ledger pages:
  `manuscript evaluate benchmark` reports NLP F1, OCR character error rate raw vs
  preprocessed under eight scan conditions, query latency with and without indexes,
  fuzzy search latency, OCR cache and parallel batch speedups.
- Test suite (300+ tests, 97% coverage), GitHub Actions CI on Python 3.8–3.13 and
  Windows, Tesseract integration tests, Docker smoke tests, Dependabot.
- Settings from environment variables or `.env`, console or JSON logging.

### Changed
- Image preprocessing now flattens the page background before thresholding and removes
  specks afterwards. On the synthetic benchmark the old pipeline (blur, adaptive
  threshold) raised the character error rate of noisy pages from about 1% to over 90%;
  the new one keeps every scan condition close to clean and fixes shadowed and
  stained pages that raw OCR cannot read. See [docs/benchmarks](docs/benchmarks/README.md).
- Foreign keys (`persons.document_id`, `rituals.person_id`, `rituals.document_id`) are
  indexed, and the name index covers given name and surname. Every person search joins
  the rituals table, so all searches got faster; older databases get the new indexes on
  first start.
- Fuzzy name search scores each distinct spelling once and fetches only the matching
  people: 190–230 ms down to 7–13 ms on a database of 34,000 persons.
- `manuscript evaluate queries` times the searches the app actually runs instead of
  hand-written SQL.

### Fixed
- Names no longer run on into kinship words, and name lists ("X, Y व Z") are split
  into separate persons.
- Caste/place header lines are recognised on every line of a page, not only the first.
- Months spelled "क्वार", "कुंवार", "भादों" and "असाढ" are recognised; a date line in these
  months used to become a bogus person.
- `query()` commits write statements and returns an empty list for them.

[Unreleased]: https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Ojhaji0/Hindi-Manuscript-Digitization/releases/tag/v1.0.0
