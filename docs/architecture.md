# Architecture

This document explains how a scanned ledger page becomes searchable records, how the
code is organised, and why the main design choices were made. Usage instructions are
in the [README](../README.md).

## The problem

Bahi ledgers are handwritten Hindi genealogy registers kept by family record-keepers.
A page lists people with their relatives, caste, home village and the date of a ritual:

```
बही खंगार की नम्बर 12
ठाकुर (राठौर) वासी ग्वालियर के
प्रा0 हरि सिंह बेटा मोहन सिंह पोता गोपाल सिंह
मिती चैत सुदी 5 सम्बत 2001
```

From this the system extracts *हरि सिंह* (self), *मोहन सिंह* (father) and *गोपाल सिंह*
(grandfather), all Thakur (Rathore) from Gwalior, with the ritual date in the Vikram
Samvat calendar. The hard parts are OCR on faded handwriting, the ledger's compressed
grammar, inconsistent spelling of names, and two calendars.

## Data flow

```mermaid
flowchart LR
    A[Page image] --> B[Preprocessing<br/>OpenCV]
    B --> C{OCR engine}
    C -->|Google Vision| D[Text]
    C -->|Tesseract hin| D
    K[(OCR cache)] <--> C
    D --> E[NLP pipeline<br/>5 stages]
    E --> F[PersonRecord list]
    F --> G[(SQLAlchemy<br/>SQLite / PostgreSQL)]
    G --> H[CLI search]
    G --> I[REST API]
    G --> J[Streamlit app]
```

1. **Preprocessing** (`preprocessing.py`): grayscale, median blur, background flattening
   (divide by a morphological closing, which removes shadows and stains), Otsu
   threshold, speck removal, deskew (Hough transform), border crop. Every step has a
   parameter that `manuscript tune` can grid-search against ground truth.
2. **OCR** (`ocr/`): an `OCRBackend` interface with two engines. Google Cloud Vision is
   retried with exponential backoff on transient errors; Tesseract runs offline. Results
   are cached in SQLite under a key made of the image hash, the engine (and its
   language), and a fingerprint of the preprocessing settings, so changing any of them
   never returns stale text.
3. **NLP** (`nlp/`): rule-based, because there is no labelled corpus to train on and the
   ledger grammar is regular enough for patterns.
   - `text.py` cleans OCR noise, converts Devanagari digits and splits paragraphs.
   - `entities.py` optionally asks Google Natural Language for named entities.
   - `relations.py` reads each line with 60+ patterns: "X बेटा Y" (Y is X's father),
     "X के भाई Y व Z", "X स्त्री Y" (wife), possessives and implied subjects.
   - `dates.py` parses Gregorian dates and Vikram Samvat dates (month, fortnight,
     lunar day, year); `samvat.py` converts the latter to Gregorian dates.
   - `validation.py` gives each record a confidence and flags doubtful ones for review.
   - `pipeline.py` carries context (current caste, place, family, date) across lines.
4. **Storage** (`orm.py`, `storage.py`): four tables (documents, persons, rituals,
   locations) with eleven indexes, including the foreign keys SQLite leaves unindexed.
   Writing a page is one transaction that replaces the page's earlier records, which
   makes re-processing safe and lets parallel batch workers write at the same time.
   The NLP numbers families per page (F001, F002, ...); storage prefixes the document
   id (`D12-F003`), so a family id names one family in the whole database.
5. **Search** (`search.py`, `fuzzy.py`): structured filters with pagination, and fuzzy
   name search. Names are normalised before comparison (nukta dropped, chandrabindu and
   half nasals turned into anusvara, श/ष→स, ब→व, ण→न, long vowels shortened, spaces
   removed) and then scored with RapidFuzz, so "बिजय" matches "विजय". A name typed in
   Roman script goes through `transliteration.py` instead: Devanagari names are read
   aloud in Latin letters (with Hindi schwa deletion: राम → ram, कमला → kamla) and both
   sides are reduced to a phonetic key, so "Hari Singh" matches "हरि सिंह".
6. **Family trees** (`family_tree.py`): reads the stored relation text back into parent,
   spouse and brother links, infers the ones the ledger leaves out (a grandfather is the
   named father's father; brothers share parents), numbers the generations and renders
   the tree as Graphviz DOT, JSON or indented text.

## Layers

```
cli.py   api/   ui/          ← interfaces: argument parsing, HTTP, widgets; no logic
   │       │      │
batch.py  search.py  family_tree.py  demo.py      ← use cases
evaluation.py  benchmark.py  tuning.py  ground_truth.py
   │          │
preprocessing  ocr/  nlp/  orm.py  storage.py  fuzzy.py   ← domain and infrastructure
synthetic.py  augmentation.py  metrics.py
   │
config.py  models.py  exceptions.py  logging_config.py    ← shared
```

- The three interfaces call the same functions, so a fix in the pipeline reaches the
  CLI, the API and the web app at once.
- Errors are typed (`ConfigurationError`, `OCRError`, `ImageLoadError`, `DataError`).
  The CLI turns them into one-line messages with exit code 1; the API maps them to
  503, 502 and 422.
- All settings live in one Pydantic model read from `MANUSCRIPT_*` environment
  variables or `.env`.

## Design decisions

| Decision | Why |
|---|---|
| Rules, not a trained NER model | No labelled ledger data exists; the grammar is formulaic. Rules are explainable to archivists and each fix is a test case. |
| Two OCR engines behind one interface | Vision reads handwriting best but costs money and needs a network; Tesseract makes the project free to run, test and demo. |
| Cache keyed by preprocessing fingerprint | Tuning re-runs OCR many times; a key without the settings would silently return old text. |
| SQLAlchemy Core for search, ORM for writes | Writes need relationships and cascades; search needs plain, fast SQL with dynamic filters. |
| SQLite default, PostgreSQL optional | One file is enough for a single archive; the same code serves a shared deployment. |
| Synthetic benchmark pages | Real ledgers belong to families and cannot be published. Generated pages make every number reproducible; the limits are stated next to the results. |
| Own Samvat converter, from astronomy | A Samvat date names a tithi, which depends on the angle between the Moon and the Sun at sunrise, so no fixed table or offset works. Computing the positions (Meeus) needs no data files or network, and is checked against the Swiss Ephemeris and published festival dates. Purnimanta month counting and New Delhi sunrise follow North Indian ledgers. |
| Own romanization with schwa deletion, not a transliteration library | Scheme libraries (ITRANS, IAST) write every inherent "a" (राम → rāma), which is not how anyone types a name. Searching needs the spelling people use, and a rule that drops the silent "a" gets राम, कमला and पार्वती right where a letter-by-letter mapping gets all three wrong. |
| Trees rebuilt from relation text, not stored | The relation strings are already the record of who is whose kin, and archivists correct them by hand. Rebuilding on demand keeps one source of truth, needs no schema change and works on every database written so far. |
| Thread pool for batches | OCR is I/O (API calls) or a subprocess (Tesseract), so threads run in parallel without the cost of processes. |

## Testing

- `tests/unit/`: everything except real OCR. A fake OCR engine returns fixed text, every
  test gets its own data folder, and no test touches the network.
- `tests/integration/`: renders Hindi text, reads it with real Tesseract and checks the
  database. CI installs Tesseract with the Hindi model to run them.
- Docker smoke tests start the API and the web app from the built image.
- The benchmark suite runs in quick mode in CI, so the OCR and preprocessing path is
  exercised end to end on every pull request.
