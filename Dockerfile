# syntax=docker/dockerfile:1
#
# One image for the REST API, the Streamlit app and the CLI:
#   docker build -t manuscript-digitizer .
#   docker run -p 8000:8000 manuscript-digitizer                      # API, docs at /docs
#   docker run -p 8501:8501 -e MANUSCRIPT_SERVICE=ui manuscript-digitizer  # web app
#   docker run manuscript-digitizer stats                             # any CLI command
#
# Tesseract with the Hindi model is included, so OCR works without a cloud account.

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------------------
# Build: install the package and its dependencies into /opt/venv
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
RUN uv venv /opt/venv

WORKDIR /build
ARG EXTRAS=tesseract,api,ui,postgres

# Dependencies first, against an empty package, so code changes reuse this layer.
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    mkdir -p src/manuscript_digitizer \
    && touch src/manuscript_digitizer/__init__.py \
    && uv pip install ".[${EXTRAS}]"

# Drop the stub's build output: the real files can be older than it, and
# setuptools would keep the stale copies.
COPY src ./src
RUN rm -rf build src/*.egg-info \
    && uv pip install --no-deps --reinstall-package manuscript-digitizer .

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="manuscript-digitizer" \
      org.opencontainers.image.description="OCR + NLP pipeline for handwritten Hindi (Bahi) manuscripts" \
      org.opencontainers.image.source="https://github.com/Ojhaji0/Hindi-Manuscript-Digitization" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-hin libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# uid 1000 is also what Hugging Face Spaces runs containers as.
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN mkdir -p /app/data && chown app:app /app/data

COPY --from=builder /opt/venv /opt/venv
COPY --chmod=755 docker/entrypoint.sh docker/healthcheck.py /usr/local/bin/

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MANUSCRIPT_SERVICE=api \
    MANUSCRIPT_DATA_DIR=/app/data \
    MANUSCRIPT_OCR_BACKEND=tesseract \
    MANUSCRIPT_TESSERACT_LANG=hin \
    MANUSCRIPT_LOG_JSON=true \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

USER app
VOLUME ["/app/data"]
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "/usr/local/bin/healthcheck.py"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# ---------------------------------------------------------------------------
# Benchmark suite: adds the Devanagari font and FriBiDi that rendering the
# synthetic pages needs.
#   docker build --target benchmark -t manuscript-digitizer:bench .
#   docker run --rm -v "$PWD/docs/benchmarks:/out" manuscript-digitizer:bench
# ---------------------------------------------------------------------------
FROM runtime AS benchmark
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-lohit-deva libfribidi0 \
    && rm -rf /var/lib/apt/lists/*
USER app
HEALTHCHECK NONE
ENTRYPOINT ["manuscript", "evaluate", "benchmark", "--output", "/out"]

# ---------------------------------------------------------------------------
# Default target: the API / web app / CLI image.
# ---------------------------------------------------------------------------
FROM runtime AS app
