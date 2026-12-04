# Reproducible image: patch-pinned base, hash-locked wheels, tests gate the build.
FROM python:3.13.18-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    BONDENGINE_HOST=0.0.0.0

WORKDIR /app

# 1) dependencies: exact versions + sha256 hashes, binary wheels only, no resolver
COPY requirements.lock .
RUN pip install --require-hashes --no-deps --only-binary=:all: -r requirements.lock

# 2) source, sample data and tests
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# 3) the image only builds if the automated suite passes (slow statistical tests run via `make test-all`)
RUN python -m pytest -q -p no:cacheprovider -m "not slow"

RUN useradd --create-home --uid 10001 app && mkdir -p /app/output && chown -R app /app/output
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
ENTRYPOINT ["python", "-m", "bondengine"]
# default: end-to-end run on sample evaluation data, then exit; use `serve` for the API + UI
CMD ["demo"]
