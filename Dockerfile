# Student Early Warning API (FastAPI + trained model artifacts).
#
#   docker build -t student-early-warning .
#   docker run --rm -p 8000:8000 -v "${PWD}/data:/app/data" student-early-warning
#
# The volume persists the SQLite audit log / interventions and lets the API seed
# the mock LMS from data/processed/test.csv. Without it the API still serves
# /predict and /predict/batch, but the mock LMS starts empty.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libgomp1: OpenMP runtime required by the xgboost wheel on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY artifacts/ artifacts/
COPY dashboard/ dashboard/

# Run as an unprivileged user; it owns only the writable data and log dirs.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p data/processed logs \
    && chown -R appuser:appuser data logs
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
