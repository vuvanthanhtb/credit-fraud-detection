# Một image dùng chung cho API, pipeline (training / monitor) và MLflow server
# -> đảm bảo cùng code, cùng dependency.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    FRAUD_PROJECT_ROOT=/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

# libgomp1: OpenMP runtime cho XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài dependency trước để tận dụng layer cache
COPY pyproject.toml README.md ./
COPY src/fraud_detection/__init__.py src/fraud_detection/__init__.py
RUN pip install .

COPY src ./src
COPY configs ./configs
COPY pipelines ./pipelines
COPY scripts ./scripts
RUN pip install --no-deps . \
    && useradd --create-home --uid 1000 app \
    && mkdir -p data models /tmp/prometheus /mlflow \
    && chown -R app:app /app /tmp/prometheus /mlflow
USER app

# Nhiều worker (GIL => 1 tiến trình chỉ dùng 1 core); metric Prometheus gộp qua multiprocess dir
ENV WEB_CONCURRENCY=4 \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1

# uvicorn đọc số worker từ WEB_CONCURRENCY
CMD ["sh", "-c", "rm -rf \"$PROMETHEUS_MULTIPROC_DIR\" && mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && exec uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000"]
