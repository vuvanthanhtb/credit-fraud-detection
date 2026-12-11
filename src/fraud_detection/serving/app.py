"""FastAPI service chấm điểm gian lận theo thời gian thực.

Chạy: uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import redis
from fastapi import BackgroundTasks, FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app

from fraud_detection import __version__
from fraud_detection.config import load_config
from fraud_detection.serving.predictor import FeastOnlineFeatureClient, FraudPredictor
from fraud_detection.serving.schemas import (
    FeedbackRequest,
    ModelInfo,
    PredictionResponse,
    TransactionRequest,
)
from fraud_detection.training.registry import ModelRegistry

log = logging.getLogger(__name__)

PREDICTIONS = Counter(
    "fraud_predictions_total", "Số dự đoán theo quyết định", ["decision", "cached"]
)
LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "Độ trễ dự đoán end-to-end",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
)
SCORES = Histogram(
    "fraud_score",
    "Phân phối fraud_probability",
    buckets=(0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0),
)
ERRORS = Counter("fraud_prediction_errors_total", "Số lỗi khi dự đoán")
FEEDBACK = Counter("fraud_feedback_total", "Số nhãn phản hồi nhận được", ["is_fraud"])
MODEL_INFO = Gauge(
    "fraud_model_info", "Model version đang phục vụ", ["version"], multiprocess_mode="liveall"
)


def _metrics_app():
    """Nhiều worker (uvicorn --workers / WEB_CONCURRENCY) => gộp metric từ mọi tiến trình."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        from prometheus_client import CollectorRegistry, multiprocess

        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return make_asgi_app(registry=registry)
    return make_asgi_app()


def build_predictor() -> FraudPredictor:
    """Tạo predictor thật: Feast online store + Redis + model registry."""
    from fraud_detection.features.store import feature_service_name, get_store

    cfg = load_config()
    redis_client = redis.Redis(
        host=cfg.redis_host, port=cfg.redis_port, db=cfg["serving"]["redis_db"], socket_timeout=1.0
    )
    return FraudPredictor(
        registry=ModelRegistry(cfg.path("model_registry")),
        feature_client=FeastOnlineFeatureClient(get_store(), feature_service_name()),
        redis_client=redis_client,
        cfg=cfg,
        prediction_log=cfg.path("prediction_log"),
    )


_current_gauge_version: str | None = None


def _set_model_gauge(version: str) -> None:
    """version đang phục vụ = 1, version cũ = 0 (clear() không áp dụng cho multiprocess mode)."""
    global _current_gauge_version
    if _current_gauge_version and _current_gauge_version != version:
        MODEL_INFO.labels(version=_current_gauge_version).set(0)
    MODEL_INFO.labels(version=version).set(1)
    _current_gauge_version = version


def create_app(predictor: FraudPredictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        p = predictor or build_predictor()
        try:
            _set_model_gauge(p.load_model())
        except FileNotFoundError as e:
            # vẫn khởi động để /health trả lời; /ready báo chưa sẵn sàng; watcher sẽ nạp sau
            log.error("%s", e)
        app.state.predictor = p

        # Watcher: tự nạp model mới khi auto-retraining promote version khác (không downtime)
        stop = threading.Event()
        poll = load_config()["serving"]["model_poll_seconds"]

        def watch() -> None:
            while not stop.wait(poll):
                try:
                    new = p.refresh_if_changed()
                    if new:
                        _set_model_gauge(new)
                        log.warning("Tự động chuyển sang model %s", new)
                except Exception:  # noqa: BLE001
                    log.exception("Lỗi khi kiểm tra model mới")

        watcher = threading.Thread(target=watch, name="model-watcher", daemon=True)
        watcher.start()
        yield
        stop.set()

    app = FastAPI(
        title="Credit Card Fraud Detection API",
        description="Chấm điểm gian lận giao dịch thẻ tín dụng theo thời gian thực "
        "(Feast + Redis + XGBoost).",
        version=__version__,
        lifespan=lifespan,
    )
    app.mount("/metrics", _metrics_app())

    def _predictor() -> FraudPredictor:
        return app.state.predictor

    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready():
        p = _predictor()
        try:
            p.redis.ping()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"Redis không sẵn sàng: {e}") from e
        if not p.ready:
            raise HTTPException(503, "Chưa nạp được model production")
        return {"status": "ready", "model_version": p.model.version}

    # Hàm sync => FastAPI chạy trong threadpool, không chặn event loop (Feast/Redis client là sync)
    @app.post("/v1/predict", response_model=PredictionResponse, tags=["scoring"])
    def predict(req: TransactionRequest, background: BackgroundTasks):
        p = _predictor()
        if not p.ready:
            raise HTTPException(503, "Chưa nạp được model production")
        try:
            with LATENCY.time():
                resp, features = p.predict(req)
        except Exception as e:
            ERRORS.inc()
            log.exception("Lỗi khi dự đoán %s", req.transaction_id)
            raise HTTPException(500, "Lỗi nội bộ khi chấm điểm giao dịch") from e
        PREDICTIONS.labels(decision=resp["decision"], cached=str(resp["cached"]).lower()).inc()
        if features is not None:
            SCORES.observe(resp["fraud_probability"])
            background.add_task(p.log_prediction, req, resp, features)
        return resp

    @app.post("/v1/feedback", tags=["scoring"])
    def feedback(fb: FeedbackRequest):
        """Nhận nhãn thật (chargeback / kết quả review) — nguồn dữ liệu cho lần retrain kế tiếp."""
        cfg = load_config()
        path = cfg.path("feedback_log")
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {**fb.model_dump(), "received_at": datetime.now(timezone.utc).isoformat()}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        FEEDBACK.labels(is_fraud=str(fb.is_fraud).lower()).inc()
        return {"status": "accepted"}

    @app.get("/v1/model", response_model=ModelInfo, tags=["model"])
    def model_info():
        p = _predictor()
        if not p.ready:
            raise HTTPException(503, "Chưa nạp được model production")
        m = p.model.metadata
        return ModelInfo(
            version=m["version"],
            created_at=m["created_at"],
            feature_service=m["feature_service"],
            n_features=len(m["features"]),
            threshold=m["threshold"],
            test_metrics=m["metrics"]["test"],
        )

    @app.post("/v1/model/reload", tags=["model"])
    def reload_model(version: str | None = None):
        """Hot-reload model production (hoặc một version chỉ định) mà không cần restart service."""
        p = _predictor()
        try:
            loaded = p.load_model(version)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        _set_model_gauge(loaded)
        return {"status": "reloaded", "model_version": loaded}

    return app


app = create_app()
