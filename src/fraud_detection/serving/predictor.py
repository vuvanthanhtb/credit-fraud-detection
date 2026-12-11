"""Logic inference: Feast online features + Redis velocity -> transform -> XGBoost -> quyết định."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import xgboost as xgb

from fraud_detection.features.realtime import VelocityStore
from fraud_detection.features.transform import (
    BATCH_FEATURES,
    MODEL_FEATURES,
    build_feature_vector,
)
from fraud_detection.serving.schemas import TransactionRequest
from fraud_detection.training.registry import LoadedModel, ModelRegistry

log = logging.getLogger(__name__)


class OnlineFeatureClient(Protocol):
    def get(self, user_id: int, merchant_id: int) -> dict[str, Any]: ...


class FeastOnlineFeatureClient:
    """Đọc feature batch mới nhất từ Feast online store (Redis)."""

    def __init__(self, store, feature_service: str):
        self.store = store
        service = store.get_feature_service(feature_service)
        # Dùng danh sách "view:feature" thay vì FeatureService => khỏi tra registry mỗi request
        self.refs = [
            f"{proj.name_to_use()}:{f.name}"
            for proj in service.feature_view_projections
            for f in proj.features
        ]

    def get(self, user_id: int, merchant_id: int) -> dict[str, Any]:
        resp = self.store.get_online_features(
            features=self.refs, entity_rows=[{"user_id": user_id, "merchant_id": merchant_id}]
        ).to_dict()
        return {k: v[0] for k, v in resp.items()}


class FraudPredictor:
    def __init__(
        self,
        registry: ModelRegistry,
        feature_client: OnlineFeatureClient,
        redis_client,
        cfg: dict,
        prediction_log: Path | None = None,
    ):
        self.registry = registry
        self.features = feature_client
        self.redis = redis_client
        scfg = cfg["serving"]
        self.decline_threshold = float(scfg["decline_threshold"])
        self.cache_ttl = int(scfg["prediction_cache_ttl_seconds"])
        self.top_reasons = int(scfg["top_reasons"])
        self.velocity = VelocityStore(redis_client, int(scfg["velocity_window_seconds"]))
        self.prediction_log = prediction_log
        self._log_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self.model: LoadedModel | None = None

    # ------------------------------------------------------------ model lifecycle
    def load_model(self, version: str | None = None) -> str:
        model = self.registry.load(version)
        missing = set(model.features) - set(MODEL_FEATURES)
        if missing:
            raise ValueError(f"Model {model.version} cần feature không còn được tạo: {missing}")
        with self._model_lock:
            self._feature_idx = [MODEL_FEATURES.index(f) for f in model.features]
            self.model = model
        log.info(
            "Loaded model %s (%d features, threshold=%.4f)",
            model.version,
            len(model.features),
            model.threshold,
        )
        return model.version

    @property
    def ready(self) -> bool:
        return self.model is not None

    def refresh_if_changed(self) -> str | None:
        """Nạp model nếu production pointer đã đổi (sau auto-retrain / rollback).

        Trả về version mới nếu có thay đổi, ngược lại None.
        """
        target = self.registry.production_version()
        if target is None or (self.model is not None and self.model.version == target):
            return None
        return self.load_model(target)

    # ------------------------------------------------------------ inference
    def _decide(self, prob: float, review_threshold: float) -> str:
        if prob >= self.decline_threshold:
            return "DECLINE"
        if prob >= review_threshold:
            return "REVIEW"
        return "APPROVE"

    def predict(self, req: TransactionRequest) -> tuple[dict[str, Any], dict[str, float] | None]:
        """Trả về (response, model_features). model_features = None nếu lấy từ cache."""
        t0 = time.perf_counter()
        cache_key = f"pred:{req.transaction_id}"
        # Idempotency: gửi lại cùng transaction_id => trả kết quả cũ, không đếm velocity lần 2
        cached = self.redis.get(cache_key)
        if cached:
            resp = json.loads(cached)
            resp.update(cached=True, latency_ms=round((time.perf_counter() - t0) * 1000, 2))
            return resp, None

        model = self.model
        if model is None:
            raise RuntimeError("Model chưa được nạp")
        ts = req.timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        online = self.features.get(req.user_id, req.merchant_id)
        velocity = self.velocity.get_and_record(
            req.user_id,
            req.transaction_id,
            ts.timestamp(),
            req.amount,
            req.merchant_id,
            req.latitude,
            req.longitude,
        )
        row = {
            "ts": ts.timestamp(),
            "amount": req.amount,
            "channel": req.channel,
            "merchant_category": req.merchant_category,
            "latitude": req.latitude,
            "longitude": req.longitude,
            **{k: online.get(k) for k in BATCH_FEATURES},
            **velocity,
        }
        # Đường numpy thuần (không pandas) -> transform ~0.1ms thay vì ~20ms
        x = build_feature_vector(row)[:, self._feature_idx]
        dmat = xgb.DMatrix(x, feature_names=model.features)
        prob = float(model.booster.predict(dmat)[0])
        contribs = model.booster.predict(dmat, pred_contribs=True)[0][:-1]  # bỏ cột bias

        order = np.argsort(-contribs)[: self.top_reasons]
        values = x[0].astype("float64")
        reasons = [
            {
                "feature": model.features[i],
                "value": None if math.isnan(values[i]) else round(float(values[i]), 4),
                "contribution": round(float(contribs[i]), 4),
            }
            for i in order
            if contribs[i] > 0
        ]
        resp = {
            "transaction_id": req.transaction_id,
            "fraud_probability": round(prob, 6),
            "decision": self._decide(prob, model.threshold),
            "model_version": model.version,
            "review_threshold": round(model.threshold, 6),
            "decline_threshold": self.decline_threshold,
            "reasons": reasons,
            "cached": False,
        }
        self.redis.set(cache_key, json.dumps(resp), ex=self.cache_ttl)
        resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        model_features = {
            k: (None if math.isnan(v) else float(v))
            for k, v in zip(model.features, values, strict=True)
        }
        return resp, model_features

    # ------------------------------------------------------------ logging
    def log_prediction(
        self, req: TransactionRequest, resp: dict, features: dict[str, float]
    ) -> None:
        """Ghi log dự đoán (jsonl) phục vụ monitoring drift & tạo dữ liệu retrain."""
        if self.prediction_log is None:
            return
        record = {
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "request": req.model_dump(mode="json"),
            "fraud_probability": resp["fraud_probability"],
            "decision": resp["decision"],
            "model_version": resp["model_version"],
            "features": features,
        }
        with self._log_lock:
            self.prediction_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.prediction_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
