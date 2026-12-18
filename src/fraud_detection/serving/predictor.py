"""Logic inference: request -> transform -> XGBoost (+ SHAP) -> quyết định."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from fraud_detection.features.transform import MODEL_FEATURES, build_feature_vector
from fraud_detection.training.registry import LoadedModel

log = logging.getLogger(__name__)


class LRUCache:
    """Cache kết quả theo transaction_id (idempotency) trong bộ nhớ, an toàn đa luồng."""

    def __init__(self, maxsize: int):
        """Tạo cache rỗng chứa tối đa maxsize phần tử."""
        self.maxsize = maxsize
        self._data: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        """Lấy kết quả đã cache theo khóa (None nếu chưa có)."""
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def set(self, key: str, value: dict) -> None:
        """Lưu kết quả vào cache, loại bỏ phần tử cũ nhất khi vượt dung lượng."""
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)


def seconds_of_day(now: datetime | None = None) -> float:
    """Số giây đã trôi qua kể từ 00:00 (UTC) của thời điểm hiện tại."""
    now = now or datetime.now(timezone.utc)
    return float(now.hour * 3600 + now.minute * 60 + now.second)


class FraudPredictor:
    def __init__(self, registry, cfg: dict, prediction_log: Path | None = None):
        """Khởi tạo predictor từ registry (local hoặc MLflow) và cấu hình serving."""
        self.registry = registry
        scfg = cfg["serving"]
        self.decline_threshold = float(scfg["decline_threshold"])
        self.top_reasons = int(scfg["top_reasons"])
        self.cache = LRUCache(int(scfg["prediction_cache_size"]))
        self.prediction_log = prediction_log
        self._log_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self.model: LoadedModel | None = None

    # ------------------------------------------------------------ model lifecycle
    def load_model(self, version: str | None = None) -> str:
        """Nạp một version model (mặc định production) và kiểm tra feature tương thích."""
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
        """True khi đã có model để chấm điểm."""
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
        """Đổi xác suất gian lận thành quyết định APPROVE / REVIEW / DECLINE."""
        if prob >= self.decline_threshold:
            return "DECLINE"
        if prob >= review_threshold:
            return "REVIEW"
        return "APPROVE"

    def predict(self, req) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Trả về (response, thông tin để log). Thông tin log = None nếu lấy từ cache."""
        t0 = time.perf_counter()
        # Idempotency: gửi lại cùng transaction_id => trả kết quả cũ
        cached = self.cache.get(req.transaction_id)
        if cached:
            resp = {**cached, "cached": True}
            resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return resp, None

        model = self.model
        if model is None:
            raise RuntimeError("Model chưa được nạp")
        row = req.model_dump()
        row["Time"] = row["Time"] if row["Time"] is not None else seconds_of_day()
        x = build_feature_vector(row)[:, self._feature_idx]
        dmat = xgb.DMatrix(x, feature_names=model.features)
        prob = float(model.booster.predict(dmat)[0])
        contribs = model.booster.predict(dmat, pred_contribs=True)[0][:-1]  # bỏ cột bias

        values = x[0].astype("float64")
        reasons = [
            {
                "feature": model.features[i],
                "value": round(float(values[i]), 4),
                "contribution": round(float(contribs[i]), 4),
            }
            for i in np.argsort(-contribs)[: self.top_reasons]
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
        self.cache.set(req.transaction_id, resp)
        resp = {**resp, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        log_info = {
            "time": row["Time"],
            "features": {k: float(v) for k, v in zip(model.features, values, strict=True)},
        }
        return resp, log_info

    # ------------------------------------------------------------ logging
    def log_prediction(self, req, resp: dict, log_info: dict[str, Any]) -> None:
        """Ghi log dự đoán (jsonl) phục vụ monitoring drift & tạo dữ liệu retrain."""
        if self.prediction_log is None:
            return
        record = {
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "request": req.model_dump(mode="json"),
            "time": log_info["time"],
            "fraud_probability": resp["fraud_probability"],
            "decision": resp["decision"],
            "model_version": resp["model_version"],
            "features": log_info["features"],
        }
        with self._log_lock:
            self.prediction_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.prediction_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
