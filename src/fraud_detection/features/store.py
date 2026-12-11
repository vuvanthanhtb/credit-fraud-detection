"""Tiện ích làm việc với Feast Feature Store: apply, materialize, lấy feature."""

from __future__ import annotations

import importlib.util
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
from feast import FeatureStore

from fraud_detection.config import load_config

log = logging.getLogger(__name__)


def get_store() -> FeatureStore:
    cfg = load_config()  # đảm bảo FEAST_REDIS_CONNECTION đã được set
    return FeatureStore(repo_path=str(cfg.path("feature_repo")))


def _load_definitions():
    cfg = load_config()
    path = cfg.path("feature_repo") / "definitions.py"
    spec = importlib.util.spec_from_file_location("feature_repo_definitions", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def apply() -> None:
    """Tương đương `feast apply`: đăng ký entity / feature view / feature service vào registry."""
    cfg = load_config()
    (cfg.path("feature_repo").parent / "data" / "feast").mkdir(parents=True, exist_ok=True)
    defs = _load_definitions()
    objects = [
        defs.user,
        defs.merchant,
        defs.user_profile,
        defs.user_transaction_stats,
        defs.merchant_stats,
        defs.fraud_detection_v1,
    ]
    get_store().apply(objects)
    log.info("Feast apply xong: %d object", len(objects))


def materialize(end: datetime | None = None, lookback_days: int = 3650) -> None:
    """Đẩy giá trị feature mới nhất từ offline store (parquet) lên online store (Redis)."""
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)
    get_store().materialize(start_date=start, end_date=end)
    log.info("Materialize xong: %s -> %s", start.isoformat(), end.isoformat())


def feature_service_name() -> str:
    return load_config()["features"]["feature_service"]


def get_historical_features(entity_df: pd.DataFrame) -> pd.DataFrame:
    store = get_store()
    service = store.get_feature_service(feature_service_name())
    return store.get_historical_features(entity_df=entity_df, features=service).to_df()
