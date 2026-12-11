"""Test API với Redis giả (fakeredis) + feature client giả, không cần hạ tầng thật."""

import fakeredis
import numpy as np
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from fraud_detection.config import load_config
from fraud_detection.features.transform import MODEL_FEATURES
from fraud_detection.serving.app import create_app
from fraud_detection.serving.predictor import FraudPredictor
from fraud_detection.training.registry import ModelRegistry

VERSION = "v20260101_000000"


class StubFeatureClient:
    def get(self, user_id, merchant_id):
        if user_id == 404:  # user mới: Feast trả None cho mọi feature
            return {}
        return {
            "home_latitude": 21.03,
            "home_longitude": 105.85,
            "credit_limit": 3000.0,
            "account_created_unix": 1.6e9,
            "user_txn_count_7d": 10.0,
            "user_amount_mean_7d": 40.0,
            "user_amount_std_7d": 15.0,
            "user_txn_count_30d": 40.0,
            "user_amount_mean_30d": 42.0,
            "user_amount_max_30d": 150.0,
            "user_distinct_merchants_30d": 12.0,
            "user_online_ratio_30d": 0.2,
            "user_night_ratio_30d": 0.01,
            "merchant_txn_count_7d": 50.0,
            "merchant_amount_mean_30d": 45.0,
            "merchant_fraud_rate_30d": 0.002,
        }


@pytest.fixture
def client(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, len(MODEL_FEATURES)))
    y = (X[:, 0] > 1).astype(int)  # cột 0 = amount
    booster = xgb.train(
        {"objective": "binary:logistic"}, xgb.DMatrix(X, label=y, feature_names=MODEL_FEATURES), 5
    )
    reg = ModelRegistry(tmp_path / "models")
    reg.save(
        VERSION,
        booster,
        {
            "version": VERSION,
            "features": MODEL_FEATURES,
            "threshold": 0.5,
            "created_at": "2026-01-01",
            "feature_service": "fraud_detection_v1",
            "metrics": {"test": {"pr_auc": 0.9}},
        },
        {},
    )
    reg.promote(VERSION)
    predictor = FraudPredictor(
        registry=reg,
        feature_client=StubFeatureClient(),
        redis_client=fakeredis.FakeRedis(),
        cfg=load_config(),
        prediction_log=tmp_path / "pred.jsonl",
    )
    with TestClient(create_app(predictor)) as c:
        c.log_path = tmp_path / "pred.jsonl"
        yield c


def _txn(**kw):
    body = {
        "transaction_id": "T-1",
        "user_id": 42,
        "merchant_id": 7,
        "amount": 35.0,
        "channel": "pos",
        "merchant_category": "grocery",
        "latitude": 21.03,
        "longitude": 105.85,
        "timestamp": "2026-01-10T10:00:00Z",
    }
    body.update(kw)
    return body


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["model_version"] == VERSION


def test_predict_response_shape(client):
    r = client.post("/v1/predict", json=_txn())
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW", "DECLINE"}
    assert body["model_version"] == VERSION
    assert body["cached"] is False
    assert client.log_path.exists()  # log dự đoán cho monitoring


def test_predict_is_idempotent(client):
    first = client.post("/v1/predict", json=_txn(transaction_id="T-dup")).json()
    second = client.post("/v1/predict", json=_txn(transaction_id="T-dup")).json()
    assert second["cached"] is True
    assert second["fraud_probability"] == first["fraud_probability"]


def test_velocity_accumulates_between_requests(client):
    client.post("/v1/predict", json=_txn(transaction_id="A1", timestamp="2026-01-10T10:00:00Z"))
    client.post("/v1/predict", json=_txn(transaction_id="A2", timestamp="2026-01-10T10:05:00Z"))
    keys = client.app.state.predictor.redis.zcard("velocity:42")
    assert keys == 2


def test_unknown_user_still_scored(client):
    assert (
        client.post("/v1/predict", json=_txn(user_id=404, transaction_id="T-new")).status_code
        == 200
    )


@pytest.mark.parametrize(
    "bad", [{"amount": -5}, {"channel": "fax"}, {"latitude": 200}, {"user_id": 0}]
)
def test_validation_errors(client, bad):
    assert client.post("/v1/predict", json=_txn(**bad)).status_code == 422


def test_model_info_and_reload(client):
    assert client.get("/v1/model").json()["version"] == VERSION
    assert client.post("/v1/model/reload").json()["model_version"] == VERSION
    assert client.post("/v1/model/reload", params={"version": "../../etc"}).status_code == 404


def test_metrics_endpoint(client):
    client.post("/v1/predict", json=_txn(transaction_id="M1"))
    assert "fraud_predictions_total" in client.get("/metrics/").text


def test_auto_reload_when_production_pointer_changes(client):
    """Auto-retrain promote version mới -> predictor tự nạp, không cần restart."""
    p = client.app.state.predictor
    assert p.refresh_if_changed() is None  # chưa đổi
    new = "v20260102_000000"
    p.registry.save(new, p.model.booster, {**p.model.metadata, "version": new}, {})
    p.registry.promote(new)
    assert p.refresh_if_changed() == new
    assert client.post("/v1/predict", json=_txn(transaction_id="R1")).json()["model_version"] == new
