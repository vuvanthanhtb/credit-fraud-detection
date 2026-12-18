"""Test API với registry tạm và model nhỏ, không cần hạ tầng thật."""

import numpy as np
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from fraud_detection.config import load_config
from fraud_detection.data.dataset import PCA_COLUMNS
from fraud_detection.features.transform import MODEL_FEATURES
from fraud_detection.serving.app import create_app
from fraud_detection.serving.predictor import FraudPredictor
from fraud_detection.training.registry import ModelRegistry

VERSION = "v20260101_000000"


@pytest.fixture
def client(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, len(MODEL_FEATURES)))
    y = (X[:, MODEL_FEATURES.index("V14")] < -1).astype(int)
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
            "metrics": {"test": {"pr_auc": 0.9}},
        },
        {},
    )
    reg.promote(VERSION)
    predictor = FraudPredictor(
        registry=reg, cfg=load_config(), prediction_log=tmp_path / "pred.jsonl"
    )
    with TestClient(create_app(predictor)) as c:
        c.log_path = tmp_path / "pred.jsonl"
        yield c


def _txn(**kw):
    body = {"transaction_id": "T-1", "Time": 3600.0, "Amount": 35.0}
    body.update({c: 0.1 for c in PCA_COLUMNS})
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


def test_time_is_optional_and_logged(client):
    import json

    client.post("/v1/predict", json=_txn(transaction_id="NT", Time=None))
    rec = json.loads(client.log_path.read_text().splitlines()[-1])
    assert 0 <= rec["time"] < 86400 and len(rec["features"]) == len(MODEL_FEATURES)


def test_high_risk_transaction_flagged(client):
    body = client.post("/v1/predict", json=_txn(transaction_id="F1", V14=-5.0)).json()
    assert body["decision"] != "APPROVE"
    assert body["reasons"][0]["feature"] == "V14"


@pytest.mark.parametrize(
    "bad", [{"Amount": -5}, {"V1": None}, {"V3": "abc"}, {"Time": -1}, {"transaction_id": ""}]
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
