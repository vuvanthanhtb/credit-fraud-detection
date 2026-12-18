"""Test registry MLflow trên file SQLite tạm, không cần tracking server."""

import numpy as np
import pytest
import xgboost as xgb

from fraud_detection.config import load_config
from fraud_detection.training.mlflow_registry import MlflowModelRegistry
from fraud_detection.training.registry import ModelRegistry, get_registry

V1, V2 = "v20260101_000000", "v20260102_000000"


def _booster(rng) -> xgb.Booster:
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    return xgb.train(
        {"objective": "binary:logistic"},
        xgb.DMatrix(X, label=y, feature_names=["a", "b", "c"]),
        num_boost_round=3,
    )


def _metadata(version: str, pr_auc: float) -> dict:
    return {
        "version": version,
        "features": ["a", "b", "c"],
        "threshold": 0.3,
        "params": {"max_depth": 6, "learning_rate": 0.05},
        "threshold_strategy": {"strategy": "cost"},
        "data": {"n_train": 100},
        "metrics": {"valid": {"pr_auc": pr_auc}, "test": {"pr_auc": pr_auc, "recall": 0.7}},
        "quality_gate": {"passed": True, "reasons": []},
    }


@pytest.fixture
def registry(tmp_path):
    return MlflowModelRegistry(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment="test",
        model_name="fraud-test",
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )


def test_save_promote_load_rollback(registry, rng):
    assert registry.production_version() is None
    boosters = {}
    for v, pr_auc in [(V1, 0.7), (V2, 0.8)]:
        boosters[v] = _booster(rng)
        uri = registry.save(v, boosters[v], _metadata(v, pr_auc), {"features": {}, "n_samples": 1})
        assert uri.startswith("models:/fraud-test/")
        registry.promote(v)

    assert registry.list_versions() == [V1, V2]
    assert registry.production_version() == V2
    m = registry.load()
    assert m.version == V2 and m.threshold == 0.3 and m.features == ["a", "b", "c"]
    X = xgb.DMatrix(rng.normal(size=(5, 3)), feature_names=["a", "b", "c"])
    np.testing.assert_allclose(m.booster.predict(X), boosters[V2].predict(X))
    assert registry.metadata(V1)["metrics"]["test"]["pr_auc"] == 0.7
    assert registry.reference_stats()["n_samples"] == 1

    assert registry.rollback() == V1
    assert registry.production_version() == V1


def test_metrics_and_params_are_tracked(registry, rng):
    from mlflow import MlflowClient

    registry.save(V1, _booster(rng), _metadata(V1, 0.75), {})
    client = MlflowClient(tracking_uri=registry.tracking_uri)
    exp = client.get_experiment_by_name("test")
    run = client.search_runs([exp.experiment_id])[0]
    assert run.data.metrics["test_pr_auc"] == 0.75
    assert run.data.params["max_depth"] == "6"
    assert run.data.tags["app_version"] == V1 and run.data.tags["quality_gate"] == "pass"


def test_unknown_or_invalid_version(registry, rng):
    registry.save(V1, _booster(rng), _metadata(V1, 0.7), {})
    with pytest.raises(FileNotFoundError):
        registry.load("../../etc")
    with pytest.raises(FileNotFoundError):
        registry.load(V2)
    with pytest.raises(FileNotFoundError):
        registry.load()  # chưa promote


def test_get_registry_backend_switch(monkeypatch, tmp_path):
    cfg = load_config()
    monkeypatch.setenv("MODEL_REGISTRY_BACKEND", "local")
    assert isinstance(get_registry(cfg), ModelRegistry)
    monkeypatch.setenv("MODEL_REGISTRY_BACKEND", "mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'x.db'}")
    reg = get_registry(cfg)
    assert isinstance(reg, MlflowModelRegistry) and reg.tracking_uri.endswith("x.db")
    monkeypatch.setenv("MODEL_REGISTRY_BACKEND", "s3")
    with pytest.raises(ValueError):
        get_registry(cfg)
