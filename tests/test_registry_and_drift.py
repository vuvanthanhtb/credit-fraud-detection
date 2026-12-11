import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from fraud_detection.monitoring.drift import build_reference, compute_drift, psi
from fraud_detection.training.evaluate import best_f1_threshold, evaluate
from fraud_detection.training.registry import ModelRegistry


def _tiny_booster(rng) -> xgb.Booster:
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    return xgb.train({"objective": "binary:logistic"}, xgb.DMatrix(X, label=y), num_boost_round=3)


def test_registry_promote_and_rollback(tmp_path, rng):
    reg = ModelRegistry(tmp_path)
    assert reg.production_version() is None
    for v in ["v20260101_000000", "v20260102_000000"]:
        reg.save(v, _tiny_booster(rng), {"features": ["a", "b", "c"], "threshold": 0.5}, {})
        reg.promote(v)
    assert reg.production_version() == "v20260102_000000"
    assert reg.load().threshold == 0.5
    assert reg.rollback() == "v20260101_000000"
    assert reg.production_version() == "v20260101_000000"


def test_registry_rejects_path_traversal(tmp_path):
    with pytest.raises(FileNotFoundError):
        ModelRegistry(tmp_path).load("../../etc")


def test_psi_identical_is_zero_and_shift_is_large(rng):
    X = pd.DataFrame({"a": rng.normal(size=5000)})
    ref = build_reference(X, rng.uniform(size=5000))
    same = compute_drift(ref, pd.DataFrame({"a": rng.normal(size=5000)}), rng.uniform(size=5000))
    shifted = compute_drift(
        ref, pd.DataFrame({"a": rng.normal(3, 1, size=5000)}), rng.uniform(size=5000)
    )
    assert same["feature_psi"]["a"] < 0.05
    assert shifted["feature_psi"]["a"] > 0.25
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)


def test_evaluate_and_threshold():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    t = best_f1_threshold(y, s)
    m = evaluate(y, s, t)
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["pr_auc"] == pytest.approx(1.0)
