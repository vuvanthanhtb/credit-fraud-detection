"""Test cho tối ưu ngưỡng, so sánh mô hình, vòng phản hồi (ingest) và chính sách auto-retrain."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data.ingest import logged_transactions
from fraud_detection.monitoring.retrain_policy import decide, live_performance
from fraud_detection.training.evaluate import (
    evaluate,
    operating_curve,
    select_threshold,
    tpr_at_fpr,
)


# --------------------------------------------------------------- tối ưu ngưỡng
@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.01).astype(int)
    s = np.clip(rng.normal(0.1 + 0.6 * y, 0.15), 0, 1)
    amounts = rng.uniform(10, 500, len(y))
    return y, s, amounts


def test_operating_curve_matches_evaluate(scored):
    y, s, _ = scored
    c = operating_curve(y, s)
    for i in [0, len(c["threshold"]) // 3, len(c["threshold"]) - 1]:
        m = evaluate(y, s, c["threshold"][i])
        assert c["tpr"][i] == pytest.approx(m["recall"])
        assert c["fpr"][i] == pytest.approx(m["false_positive_rate"])


@pytest.mark.parametrize("target", [0.001, 0.01, 0.05])
def test_target_fpr_respected(scored, target):
    y, s, _ = scored
    t = select_threshold(y, s, "target_fpr", target_fpr=target)
    assert evaluate(y, s, t)["false_positive_rate"] <= target
    assert tpr_at_fpr(y, s, target) == pytest.approx(evaluate(y, s, t)["recall"])


def test_target_recall_respected(scored):
    y, s, _ = scored
    t = select_threshold(y, s, "target_recall", target_recall=0.9)
    assert evaluate(y, s, t)["recall"] >= 0.9


def test_cost_threshold_moves_up_when_false_positives_cost_more(scored):
    y, s, a = scored
    cheap = select_threshold(y, s, "cost", a, fp_cost=1)
    expensive = select_threshold(y, s, "cost", a, fp_cost=500)
    assert expensive >= cheap


def test_unknown_strategy_rejected(scored):
    y, s, _ = scored
    with pytest.raises(ValueError):
        select_threshold(y, s, "magic")


# --------------------------------------------------------------- so sánh mô hình
def test_all_four_models_fit_and_score(rng):
    from fraud_detection.training import compare

    cfg = load_config()
    X = rng.normal(size=(600, 6))
    X[rng.random(X.shape) < 0.05] = np.nan  # có giá trị thiếu như dữ liệu thật
    y = (np.nan_to_num(X[:, 0]) > 1.5).astype(int)
    models = [
        compare.fit_xgboost(cfg, X[:400], y[:400], X[400:], y[400:]),
        compare.fit_random_forest(cfg, X[:400], y[:400]),
        compare.fit_isolation_forest(cfg, X[:400]),
        compare.fit_autoencoder(cfg, X[:400], y[:400]),
    ]
    assert {m.kind for m in models} == {"supervised", "unsupervised"}
    for m in models:
        s = m.score(X[400:])
        assert s.shape == (200,) and np.isfinite(s).all(), m.name


# --------------------------------------------------------------- vòng phản hồi
def _write_logs(tmp_path, decisions, fraud_ids, version="v1"):
    pred, fb = tmp_path / "pred.jsonl", tmp_path / "fb.jsonl"
    with open(pred, "w") as f:
        for i, d in enumerate(decisions):
            f.write(
                json.dumps(
                    {
                        "logged_at": "2026-01-01T00:00:00+00:00",
                        "model_version": version,
                        "decision": d,
                        "fraud_probability": 0.5,
                        "features": {},
                        "request": {
                            "transaction_id": f"T{i}",
                            "user_id": 1,
                            "merchant_id": 2,
                            "amount": 10.0,
                            "channel": "pos",
                            "merchant_category": "grocery",
                            "latitude": 21.0,
                            "longitude": 105.0,
                            "timestamp": f"2026-01-01T00:{i:02d}:00+00:00",
                        },
                    }
                )
                + "\n"
            )
    with open(fb, "w") as f:
        for tid in fraud_ids:
            f.write(json.dumps({"transaction_id": tid, "is_fraud": True}) + "\n")
    return pred, fb


def test_ingest_labels_from_feedback(tmp_path):
    pred, fb = _write_logs(tmp_path, ["APPROVE", "REVIEW", "DECLINE"], ["T1"])
    df = logged_transactions(pred, fb)
    assert list(df["is_fraud"]) == [0, 1, 0]  # không có phản hồi => coi là hợp lệ
    assert str(df["event_timestamp"].dtype).startswith("datetime64")


def test_live_performance(tmp_path):
    # T0 gian lận bị bỏ lọt, T1 gian lận bị bắt, T2 hợp lệ bị gắn cờ nhầm, T3 hợp lệ
    pred, fb = _write_logs(tmp_path, ["APPROVE", "REVIEW", "DECLINE", "APPROVE"], ["T0", "T1"])
    perf = live_performance(pred, fb, "v1")
    assert perf["tpr"] == 0.5 and perf["fpr"] == 0.5 and perf["n_fraud_labeled"] == 2
    assert live_performance(pred, fb, "other")["n_predictions"] == 0


# --------------------------------------------------------------- chính sách retrain
CFG = {
    "monitoring": {
        "psi_alert": 0.25,
        "retrain": {
            "min_alert_features": 3,
            "score_psi_alert": True,
            "min_labeled": 30,
            "min_recall": 0.6,
            "max_fpr": 0.01,
            "cooldown_minutes": 60,
        },
    }
}
NOW = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
HEALTHY = {"n_fraud_labeled": 50, "tpr": 0.9, "fpr": 0.002}


def test_no_retrain_when_healthy():
    d = decide({"alerts": {"a": 0.3}, "score_psi": 0.05}, HEALTHY, {}, CFG, NOW)
    assert d["retrain"] is False and d["reasons"] == []


@pytest.mark.parametrize(
    "drift,perf",
    [
        ({"alerts": {"a": 1, "b": 1, "c": 1}, "score_psi": 0.0}, HEALTHY),  # data drift
        ({"alerts": {}, "score_psi": 0.4}, HEALTHY),  # prediction drift
        ({"alerts": {}, "score_psi": 0.0}, {**HEALTHY, "tpr": 0.3}),  # recall giảm
        ({"alerts": {}, "score_psi": 0.0}, {**HEALTHY, "fpr": 0.05}),  # báo nhầm tăng
    ],
)
def test_retrain_triggers(drift, perf):
    assert decide(drift, perf, {}, CFG, NOW)["retrain"] is True


def test_too_few_labels_does_not_trigger_on_performance():
    perf = {"n_fraud_labeled": 5, "tpr": 0.0, "fpr": 0.5}
    assert decide({"alerts": {}, "score_psi": 0.0}, perf, {}, CFG, NOW)["retrain"] is False


def test_cooldown_blocks_retrain():
    drift = {"alerts": {}, "score_psi": 0.9}
    recent = {"last_retrain_at": (NOW - timedelta(minutes=10)).isoformat()}
    old = {"last_retrain_at": (NOW - timedelta(hours=3)).isoformat()}
    assert decide(drift, HEALTHY, recent, CFG, NOW) | {"retrain": False} == decide(
        drift, HEALTHY, recent, CFG, NOW
    )
    assert decide(drift, HEALTHY, recent, CFG, NOW)["in_cooldown"] is True
    assert decide(drift, HEALTHY, old, CFG, NOW)["retrain"] is True


def test_ingest_is_idempotent(tmp_path, monkeypatch):
    from fraud_detection.data import ingest as ingest_mod

    raw = tmp_path / "raw.parquet"
    pd.DataFrame(
        {
            "transaction_id": ["OLD"],
            "event_timestamp": pd.to_datetime(["2025-12-31"], utc=True),
            "user_id": [1],
            "merchant_id": [2],
            "merchant_category": ["gas"],
            "channel": ["pos"],
            "amount": [5.0],
            "latitude": [21.0],
            "longitude": [105.0],
            "is_fraud": [0],
        }
    ).to_parquet(raw)
    pred, fb = _write_logs(tmp_path, ["APPROVE", "REVIEW"], ["T1"])

    class Cfg(dict):
        def path(self, key):
            return {"prediction_log": pred, "feedback_log": fb, "raw_data": raw}[key]

    assert ingest_mod.ingest(Cfg()) == 2
    assert ingest_mod.ingest(Cfg()) == 2
    out = pd.read_parquet(raw)
    assert len(out) == 3 and out.set_index("transaction_id").loc["T1", "is_fraud"] == 1


# --------------------------------------------------------------- chia cửa sổ dữ liệu mới
def test_new_window_split_by_customer_group(rng):
    from types import SimpleNamespace

    from fraud_detection.training.train import split_new_window, time_split

    n = 4000
    df = pd.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(n)],
            "event_timestamp": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
            "user_id": rng.integers(1, 300, n),
            "is_fraud": 0,
        }
    )
    trained_until = df["event_timestamp"].iloc[3600]
    df.loc[3601:, "is_fraud"] = (rng.random(n - 3601) < 0.3).astype(int)  # kiểu gian lận mới
    registry = SimpleNamespace(
        production_version=lambda: "v1",
        load=lambda v=None: SimpleNamespace(metadata={"trained_until": str(trained_until)}),
    )
    tr, va, te = time_split(df, 0.15, 0.15)
    tr2, va2, te2, info = split_new_window(df, tr, va, te, registry, min_positives=20)

    assert info["applied"] and info["n_learn_fraud"] > 0
    new = df[df.event_timestamp > trained_until]
    learn_users = set(new[new.transaction_id.isin(tr2.transaction_id)].user_id)
    holdout_users = set(new[new.transaction_id.isin(info["holdout_ids"])].user_id)
    assert learn_users and holdout_users and not (learn_users & holdout_users)  # không rò rỉ
    assert info["holdout_ids"] <= set(te2.transaction_id)
    assert len(tr2) + len(va2) + len(te2) == n  # không mất / trùng dòng


def test_new_window_not_applied_without_champion():
    from types import SimpleNamespace

    from fraud_detection.training.train import split_new_window

    df = pd.DataFrame({"transaction_id": ["a"], "is_fraud": [0]})
    registry = SimpleNamespace(production_version=lambda: None)
    assert split_new_window(df, df, df, df, registry, 20)[3]["applied"] is False
