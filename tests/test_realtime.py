import fakeredis
import numpy as np
import pytest

from fraud_detection.features.realtime import (
    REALTIME_FEATURES,
    Event,
    VelocityStore,
    compute_velocity_features,
    compute_velocity_offline,
    haversine_km,
)


def test_haversine_known_distance():
    # Hà Nội -> TP.HCM ~ 1140 km
    assert haversine_km(21.0285, 105.8542, 10.7769, 106.7009) == pytest.approx(1140, rel=0.02)


def test_velocity_excludes_current_and_old_events():
    ts = 100_000.0
    history = [
        Event(ts - 90_000, 999, 1, 0, 0),  # ngoài cửa sổ 24h
        Event(ts - 7200, 10, 1, 0, 0),  # trong 24h, ngoài 1h
        Event(ts - 600, 20, 2, 0, 0),  # trong 1h
        Event(ts, 50, 3, 0, 0),  # chính thời điểm hiện tại -> loại
    ]
    f = compute_velocity_features(history, ts, 0, 0)
    assert f["user_txn_count_1h"] == 1
    assert f["user_amount_sum_1h"] == 20
    assert f["user_txn_count_24h"] == 2
    assert f["user_amount_sum_24h"] == 30
    assert f["user_distinct_merchants_24h"] == 2
    assert f["seconds_since_last_txn"] == 600


def test_no_history_defaults():
    f = compute_velocity_features([], 1000.0, 10, 10)
    assert f["user_txn_count_24h"] == 0
    assert f["seconds_since_last_txn"] == 86_400
    assert f["km_from_last_txn"] == 0


def test_impossible_travel_speed(small_transactions):
    out = compute_velocity_offline(small_transactions)
    t4 = small_transactions.index[small_transactions.transaction_id == "T4"][0]
    # ~2000 km trong 40 phút
    assert out.loc[t4, "speed_kmh_from_last_txn"] > 1000


def test_offline_matches_redis_serving_path(small_transactions):
    """Chống training/serving skew: replay offline == tính qua Redis từng giao dịch."""
    offline = compute_velocity_offline(small_transactions)
    store = VelocityStore(fakeredis.FakeRedis())
    online = []
    for row in small_transactions.itertuples(index=False):
        feats = store.get_and_record(
            row.user_id,
            row.transaction_id,
            row.event_timestamp.timestamp(),
            row.amount,
            row.merchant_id,
            row.latitude,
            row.longitude,
        )
        online.append([feats[k] for k in REALTIME_FEATURES])
    np.testing.assert_allclose(offline[REALTIME_FEATURES].to_numpy(), np.array(online), rtol=1e-6)


def test_backfill_then_score(small_transactions):
    client = fakeredis.FakeRedis()
    store = VelocityStore(client)
    history = small_transactions[small_transactions.transaction_id != "T5"]
    assert store.backfill(history) == len(
        history[history.event_timestamp > history.event_timestamp.max() - np.timedelta64(1, "D")]
    )
    t5 = small_transactions[small_transactions.transaction_id == "T5"].iloc[0]
    feats = store.get_and_record(1, "T5", t5.event_timestamp.timestamp(), 700.0, 12, 1.35, 103.8)
    assert feats["user_txn_count_1h"] == 2  # T3 (50 phút trước) và T4 (10 phút trước)
