import numpy as np
import pandas as pd

from fraud_detection.features.build import build_merchant_stats, build_user_stats
from fraud_detection.features.transform import MODEL_FEATURES, build_model_frame


def test_model_frame_columns_and_dtype(small_transactions):
    X = build_model_frame(small_transactions)
    assert list(X.columns) == MODEL_FEATURES
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))
    assert all(dt == np.float32 for dt in X.dtypes)


def test_unknown_user_gives_nan_not_crash():
    df = pd.DataFrame(
        [
            {
                "event_timestamp": pd.Timestamp("2026-01-01 03:00", tz="UTC"),
                "amount": 100.0,
                "channel": "online",
                "merchant_category": "electronics",
                "latitude": 1.0,
                "longitude": 1.0,
                "home_latitude": None,
                "home_longitude": None,
                "credit_limit": None,
            }
        ]
    )
    X = build_model_frame(df)
    assert X.loc[0, "is_night"] == 1
    assert X.loc[0, "is_high_risk_category"] == 1
    assert np.isnan(X.loc[0, "distance_from_home_km"])
    assert np.isnan(X.loc[0, "user_txn_count_7d"])


def test_user_stats_snapshots_have_no_future_leakage(small_transactions):
    stats = build_user_stats(small_transactions, np.array([1, 2]))
    for snap_ts, snap in stats.groupby("event_timestamp"):
        for row in snap.itertuples(index=False):
            past = small_transactions[
                (small_transactions.user_id == row.user_id)
                & (small_transactions.event_timestamp < snap_ts)
                & (small_transactions.event_timestamp >= snap_ts - pd.Timedelta(days=30))
            ]
            assert row.user_txn_count_30d == len(past)


def test_merchant_fraud_rate_respects_label_delay(small_transactions):
    # Nhãn gian lận (T4, T5) mới xảy ra -> với delay 7 ngày chưa được nhìn thấy
    stats = build_merchant_stats(small_transactions, np.array([10, 11, 12]), label_delay_days=7)
    assert (stats["merchant_fraud_rate_30d"] == 0).all()


def test_online_vector_matches_batch_frame(small_transactions):
    """Chống skew: đường serving (dict, numpy) == đường training (DataFrame) cho từng dòng."""
    from fraud_detection.features.transform import build_feature_vector

    df = small_transactions.assign(
        home_latitude=21.0,
        home_longitude=105.8,
        credit_limit=[3000.0, None, 2000.0, 1000.0, 5000.0, 2500.0],
        account_created_unix=1.6e9,
        user_amount_mean_7d=[40.0, np.nan, 10.0, 20.0, 30.0, 50.0],
        user_amount_std_7d=[5.0, 1.0, np.nan, 2.0, 3.0, 4.0],
        user_txn_count_1h=[0, 1, 2, 3, 4, 5],
    )
    batch = build_model_frame(df).to_numpy()
    for i, row in enumerate(df.to_dict("records")):
        row["ts"] = row["event_timestamp"].timestamp()
        np.testing.assert_allclose(build_feature_vector(row)[0], batch[i], rtol=1e-6)
