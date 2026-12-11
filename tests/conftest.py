import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture
def small_transactions() -> pd.DataFrame:
    """Bộ giao dịch nhỏ, xác định được, gồm 2 user và 1 cụm burst."""
    base = pd.Timestamp("2026-01-10 12:00", tz="UTC")
    rows = [
        # user 1: giao dịch đều đặn
        ("T1", base - pd.Timedelta(hours=30), 1, 10, 20.0, 21.0, 105.8),
        ("T2", base - pd.Timedelta(hours=5), 1, 11, 30.0, 21.0, 105.8),
        ("T3", base - pd.Timedelta(minutes=50), 1, 10, 25.0, 21.0, 105.8),
        ("T4", base - pd.Timedelta(minutes=10), 1, 12, 500.0, 1.35, 103.8),  # nhảy sang Singapore
        ("T5", base, 1, 12, 700.0, 1.35, 103.8),
        # user 2: một giao dịch duy nhất
        ("T6", base - pd.Timedelta(hours=2), 2, 10, 15.0, 10.8, 106.7),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "transaction_id",
            "event_timestamp",
            "user_id",
            "merchant_id",
            "amount",
            "latitude",
            "longitude",
        ],
    )
    df["channel"] = "pos"
    df["merchant_category"] = "grocery"
    df["is_fraud"] = [0, 0, 0, 1, 1, 0]
    return df.sort_values("event_timestamp").reset_index(drop=True)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
