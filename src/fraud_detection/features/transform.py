"""Biến đổi feature dùng chung cho training và serving (một nguồn sự thật duy nhất).

Đầu vào: DataFrame chứa
  * các trường thô của giao dịch (request): event_timestamp, amount, channel,
    merchant_category, latitude, longitude
  * feature batch lấy từ Feast (BATCH_FEATURES)
  * feature thời gian thực từ Redis (REALTIME_FEATURES)
Đầu ra: ma trận MODEL_FEATURES theo thứ tự cố định (được lưu kèm model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.features.realtime import REALTIME_FEATURES, haversine_km

CATEGORIES = [
    "grocery",
    "gas",
    "restaurant",
    "online_retail",
    "electronics",
    "travel",
    "entertainment",
    "health",
    "jewelry",
    "atm_withdrawal",
]
CATEGORY_CODES = {c: i for i, c in enumerate(CATEGORIES)}
HIGH_RISK_CATEGORIES = {"electronics", "jewelry", "online_retail", "atm_withdrawal", "travel"}
CHANNELS = ["pos", "online", "atm"]
CHANNEL_CODES = {c: i for i, c in enumerate(CHANNELS)}

# Tên feature trong Feast (view:feature) — phải khớp với feature_repo/definitions.py
USER_PROFILE_FEATURES = ["home_latitude", "home_longitude", "credit_limit", "account_created_unix"]
USER_STATS_FEATURES = [
    "user_txn_count_7d",
    "user_amount_mean_7d",
    "user_amount_std_7d",
    "user_txn_count_30d",
    "user_amount_mean_30d",
    "user_amount_max_30d",
    "user_distinct_merchants_30d",
    "user_online_ratio_30d",
    "user_night_ratio_30d",
]
MERCHANT_STATS_FEATURES = [
    "merchant_txn_count_7d",
    "merchant_amount_mean_30d",
    "merchant_fraud_rate_30d",
]
BATCH_FEATURES = USER_PROFILE_FEATURES + USER_STATS_FEATURES + MERCHANT_STATS_FEATURES

REQUEST_FEATURES = [
    "amount",
    "log_amount",
    "hour",
    "day_of_week",
    "is_night",
    "channel_code",
    "category_code",
    "is_high_risk_category",
    "distance_from_home_km",
    "account_age_days",
    "amount_to_mean_7d",
    "amount_zscore_7d",
    "amount_to_max_30d",
    "amount_to_credit_limit",
]

MODEL_FEATURES = (
    REQUEST_FEATURES
    + USER_STATS_FEATURES
    + ["credit_limit"]
    + MERCHANT_STATS_FEATURES
    + REALTIME_FEATURES
)


_PASSTHROUGH = USER_STATS_FEATURES + ["credit_limit"] + MERCHANT_STATS_FEATURES + REALTIME_FEATURES
_NUMERIC_INPUTS = ["amount", "latitude", "longitude", *USER_PROFILE_FEATURES, *_PASSTHROUGH]


def _as_float(values) -> np.ndarray:
    """Chuyển về float64; None / giá trị không phải số -> NaN."""
    arr = np.asarray(values, dtype=object)
    out = np.full(arr.shape, np.nan, dtype="float64")
    for i, v in enumerate(arr):
        if v is not None:
            try:
                out[i] = float(v)
            except (TypeError, ValueError):
                pass
    return out


def compute_features(cols: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Lõi biến đổi (numpy thuần) — nguồn sự thật duy nhất cho cả training lẫn serving.

    cols: tên cột -> mảng float64 độ dài n; "ts" là unix seconds; "channel",
    "merchant_category" là mảng chuỗi. Cột thiếu được coi là NaN.
    Trả về ma trận (n, len(MODEL_FEATURES)) float32 theo đúng thứ tự MODEL_FEATURES.
    """
    nan = np.full(n, np.nan)

    def c(name: str) -> np.ndarray:
        return cols.get(name, nan)

    ts = c("ts")
    amount = c("amount")
    hour = np.floor(ts / 3600.0) % 24
    channel = cols["channel"]
    category = cols["merchant_category"]
    mean7, std7 = c("user_amount_mean_7d"), c("user_amount_std_7d")
    f: dict[str, np.ndarray] = {
        "amount": amount,
        "log_amount": np.log1p(np.clip(amount, 0, None)),
        "hour": hour,
        # 1970-01-01 là thứ Năm (Monday=0 -> Thursday=3)
        "day_of_week": (np.floor(ts / 86400.0) + 3) % 7,
        "is_night": (hour < 6).astype("float64"),
        "channel_code": np.array([CHANNEL_CODES.get(x, np.nan) for x in channel], dtype="float64"),
        "category_code": np.array(
            [CATEGORY_CODES.get(x, np.nan) for x in category], dtype="float64"
        ),
        "is_high_risk_category": np.array(
            [x in HIGH_RISK_CATEGORIES for x in category], dtype="float64"
        ),
        "distance_from_home_km": haversine_km(
            c("home_latitude"), c("home_longitude"), c("latitude"), c("longitude")
        ),
        "account_age_days": (ts - c("account_created_unix")) / 86400.0,
        "amount_to_mean_7d": amount / (mean7 + 1.0),
        "amount_zscore_7d": (amount - mean7) / (np.nan_to_num(std7, nan=0.0) + 1.0),
        "amount_to_max_30d": amount / (c("user_amount_max_30d") + 1.0),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        f["amount_to_credit_limit"] = amount / c("credit_limit")
    for col in _PASSTHROUGH:
        f[col] = c(col)
    X = np.column_stack([np.broadcast_to(f[k], (n,)) for k in MODEL_FEATURES]).astype("float64")
    X[~np.isfinite(X)] = np.nan
    return X.astype("float32")


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Đường batch (training): DataFrame -> ma trận feature. Giá trị thiếu để NaN."""
    ts = pd.to_datetime(df["event_timestamp"], utc=True)
    cols: dict[str, np.ndarray] = {
        "ts": _ts_seconds(ts),
        "channel": df["channel"].to_numpy(),
        "merchant_category": df["merchant_category"].to_numpy(),
    }
    for col in _NUMERIC_INPUTS:
        if col in df:
            cols[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
    X = compute_features(cols, len(df))
    return pd.DataFrame(X, columns=MODEL_FEATURES, index=df.index)


def _ts_seconds(ts: pd.Series) -> np.ndarray:
    return (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def build_feature_vector(row: dict) -> np.ndarray:
    """Đường online (serving, 1 giao dịch): dict -> vector (1, F), không dùng pandas (~0.1ms)."""
    cols: dict[str, np.ndarray] = {
        "ts": np.array([float(row["ts"])]),
        "channel": np.array([row["channel"]], dtype=object),
        "merchant_category": np.array([row["merchant_category"]], dtype=object),
    }
    for col in _NUMERIC_INPUTS:
        if col in row:
            cols[col] = _as_float([row[col]])
    return compute_features(cols, 1)
