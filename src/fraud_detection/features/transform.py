"""Biến đổi feature dùng chung cho training và serving (một nguồn sự thật duy nhất).

Đầu vào: một giao dịch theo schema creditcard.csv (Time, V1..V28, Amount).
Đầu ra: ma trận MODEL_FEATURES theo thứ tự cố định (được lưu kèm model).

  * V1..V28      giữ nguyên (đã là thành phần PCA chuẩn hóa)
  * log_amount   log(1 + Amount): Amount lệch phải mạnh (max ~25k, median ~22)
  * hour_of_day  giờ trong ngày suy từ Time (giây), gian lận tập trung vào ban đêm
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.data.dataset import PCA_COLUMNS

MODEL_FEATURES = [*PCA_COLUMNS, "log_amount", "hour_of_day"]


def hour_of_day(time_seconds):
    """Đổi Time (giây) thành giờ trong ngày, trong khoảng [0, 24)."""
    return (np.asarray(time_seconds, dtype="float64") % 86400) / 3600.0


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Đường batch (training): DataFrame -> DataFrame MODEL_FEATURES (float32)."""
    out = df[PCA_COLUMNS].astype("float32").copy()
    out["log_amount"] = np.log1p(df["Amount"].clip(lower=0)).astype("float32")
    out["hour_of_day"] = hour_of_day(df["Time"]).astype("float32")
    return out[MODEL_FEATURES]


def build_feature_vector(row: dict) -> np.ndarray:
    """Đường online (serving): 1 giao dịch -> mảng (1, n_features). Numpy thuần, ~vài µs."""
    values = [float(row[c]) for c in PCA_COLUMNS]
    values.append(float(np.log1p(max(float(row["Amount"]), 0.0))))
    values.append(float(hour_of_day(row["Time"])))
    return np.asarray(values, dtype="float32").reshape(1, -1)
