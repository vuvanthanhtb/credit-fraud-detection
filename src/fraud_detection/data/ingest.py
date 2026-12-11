"""Nạp giao dịch production (log dự đoán) + nhãn phản hồi vào kho dữ liệu huấn luyện.

Đây là "vòng phản hồi" của MLOps: dữ liệu mới nhất từ production quay lại pipeline retrain.

Quy ước gán nhãn (giống thực tế ngân hàng): giao dịch có phản hồi dùng nhãn phản hồi;
giao dịch không có chargeback/khiếu nại được coi là hợp lệ (is_fraud = 0).
Chạy lại nhiều lần an toàn (idempotent): ghi đè theo transaction_id với nhãn mới nhất.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from fraud_detection.config import load_config

log = logging.getLogger(__name__)

RAW_COLUMNS = [
    "transaction_id",
    "event_timestamp",
    "user_id",
    "merchant_id",
    "merchant_category",
    "channel",
    "amount",
    "latitude",
    "longitude",
    "is_fraud",
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_feedback(path: Path) -> dict[str, bool]:
    """transaction_id -> nhãn mới nhất."""
    labels: dict[str, bool] = {}
    for r in _read_jsonl(path):
        labels[r["transaction_id"]] = bool(r["is_fraud"])
    return labels


def logged_transactions(prediction_log: Path, feedback_log: Path) -> pd.DataFrame:
    labels = load_feedback(feedback_log)
    rows = []
    for r in _read_jsonl(prediction_log):
        req = r["request"]
        rows.append(
            {
                "transaction_id": req["transaction_id"],
                "event_timestamp": req.get("timestamp") or r["logged_at"],
                "user_id": int(req["user_id"]),
                "merchant_id": int(req["merchant_id"]),
                "merchant_category": req["merchant_category"],
                "channel": req["channel"],
                "amount": float(req["amount"]),
                "latitude": float(req["latitude"]),
                "longitude": float(req["longitude"]),
                "is_fraud": int(labels.get(req["transaction_id"], False)),
            }
        )
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    if not df.empty:
        df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True, format="ISO8601")
        df = df.drop_duplicates("transaction_id", keep="last")
    return df


def ingest(cfg=None) -> int:
    cfg = cfg if cfg is not None else load_config()
    new = logged_transactions(cfg.path("prediction_log"), cfg.path("feedback_log"))
    if new.empty:
        log.info("Không có giao dịch production mới để nạp")
        return 0
    raw_path = cfg.path("raw_data")
    raw = pd.read_parquet(raw_path)
    raw = raw[~raw["transaction_id"].isin(new["transaction_id"])]
    merged = pd.concat([raw, new.astype(raw.dtypes.to_dict())], ignore_index=True)
    merged = merged.sort_values("event_timestamp").reset_index(drop=True)
    merged.to_parquet(raw_path, index=False)
    log.info(
        "Nạp %d giao dịch production (%d gian lận theo phản hồi) -> %s (tổng %d)",
        len(new),
        int(new["is_fraud"].sum()),
        raw_path,
        len(merged),
    )
    return len(new)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest()
