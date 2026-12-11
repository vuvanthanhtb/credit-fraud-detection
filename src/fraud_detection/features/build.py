"""Feature pipeline (batch): tính feature tổng hợp theo snapshot hằng ngày và ghi ra
offline store (parquet) để Feast đọc.

Mỗi snapshot tại thời điểm D (00:00 UTC) chỉ dùng giao dịch trong [D - window, D),
nên Feast point-in-time join sẽ không bao giờ rò rỉ thông tin tương lai vào training.
Riêng tỉ lệ gian lận của merchant còn bị trễ thêm `label_delay_days` vì nhãn
(chargeback) chỉ biết sau một khoảng thời gian.

Chạy: python -m fraud_detection.features.build
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fraud_detection.config import load_config

log = logging.getLogger(__name__)

FRAUD_RATE_PRIOR_STRENGTH = 20.0  # làm mượt Bayes cho merchant ít giao dịch


def build_user_profile(users: pd.DataFrame) -> pd.DataFrame:
    created = pd.to_datetime(users["account_created"], utc=True)
    return pd.DataFrame(
        {
            "user_id": users["user_id"].astype("int64"),
            "home_latitude": users["home_latitude"].astype("float64"),
            "home_longitude": users["home_longitude"].astype("float64"),
            "credit_limit": users["credit_limit"].astype("float64"),
            "account_created_unix": (created.astype("int64") // 10**9).astype("float64"),
            "event_timestamp": created,
            "created_timestamp": created,
        }
    )


def _snapshot_dates(tx: pd.DataFrame) -> pd.DatetimeIndex:
    first = tx["event_timestamp"].min().normalize() + pd.Timedelta(days=1)
    last = tx["event_timestamp"].max().normalize() + pd.Timedelta(days=1)
    return pd.date_range(first, last, freq="D", tz="UTC")


def build_user_stats(tx: pd.DataFrame, user_ids: np.ndarray) -> pd.DataFrame:
    tx = tx.assign(
        is_online=(tx["channel"] == "online").astype(float),
        is_night=(tx["event_timestamp"].dt.hour < 6).astype(float),
    )
    frames = []
    for d in _snapshot_dates(tx):
        w30 = tx[(tx["event_timestamp"] >= d - pd.Timedelta(days=30)) & (tx["event_timestamp"] < d)]
        w7 = w30[w30["event_timestamp"] >= d - pd.Timedelta(days=7)]
        g7 = w7.groupby("user_id")["amount"].agg(
            user_txn_count_7d="count", user_amount_mean_7d="mean", user_amount_std_7d="std"
        )
        g30 = w30.groupby("user_id").agg(
            user_txn_count_30d=("amount", "count"),
            user_amount_mean_30d=("amount", "mean"),
            user_amount_max_30d=("amount", "max"),
            user_distinct_merchants_30d=("merchant_id", "nunique"),
            user_online_ratio_30d=("is_online", "mean"),
            user_night_ratio_30d=("is_night", "mean"),
        )
        snap = g7.join(g30, how="outer").reindex(user_ids)
        # Không có giao dịch => count = 0; các thống kê khác để NaN (không xác định)
        for c in ["user_txn_count_7d", "user_txn_count_30d", "user_distinct_merchants_30d"]:
            snap[c] = snap[c].fillna(0)
        snap.index.name = "user_id"
        snap = snap.reset_index()
        snap["event_timestamp"] = d
        frames.append(snap)
    out = pd.concat(frames, ignore_index=True)
    out["created_timestamp"] = out["event_timestamp"]
    out["user_id"] = out["user_id"].astype("int64")
    return out


def build_merchant_stats(
    tx: pd.DataFrame, merchant_ids: np.ndarray, label_delay_days: int
) -> pd.DataFrame:
    frames = []
    delay = pd.Timedelta(days=label_delay_days)
    for d in _snapshot_dates(tx):
        w30 = tx[(tx["event_timestamp"] >= d - pd.Timedelta(days=30)) & (tx["event_timestamp"] < d)]
        w7 = w30[w30["event_timestamp"] >= d - pd.Timedelta(days=7)]
        # Nhãn chỉ khả dụng cho giao dịch cũ hơn `label_delay_days`
        labeled = tx[
            (tx["event_timestamp"] >= d - delay - pd.Timedelta(days=30))
            & (tx["event_timestamp"] < d - delay)
        ]
        prior = labeled["is_fraud"].mean() if len(labeled) else 0.0
        lab = labeled.groupby("merchant_id")["is_fraud"].agg(["sum", "count"])
        fraud_rate = (lab["sum"] + prior * FRAUD_RATE_PRIOR_STRENGTH) / (
            lab["count"] + FRAUD_RATE_PRIOR_STRENGTH
        )
        snap = pd.DataFrame(index=pd.Index(merchant_ids, name="merchant_id"))
        snap["merchant_txn_count_7d"] = w7.groupby("merchant_id").size()
        snap["merchant_amount_mean_30d"] = w30.groupby("merchant_id")["amount"].mean()
        snap["merchant_fraud_rate_30d"] = fraud_rate
        snap["merchant_txn_count_7d"] = snap["merchant_txn_count_7d"].fillna(0)
        snap["merchant_fraud_rate_30d"] = snap["merchant_fraud_rate_30d"].fillna(prior)
        snap = snap.reset_index()
        snap["event_timestamp"] = d
        frames.append(snap)
    out = pd.concat(frames, ignore_index=True)
    out["created_timestamp"] = out["event_timestamp"]
    out["merchant_id"] = out["merchant_id"].astype("int64")
    return out


def main() -> None:
    cfg = load_config()
    tx = pd.read_parquet(cfg.path("raw_data"))
    users = pd.read_parquet(cfg.path("users"))
    merchants = pd.read_parquet(cfg.path("merchants"))
    out_dir = cfg.path("feature_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "user_profile": build_user_profile(users),
        "user_transaction_stats": build_user_stats(tx, users["user_id"].to_numpy()),
        "merchant_stats": build_merchant_stats(
            tx, merchants["merchant_id"].to_numpy(), cfg["features"]["label_delay_days"]
        ),
    }
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        log.info("Feature table %-24s %8d dòng -> %s", name, len(df), path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
