"""Nạp bộ dữ liệu giao dịch thẻ tín dụng được cấp: creditcard.csv (paths.dataset).

284.807 giao dịch thẻ của chủ thẻ châu Âu trong 2 ngày (9/2013), 492 gian lận (0,172%).
Cột: Time (giây kể từ giao dịch đầu tiên), V1..V28 (thành phần PCA, đã ẩn danh),
Amount (EUR), Class (1 = gian lận).

Dữ liệu huấn luyện = bộ gốc (sắp theo Time) + giao dịch production đã có nhãn phản hồi
(`data/ingest.py`) nối vào cuối, nên thứ tự dòng chính là thứ tự thời gian.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *PCA_COLUMNS, "Amount", "Class"]
# Cột của một dòng dữ liệu huấn luyện (bộ gốc lẫn production)
COLUMNS = ["transaction_id", *RAW_COLUMNS]


def load_creditcard(path: Path) -> pd.DataFrame:
    """Đọc creditcard.csv: kiểm tra schema, bỏ dòng trùng, sắp theo Time, gán transaction_id."""
    df = pd.read_csv(path)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} thiếu cột {sorted(missing)}: sai schema creditcard.csv")
    n = len(df)
    # Bộ gốc có ~1.081 dòng trùng hoàn toàn: bỏ để không rò rỉ giữa train/test.
    # transaction_id theo số dòng trong file gốc -> ổn định giữa các lần chạy.
    df = df[RAW_COLUMNS].drop_duplicates()
    df.insert(0, "transaction_id", [f"CC-{i:06d}" for i in df.index])
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    df["Class"] = df["Class"].astype(int)
    if n != len(df):
        log.info("Bỏ %d dòng trùng lặp", n - len(df))
    return df


def load_base(cfg) -> pd.DataFrame:
    """Đọc bộ dữ liệu gốc creditcard.csv theo đường dẫn trong cấu hình."""
    path = cfg.path("dataset")
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy dữ liệu {path}: đặt file creditcard.csv được cấp vào đây"
        )
    return load_creditcard(path)


def load_training_data(cfg) -> pd.DataFrame:
    """Bộ gốc + giao dịch production đã gán nhãn (nếu có), theo thứ tự thời gian."""
    base = load_base(cfg)
    prod_path = cfg.path("production_data")
    if not prod_path.exists():
        return base
    prod = pd.read_parquet(prod_path)
    log.info("Thêm %d giao dịch production (%d gian lận)", len(prod), int(prod["Class"].sum()))
    return pd.concat([base, prod[COLUMNS]], ignore_index=True)
