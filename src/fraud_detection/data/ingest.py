"""Nạp giao dịch production (log dự đoán) + nhãn phản hồi vào dữ liệu huấn luyện.

Đây là "vòng phản hồi" của MLOps: dữ liệu mới nhất từ production quay lại pipeline retrain.
Kết quả ghi vào `paths.production_data` (parquet, cùng schema với creditcard.csv) và được nối
vào sau bộ gốc khi train (`dataset.load_training_data`).

Quy ước gán nhãn (giống thực tế ngân hàng): giao dịch có phản hồi dùng nhãn phản hồi;
giao dịch không có chargeback/khiếu nại được coi là hợp lệ (Class = 0).
Chạy lại nhiều lần an toàn (idempotent): giao dịch đã có giữ nguyên vị trí, chỉ cập nhật nhãn;
giao dịch mới nối vào cuối theo thứ tự thời gian.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from fraud_detection.config import load_config
from fraud_detection.data.dataset import COLUMNS, PCA_COLUMNS

log = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSON Lines thành danh sách dict (file chưa có thì trả về rỗng)."""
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
    """Dựng bảng giao dịch production từ log dự đoán, gán nhãn theo phản hồi."""
    labels = load_feedback(feedback_log)
    rows = []
    for r in _read_jsonl(prediction_log):
        req = r["request"]
        rows.append(
            {
                "transaction_id": req["transaction_id"],
                # Time thực tế dùng lúc chấm điểm (request.Time hoặc giờ server)
                "Time": float(r.get("time", req.get("Time") or 0.0)),
                **{c: float(req[c]) for c in PCA_COLUMNS},
                "Amount": float(req["Amount"]),
                "Class": int(labels.get(req["transaction_id"], False)),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.drop_duplicates("transaction_id", keep="first").reset_index(drop=True)


def ingest(cfg=None) -> int:
    """Gộp giao dịch production mới và nhãn vào file production_data; trả về số dòng."""
    cfg = cfg if cfg is not None else load_config()
    new = logged_transactions(cfg.path("prediction_log"), cfg.path("feedback_log"))
    if new.empty:
        log.info("Không có giao dịch production mới để nạp")
        return 0
    out_path = cfg.path("production_data")
    if out_path.exists():
        old = pd.read_parquet(out_path)
        labels = new.set_index("transaction_id")["Class"]
        known = old["transaction_id"].isin(labels.index)
        old.loc[known, "Class"] = old.loc[known, "transaction_id"].map(labels).to_numpy()
        new = pd.concat([old, new[~new["transaction_id"].isin(old["transaction_id"])]])
    new = new.reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(out_path, index=False)
    log.info(
        "Dữ liệu production: %d giao dịch (%d gian lận theo phản hồi) -> %s",
        len(new),
        int(new["Class"].sum()),
        out_path,
    )
    return len(new)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest()
