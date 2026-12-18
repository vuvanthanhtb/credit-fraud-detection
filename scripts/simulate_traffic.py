"""Phát lại giao dịch THẬT từ creditcard.csv vào API để demo end-to-end và sinh log monitoring.

Lấy giao dịch trong phần test (15% cuối theo thời gian, model chưa được đánh giá trên đó lúc
chọn ngưỡng), giữ nguyên tỉ lệ gian lận tự nhiên và trộn thêm gian lận để có đủ nhãn.
Nhãn thật (cột Class) được gửi về qua /v1/feedback như chargeback.

python scripts/simulate_traffic.py --n 300                # traffic bình thường
python scripts/simulate_traffic.py --n 400 --drift        # dịch chuyển phân phối (data drift)
"""

from __future__ import annotations

import argparse
import collections
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import load_config  # noqa: E402
from fraud_detection.data.dataset import PCA_COLUMNS, load_base  # noqa: E402


def sample_transactions(cfg, n: int, n_fraud: int, seed: int) -> pd.DataFrame:
    """n giao dịch hợp lệ + n_fraud gian lận từ phần test, theo thứ tự thời gian."""
    df = load_base(cfg)
    test = df.iloc[int(len(df) * (1 - cfg["training"]["test_fraction"])) :]
    legit = test[test.Class == 0].sample(n, random_state=seed)
    fraud = test[test.Class == 1]
    fraud = fraud.sample(min(n_fraud, len(fraud)), random_state=seed)
    return pd.concat([legit, fraud]).sort_values("Time")


def to_body(row, drift: bool, rng) -> dict:
    """Chuyển một dòng dữ liệu thành body JSON của request, có thể thêm dịch chuyển (drift)."""
    body = {
        "transaction_id": f"SIM-{uuid.uuid4().hex[:12]}",
        "Time": float(row.Time),
        **{c: float(getattr(row, c)) for c in PCA_COLUMNS},
        "Amount": float(row.Amount),
    }
    if drift:
        # Data drift: số tiền tăng x3 và vài thành phần PCA lệch đi (hệ thống nguồn thay đổi)
        body["Amount"] = round(body["Amount"] * 3, 2)
        for c in ("V1", "V2", "V3", "V4"):
            body[c] += float(rng.normal(1.5, 0.3))
    return body


def simulate(
    url: str = "http://localhost:8000",
    n: int = 300,
    n_fraud: int = 20,
    feedback: bool = True,
    drift: bool = False,
    seed: int = 7,
    verbose: bool = True,
) -> dict:
    """Gửi traffic; trả về thống kê theo loại giao dịch (legit / fraud)."""
    cfg = load_config()
    rng = np.random.default_rng(seed)
    tx = sample_transactions(cfg, n, n_fraud, seed)
    stats = collections.Counter()
    latencies = []
    with httpx.Client(base_url=url, timeout=10) as client:
        for row in tx.itertuples(index=False):
            body = to_body(row, drift, rng)
            kind = "fraud" if row.Class == 1 else "legit"
            r = client.post("/v1/predict", json=body)
            r.raise_for_status()
            out = r.json()
            stats[(kind, out["decision"])] += 1
            latencies.append(out["latency_ms"])
            if kind == "fraud" and feedback:
                # Nhãn thật (chargeback / xác minh) quay về hệ thống -> giám sát TPR thực tế
                client.post(
                    "/v1/feedback",
                    json={"transaction_id": body["transaction_id"], "is_fraud": True},
                ).raise_for_status()
            if kind == "fraud" and verbose:
                print(
                    f"[fraud] amount={body['Amount']:>9.2f} p={out['fraud_probability']:.3f} "
                    f"-> {out['decision']:<8} reasons={[x['feature'] for x in out['reasons']]}"
                )

    summary: dict = {
        "latency_ms_p50": float(np.percentile(latencies, 50)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
    }
    for kind in ("legit", "fraud"):
        total = sum(v for (k, _), v in stats.items() if k == kind)
        if not total:
            continue
        flagged = sum(v for (k, d), v in stats.items() if k == kind and d != "APPROVE")
        summary[kind] = {
            "n": total,
            "decisions": {d: v for (k, d), v in stats.items() if k == kind},
            "flagged_ratio": flagged / total,
        }
    return summary


def main() -> None:
    """Đọc tham số dòng lệnh, phát traffic vào API và in thống kê kết quả."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=300, help="số giao dịch hợp lệ")
    ap.add_argument("--n-fraud", type=int, default=20, help="số giao dịch gian lận")
    ap.add_argument("--no-feedback", action="store_true", help="không gửi nhãn qua /v1/feedback")
    ap.add_argument("--drift", action="store_true", help="dịch chuyển phân phối (data drift)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = simulate(args.url, args.n, args.n_fraud, not args.no_feedback, args.drift, args.seed)
    print("\nKết quả theo loại giao dịch:")
    for kind in ("legit", "fraud"):
        if kind in out:
            o = out[kind]
            print(f"  {kind:<6} n={o['n']:<5} gắn cờ={o['flagged_ratio']:6.1%}  {o['decisions']}")
    print(f"Latency ms: p50={out['latency_ms_p50']:.1f} p95={out['latency_ms_p95']:.1f}")


if __name__ == "__main__":
    main()
