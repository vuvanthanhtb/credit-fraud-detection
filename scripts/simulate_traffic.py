"""Bắn giao dịch giả lập vào API để demo end-to-end và sinh log cho drift monitoring.

python scripts/simulate_traffic.py --n 300          # traffic bình thường + vài vụ gian lận
python scripts/simulate_traffic.py --n 500 --drift            # dịch chuyển phân phối để thử drift
"""

from __future__ import annotations

import argparse
import collections
import sys
import uuid
from datetime import timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import load_config  # noqa: E402

CATEGORY_MULT = {
    "grocery": 1.0,
    "gas": 0.8,
    "restaurant": 0.9,
    "online_retail": 1.5,
    "electronics": 4.0,
    "travel": 5.0,
    "entertainment": 1.0,
    "health": 1.2,
    "jewelry": 6.0,
    "atm_withdrawal": 2.5,
}


def channel_for(cat: str, rng) -> str:
    if cat == "atm_withdrawal":
        return "atm"
    if cat == "online_retail":
        return "online"
    return "online" if rng.random() < 0.1 else "pos"


def simulate(
    url: str = "http://localhost:8000",
    n: int = 300,
    fraud_bursts: int = 3,
    card_testing: int = 0,
    feedback: bool = True,
    drift: bool = False,
    seed: int = 7,
    verbose: bool = True,
) -> dict:
    """Gửi traffic mô phỏng; trả về thống kê theo loại giao dịch (legit / fraud / card_testing)."""
    cfg = load_config()
    rng = np.random.default_rng(seed)
    users = pd.read_parquet(cfg.path("users"))
    merchants = pd.read_parquet(cfg.path("merchants"))
    requests: list[tuple[str, dict]] = []

    # Giao dịch hợp lệ: PHÁT LẠI traffic thật của đúng 1 tuần trước, dịch +7 ngày.
    # Giữ nguyên giờ trong ngày, thứ trong tuần, mật độ giao dịch, hành vi từng user -> traffic
    # "bình thường" thực sự, nối tiếp liền mạch lịch sử velocity đã backfill vào Redis.
    tx = pd.read_parquet(cfg.path("raw_data"))
    last_ts = tx.event_timestamp.max()
    week = pd.Timedelta(days=7)
    replay = tx[(tx.is_fraud == 0) & (tx.event_timestamp > last_ts - week)].head(n)
    span_end = replay.event_timestamp.max() + week
    # Nạn nhân gian lận: khách hàng KHÔNG có giao dịch hợp lệ trong cửa sổ replay (thực tế thẻ
    # bị khoá sau khi phát hiện chiếm đoạt, nên không có giao dịch hợp lệ xen kẽ sau đó).
    victims = users[~users.user_id.isin(replay.user_id)]
    for t in replay.itertuples(index=False):
        amount = t.amount * (3 if drift else 1)
        ts = t.event_timestamp + week
        requests.append(
            (
                "legit",
                {
                    "transaction_id": f"SIM-{uuid.uuid4().hex[:12]}",
                    "user_id": int(t.user_id),
                    "merchant_id": int(t.merchant_id),
                    "amount": round(float(amount), 2),
                    "channel": t.channel,
                    "merchant_category": t.merchant_category,
                    "latitude": float(t.latitude),
                    "longitude": float(t.longitude),
                    "timestamp": ts.isoformat(),
                },
            )
        )

    # Card takeover: nhiều giao dịch lớn liên tiếp, ở nước ngoài, ngành hàng rủi ro
    for _ in range(fraud_bursts):
        u = victims.iloc[rng.integers(len(victims))]
        t = last_ts + (span_end - last_ts) * float(rng.uniform(0, 1))
        for _ in range(int(rng.integers(3, 7))):
            t = t + timedelta(minutes=float(rng.exponential(5)))
            cat = str(rng.choice(["electronics", "jewelry", "online_retail", "atm_withdrawal"]))
            pool = merchants[merchants.merchant_category == cat]
            m = pool.iloc[rng.integers(len(pool))]
            requests.append(
                (
                    "fraud",
                    {
                        "transaction_id": f"SIM-F-{uuid.uuid4().hex[:10]}",
                        "user_id": int(u.user_id),
                        "merchant_id": int(m.merchant_id),
                        "amount": round(
                            float(u.spend_mean * CATEGORY_MULT[cat] * rng.lognormal(1.2, 0.5)), 2
                        ),
                        "channel": channel_for(cat, rng),
                        "merchant_category": cat,
                        "latitude": 1.3521 + float(rng.normal(0, 0.05)),
                        "longitude": 103.8198 + float(rng.normal(0, 0.05)),
                        "timestamp": t.isoformat(),
                    },
                )
            )

    # Kiểu gian lận MỚI chưa có trong dữ liệu huấn luyện: kẻ gian "thử thẻ" bằng nhiều
    # giao dịch nhỏ, online, vị trí gần nhà nạn nhân (IP proxy) -> model cũ dễ bỏ lọt.
    for _ in range(card_testing):
        u = victims.iloc[rng.integers(len(victims))]
        t = last_ts + (span_end - last_ts) * float(rng.uniform(0, 1))
        pool = merchants[merchants.merchant_category.isin(["online_retail", "entertainment"])]
        for _ in range(int(rng.integers(5, 10))):
            t = t + timedelta(seconds=float(rng.exponential(40)))
            m = pool.iloc[rng.integers(len(pool))]
            requests.append(
                (
                    "card_testing",
                    {
                        "transaction_id": f"SIM-CT-{uuid.uuid4().hex[:10]}",
                        "user_id": int(u.user_id),
                        "merchant_id": int(m.merchant_id),
                        "amount": round(float(rng.uniform(1, 6)), 2),
                        "channel": "online",
                        "merchant_category": m.merchant_category,
                        "latitude": float(u.home_latitude + rng.normal(0, 0.02)),
                        "longitude": float(u.home_longitude + rng.normal(0, 0.02)),
                        "timestamp": t.isoformat(),
                    },
                )
            )

    # Gửi theo thứ tự thời gian để velocity store phản ánh đúng thực tế
    requests.sort(key=lambda r: r[1]["timestamp"])
    stats = collections.Counter()
    latencies = []
    with httpx.Client(base_url=url, timeout=10) as client:
        for kind, body in requests:
            r = client.post("/v1/predict", json=body)
            r.raise_for_status()
            out = r.json()
            stats[(kind, out["decision"])] += 1
            if kind != "legit" and feedback:
                # Nhãn thật (chargeback / xác minh) quay về hệ thống -> giám sát TPR thực tế
                client.post(
                    "/v1/feedback",
                    json={"transaction_id": body["transaction_id"], "is_fraud": True},
                ).raise_for_status()
            latencies.append(out["latency_ms"])
            if kind != "legit" and verbose:
                print(
                    f"[{kind}] user={body['user_id']:>5} amount={body['amount']:>9.2f} "
                    f"p={out['fraud_probability']:.3f} -> {out['decision']:<8} "
                    f"reasons={[x['feature'] for x in out['reasons']]}"
                )

    summary: dict = {
        "latency_ms_p50": float(np.percentile(latencies, 50)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
    }
    for kind in ("legit", "fraud", "card_testing"):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--fraud-bursts", type=int, default=3)
    ap.add_argument(
        "--card-testing",
        type=int,
        default=0,
        help="số vụ gian lận KIỂU MỚI (card testing: chuỗi giao dịch nhỏ, online, gần nhà) "
        "— dùng để mô phỏng model/concept drift",
    )
    ap.add_argument("--no-feedback", action="store_true", help="không gửi nhãn qua /v1/feedback")
    ap.add_argument("--drift", action="store_true", help="tăng số tiền x3 (mô phỏng data drift)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = simulate(
        args.url,
        args.n,
        args.fraud_bursts,
        args.card_testing,
        not args.no_feedback,
        args.drift,
        args.seed,
    )
    print("\nKết quả theo loại giao dịch:")
    for kind in ("legit", "fraud", "card_testing"):
        if kind in out:
            o = out[kind]
            print(f"  {kind:<13} n={o['n']:<5} gắn cờ={o['flagged_ratio']:6.1%}  {o['decisions']}")
    print(f"Latency ms: p50={out['latency_ms_p50']:.1f} p95={out['latency_ms_p95']:.1f}")


if __name__ == "__main__":
    main()
