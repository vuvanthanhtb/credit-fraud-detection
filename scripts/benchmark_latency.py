"""Benchmark độ trễ API /v1/predict qua HTTP thật (yêu cầu: < 50 ms).

  python scripts/benchmark_latency.py --n 1000 --concurrency 1
  python scripts/benchmark_latency.py --n 2000 --concurrency 8

Ghi kết quả ra reports/latency/benchmark_c<concurrency>.json; exit 1 nếu p99 >= ngưỡng (--slo-ms).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import load_config  # noqa: E402
from fraud_detection.data.dataset import PCA_COLUMNS, load_base  # noqa: E402


def main() -> int:
    """Gửi request thật tới /v1/predict, đo độ trễ và ghi kết quả benchmark ra JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--slo-ms", type=float, default=50.0)
    ap.add_argument("--server-workers", type=int, default=1, help="số worker API (ghi vào báo cáo)")
    args = ap.parse_args()

    cfg = load_config()
    tx = load_base(cfg).sample(args.n + 50, random_state=1)
    bodies = [
        {
            "transaction_id": f"BENCH-{uuid.uuid4().hex[:12]}",
            "Time": float(r.Time),
            **{c: float(getattr(r, c)) for c in PCA_COLUMNS},
            "Amount": float(r.Amount),
        }
        for r in tx.itertuples(index=False)
    ]
    client = httpx.Client(base_url=args.url, timeout=10, limits=httpx.Limits(max_connections=64))
    for b in bodies[:50]:  # warm-up
        client.post("/v1/predict", json=b).raise_for_status()

    def call(body):
        """Gửi một request và trả về (độ trễ phía client, độ trễ server báo về) theo ms."""
        t0 = time.perf_counter()
        r = client.post("/v1/predict", json=body)
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000, r.json()["latency_ms"]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(call, bodies[50:]))
    wall = time.perf_counter() - t0
    client_ms = np.array([r[0] for r in results])
    server_ms = np.array([r[1] for r in results])

    def pct(a):
        """Tính các phân vị p50/p95/p99 và giá trị lớn nhất của mảng độ trễ."""
        return {f"p{q}": round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)} | {
            "max": round(float(a.max()), 2)
        }

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "n_requests": args.n,
        "concurrency": args.concurrency,
        "throughput_rps": round(args.n / wall, 1),
        "client_roundtrip_ms": pct(client_ms),
        "server_processing_ms": pct(server_ms),
        "server_workers": args.server_workers,
        "slo_ms": args.slo_ms,
        "p50_ms": round(float(np.percentile(client_ms, 50)), 2),
        "slo_met": bool(np.percentile(client_ms, 99) < args.slo_ms),
    }
    out = cfg.path("reports") / "latency" / f"benchmark_c{args.concurrency}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["slo_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
