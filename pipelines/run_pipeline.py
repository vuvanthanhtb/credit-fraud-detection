"""Orchestrator cho pipeline MLOps end-to-end.

Các bước (chạy theo thứ tự, chọn bằng --steps):
  generate     sinh dữ liệu giao dịch tổng hợp            (data ingestion)
  features     tính feature batch -> offline store parquet (feature pipeline)
  apply        đăng ký định nghĩa feature vào Feast registry
  train        training + đánh giá + quality gate + registry + promote
  materialize  đẩy feature mới nhất lên online store Redis
  backfill     nạp lịch sử 24h gần nhất vào Redis velocity store
  drift        tính PSI drift từ log dự đoán (exit 2 nếu drift)
  ingest       nạp giao dịch production + nhãn phản hồi vào dữ liệu huấn luyện
  compare      so sánh RF / XGBoost / Isolation Forest / Autoencoder + báo cáo FPR/TPR
  monitor      drift + hiệu năng thực tế -> tự retrain nếu cần (có cooldown)

Ví dụ:
  python pipelines/run_pipeline.py                                    # toàn bộ lần đầu
  python pipelines/run_pipeline.py --steps ingest,features,apply,train,materialize  # retrain
  python pipelines/run_pipeline.py --steps monitor --loop             # auto-retraining liên tục
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

log = logging.getLogger("pipeline")

DEFAULT_STEPS = ["generate", "features", "apply", "train", "materialize", "backfill"]
RETRAIN_STEPS = ["ingest", "features", "apply", "train", "materialize"]


def step_generate():
    from fraud_detection.data import generate

    generate.main()


def step_features():
    from fraud_detection.features import build

    build.main()


def step_apply():
    from fraud_detection.features import store

    store.apply()


def step_train():
    from fraud_detection.training import train

    train.train(promote=True)


def step_materialize():
    from fraud_detection.features import store

    store.materialize()


def step_backfill():
    import pandas as pd
    import redis

    from fraud_detection.config import load_config
    from fraud_detection.features.realtime import VelocityStore

    cfg = load_config()
    client = redis.Redis(host=cfg.redis_host, port=cfg.redis_port, db=cfg["serving"]["redis_db"])
    tx = pd.read_parquet(cfg.path("raw_data"))
    n = VelocityStore(client, cfg["serving"]["velocity_window_seconds"]).backfill(tx)
    log.info("Backfill velocity store: %d giao dịch gần nhất", n)


def step_drift() -> int:
    from fraud_detection.monitoring import drift

    return drift.main()


def step_ingest():
    from fraud_detection.data import ingest

    ingest.ingest()


def step_compare():
    from fraud_detection.training import compare

    compare.run()


def step_monitor() -> int:
    """Kiểm tra drift + hiệu năng; retrain (ingest -> ... -> materialize) khi chính sách yêu cầu."""
    from datetime import datetime, timezone

    from fraud_detection.config import load_config
    from fraud_detection.monitoring import retrain_policy
    from fraud_detection.training.registry import ModelRegistry

    cfg = load_config()
    report = retrain_policy.check()
    decision = report["decision"]
    if not decision["retrain"]:
        if decision["in_cooldown"] and decision["reasons"]:
            log.info(
                "Cần retrain nhưng đang trong cooldown (lần cuối %s)", decision["last_retrain_at"]
            )
        return 0
    log.warning("AUTO-RETRAIN: %s", "; ".join(decision["reasons"]))
    registry = ModelRegistry(cfg.path("model_registry"))
    before = registry.production_version()
    run(RETRAIN_STEPS)
    after = registry.production_version()
    state = {
        "last_retrain_at": datetime.now(timezone.utc).isoformat(),
        "reasons": decision["reasons"],
        "previous_version": before,
        "production_version": after,
        "promoted": after != before,
    }
    retrain_policy.write_state(cfg.path("retrain_state"), state)
    log.warning(
        "AUTO-RETRAIN xong: %s",
        f"promote {before} -> {after}" if after != before else "model mới không qua quality gate",
    )
    return 0


STEPS = {
    "generate": step_generate,
    "features": step_features,
    "apply": step_apply,
    "train": step_train,
    "materialize": step_materialize,
    "backfill": step_backfill,
    "drift": step_drift,
    "ingest": step_ingest,
    "compare": step_compare,
    "monitor": step_monitor,
}


def run(steps: list[str]) -> int:
    for name in steps:
        if name not in STEPS:
            raise SystemExit(f"Bước không hợp lệ: {name}. Chọn trong {list(STEPS)}")
    for name in steps:
        t0 = time.perf_counter()
        log.info("▶ %s", name)
        rc = STEPS[name]()
        log.info("✔ %s (%.1fs)", name, time.perf_counter() - t0)
        if rc:
            return rc
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", default=",".join(DEFAULT_STEPS))
    parser.add_argument("--loop", action="store_true", help="lặp lại các bước theo chu kỳ")
    parser.add_argument(
        "--interval", type=int, default=None, help="giây giữa 2 lần (mặc định: config)"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s"
    )
    logging.getLogger("feast").setLevel(logging.WARNING)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if not args.loop:
        return run(steps)
    from fraud_detection.config import load_config

    interval = args.interval or load_config()["monitoring"]["retrain"]["interval_seconds"]
    log.info("Monitor loop: %s mỗi %ds", steps, interval)
    while True:
        try:
            run(steps)
        except Exception:  # vòng lặp giám sát không được chết vì một lần lỗi
            log.exception("Lỗi trong vòng lặp, thử lại ở chu kỳ sau")
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
