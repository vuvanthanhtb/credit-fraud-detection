"""Orchestrator cho pipeline MLOps end-to-end trên dữ liệu creditcard.csv.

Các bước (chạy theo thứ tự, chọn bằng --steps):
  train        training + đánh giá + quality gate + registry + promote
  compare      so sánh RF / XGBoost / Isolation Forest / Autoencoder + báo cáo FPR/TPR
  drift        tính PSI drift từ log dự đoán (exit 2 nếu drift)
  ingest       nạp giao dịch production + nhãn phản hồi vào dữ liệu huấn luyện
  monitor      drift + hiệu năng thực tế -> tự retrain nếu cần (có cooldown)

Ví dụ:
  python pipelines/run_pipeline.py                              # train lần đầu
  python pipelines/run_pipeline.py --steps ingest,train         # retrain
  python pipelines/run_pipeline.py --steps monitor --loop       # auto-retraining liên tục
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

DEFAULT_STEPS = ["train"]
RETRAIN_STEPS = ["ingest", "train"]


def step_train():
    """Bước train: huấn luyện, đánh giá, quality gate và promote model."""
    from fraud_detection.training import train

    train.train(promote=True)


def step_drift() -> int:
    """Bước drift: tính PSI từ log dự đoán, trả 2 nếu có drift."""
    from fraud_detection.monitoring import drift

    return drift.main()


def step_ingest():
    """Bước ingest: nạp giao dịch production và nhãn phản hồi vào dữ liệu huấn luyện."""
    from fraud_detection.data import ingest

    ingest.ingest()


def step_compare():
    """Bước compare: so sánh 4 mô hình và sinh báo cáo FPR/TPR."""
    from fraud_detection.training import compare

    compare.run()


def step_monitor() -> int:
    """Kiểm tra drift + hiệu năng; retrain (ingest -> train) khi chính sách yêu cầu."""
    from datetime import datetime, timezone

    from fraud_detection.config import load_config
    from fraud_detection.monitoring import retrain_policy
    from fraud_detection.training.registry import get_registry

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
    registry = get_registry(cfg)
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


# Các bước của pipeline, chọn bằng: python pipelines/run_pipeline.py --steps <bước 1>,<bước 2>
STEPS = {
    # Huấn luyện XGBoost trên creditcard.csv (+ dữ liệu production), chọn ngưỡng trên validation,
    # đánh giá trên test, kiểm tra quality gate, so champion/challenger rồi promote model lên
    # production (alias "production" trong MLflow hoặc production.json khi dùng registry local).
    "train": step_train,
    # Giám sát drift: so phân phối feature và điểm dự đoán trong log API với phân phối tham chiếu
    # lúc train (chỉ số PSI); trả mã thoát 2 nếu phát hiện drift.
    "drift": step_drift,
    # Nạp giao dịch thật từ log API cùng nhãn phản hồi (gian lận / hợp lệ) vào
    # data/raw/production.parquet để dùng cho lần train sau.
    "ingest": step_ingest,
    # So sánh 4 mô hình (XGBoost, Random Forest, Isolation Forest, Autoencoder) trên cùng cách chia,
    # sinh báo cáo và biểu đồ đánh đổi FPR/TPR trong thư mục reports/.
    "compare": step_compare,
    # Vòng MLOps tự động: kiểm tra drift + hiệu năng model trên dữ liệu có nhãn; nếu chính sách
    # retrain yêu cầu thì chạy ingest rồi train (model mới qua quality gate sẽ tự lên production).
    "monitor": step_monitor,
}


def run(steps: list[str]) -> int:
    """Chạy lần lượt các bước được chọn; dừng và trả mã lỗi nếu một bước thất bại."""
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
    """Đọc tham số dòng lệnh rồi chạy pipeline một lần hoặc lặp theo chu kỳ."""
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
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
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
