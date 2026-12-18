"""Giám sát hiệu năng thực tế + chính sách auto-retraining.

Hai loại tín hiệu:
  1. Data / prediction drift  — PSI từ monitoring.drift (không cần nhãn, phát hiện sớm).
  2. Model (concept) drift    — TPR/FPR thực tế tính từ nhãn phản hồi (/v1/feedback).

Quy ước nhãn: giao dịch không có phản hồi gian lận được coi là hợp lệ (như khi ingest).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fraud_detection.config import load_config
from fraud_detection.data.ingest import _read_jsonl, load_feedback

log = logging.getLogger(__name__)


def live_performance(prediction_log: Path, feedback_log: Path, model_version: str | None) -> dict:
    """TPR / FPR / precision của model đang chạy, dựa trên quyết định thực tế (REVIEW|DECLINE)."""
    labels = load_feedback(feedback_log)
    tp = fp = fn = tn = 0
    for r in _read_jsonl(prediction_log):
        if model_version and r["model_version"] != model_version:
            continue
        flagged = r["decision"] != "APPROVE"
        fraud = labels.get(r["request"]["transaction_id"], False)
        tp += flagged and fraud
        fn += (not flagged) and fraud
        fp += flagged and not fraud
        tn += (not flagged) and not fraud
    return {
        "n_predictions": tp + fp + fn + tn,
        "n_fraud_labeled": tp + fn,
        "tpr": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def decide(drift_report: dict, perf: dict, state: dict, cfg: dict, now: datetime) -> dict:
    """Quyết định có retrain hay không. Thuần (không I/O) để dễ test."""
    rc = cfg["monitoring"]["retrain"]
    reasons: list[str] = []
    alerts = drift_report.get("alerts", {})
    if len(alerts) >= rc["min_alert_features"]:
        reasons.append(
            f"data drift: {len(alerts)} feature PSI >= ngưỡng ({', '.join(list(alerts)[:5])})"
        )
    score_psi = drift_report.get("score_psi")
    if (
        rc["score_psi_alert"]
        and score_psi is not None
        and score_psi >= cfg["monitoring"]["psi_alert"]
    ):
        reasons.append(f"prediction drift: score PSI {score_psi:.3f}")
    if perf["n_fraud_labeled"] >= rc["min_labeled"]:
        if perf["tpr"] is not None and perf["tpr"] < rc["min_recall"]:
            reasons.append(f"model drift: TPR thực tế {perf['tpr']:.3f} < {rc['min_recall']}")
        if perf["fpr"] is not None and perf["fpr"] > rc["max_fpr"]:
            reasons.append(f"model drift: FPR thực tế {perf['fpr']:.4f} > {rc['max_fpr']}")

    last = state.get("last_retrain_at")
    in_cooldown = bool(
        last and now - datetime.fromisoformat(last) < timedelta(minutes=rc["cooldown_minutes"])
    )
    return {
        "checked_at": now.isoformat(),
        "retrain": bool(reasons) and not in_cooldown,
        "reasons": reasons,
        "in_cooldown": in_cooldown,
        "last_retrain_at": last,
    }


def read_state(path: Path) -> dict[str, Any]:
    """Đọc trạng thái lần retrain gần nhất (chưa có thì trả về dict rỗng)."""
    return json.loads(path.read_text()) if path.exists() else {}


def write_state(path: Path, state: dict[str, Any]) -> None:
    """Ghi trạng thái retrain ra file JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False))


def check() -> dict[str, Any]:
    """Chạy drift + hiệu năng, trả về quyết định (kèm số liệu) và ghi báo cáo."""
    from fraud_detection.monitoring import drift
    from fraud_detection.training.registry import get_registry

    cfg = load_config()
    version = get_registry(cfg).production_version()
    drift_report = drift.run()
    perf = live_performance(cfg.path("prediction_log"), cfg.path("feedback_log"), version)
    state = read_state(cfg.path("retrain_state"))
    decision = decide(drift_report, perf, state, cfg, datetime.now(timezone.utc))
    report = {**drift_report, "live_performance": perf, "decision": decision}
    out = cfg.path("drift_report")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float))
    log.info(
        "Monitor: drift=%s, TPR thực tế=%s, FPR thực tế=%s -> retrain=%s %s",
        drift_report["status"],
        perf["tpr"] if perf["tpr"] is None else round(perf["tpr"], 3),
        perf["fpr"] if perf["fpr"] is None else round(perf["fpr"], 4),
        decision["retrain"],
        decision["reasons"] or "",
    )
    return report
