"""Giám sát data drift / prediction drift bằng PSI (Population Stability Index).

* Lúc training: lưu bin edges (theo quantile) + tỉ lệ mỗi bin của từng feature và của score.
* Lúc vận hành: đọc log dự đoán (jsonl) do API ghi ra, tính PSI so với reference.

Quy ước PSI: < 0.10 ổn định | 0.10–0.25 cảnh báo | > 0.25 drift đáng kể -> nên retrain.

Chạy: python -m fraud_detection.monitoring.drift   (exit code 2 nếu phát hiện drift)
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import load_config
from fraud_detection.training.registry import get_registry

log = logging.getLogger(__name__)
EPS = 1e-4
# Score gian lận lệch cực mạnh về 0 -> bin theo quantile không ổn định, dùng bin cố định
SCORE_EDGES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9]


def _edges(values: np.ndarray, bins: int) -> list[float]:
    """Tính các mốc chia bin theo phân vị cho một feature."""
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return []
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    return edges.tolist()


def _proportions(values: np.ndarray, edges: list[float]) -> list[float]:
    """Tỉ lệ theo bin; bin cuối cùng dành riêng cho NaN (missing)."""
    values = np.asarray(values, dtype="float64")
    missing = ~np.isfinite(values)
    counts = np.bincount(
        np.searchsorted(edges, values[~missing], side="right"), minlength=len(edges) + 1
    )
    counts = np.append(counts, missing.sum()).astype("float64")
    return (counts / max(counts.sum(), 1.0)).tolist()


def psi(expected: list[float], actual: list[float]) -> float:
    """Tính Population Stability Index giữa phân phối kỳ vọng và thực tế."""
    e = np.clip(np.asarray(expected), EPS, None)
    a = np.clip(np.asarray(actual), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(X: pd.DataFrame, scores: np.ndarray, bins: int = 10) -> dict[str, Any]:
    """Lưu phân phối feature và score lúc train để làm mốc so sánh drift."""
    ref: dict[str, Any] = {"features": {}, "n_samples": int(len(X))}
    for col in X.columns:
        v = X[col].to_numpy(dtype="float64")
        edges = _edges(v, bins)
        ref["features"][col] = {"edges": edges, "proportions": _proportions(v, edges)}
    ref["score"] = {"edges": SCORE_EDGES, "proportions": _proportions(scores, SCORE_EDGES)}
    return ref


def compute_drift(
    reference: dict[str, Any], current: pd.DataFrame, current_scores: np.ndarray
) -> dict[str, Any]:
    """Tính PSI của từng feature và của score so với phân phối tham chiếu."""
    feats = {}
    for col, ref in reference["features"].items():
        if col not in current:
            continue
        actual = _proportions(current[col].to_numpy(dtype="float64"), ref["edges"])
        feats[col] = psi(ref["proportions"], actual)
    score_psi = psi(
        reference["score"]["proportions"], _proportions(current_scores, reference["score"]["edges"])
    )
    return {
        "feature_psi": dict(sorted(feats.items(), key=lambda kv: -kv[1])),
        "score_psi": score_psi,
    }


def load_prediction_log(path, limit: int | None = None) -> pd.DataFrame:
    """Đọc log dự đoán thành DataFrame feature, kèm score và version model."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if limit:
        rows = rows[-limit:]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([r["features"] for r in rows])
    df["fraud_probability"] = [r["fraud_probability"] for r in rows]
    df["model_version"] = [r["model_version"] for r in rows]
    return df


def run(limit: int | None = 5000) -> dict[str, Any]:
    """Tính báo cáo drift cho model production từ log dự đoán gần nhất."""
    cfg = load_config()
    mcfg = cfg["monitoring"]
    registry = get_registry(cfg)
    version = registry.production_version()
    log_path = cfg.path("prediction_log")
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "status": "insufficient_data",
    }
    if version is None or not log_path.exists():
        return report
    current = load_prediction_log(log_path, limit)
    if not current.empty:
        current = current[current["model_version"] == version]
    report["n_samples"] = int(len(current))
    if len(current) < mcfg["min_samples"]:
        return report

    drift = compute_drift(
        registry.reference_stats(version), current, current["fraud_probability"].to_numpy()
    )
    excluded = set(mcfg.get("exclude_features", []))
    monitored = {k: v for k, v in drift["feature_psi"].items() if k not in excluded}
    alerts = {k: v for k, v in monitored.items() if v >= mcfg["psi_alert"]}
    warnings = {k: v for k, v in monitored.items() if mcfg["psi_warning"] <= v < mcfg["psi_alert"]}
    report["excluded_features"] = sorted(excluded)
    report.update(drift)
    report["alerts"] = alerts
    report["warnings"] = warnings
    report["status"] = (
        "drift"
        if alerts or drift["score_psi"] >= mcfg["psi_alert"]
        else ("warning" if warnings else "ok")
    )
    return report


def main() -> int:
    """Chạy kiểm tra drift, ghi báo cáo và trả 2 nếu phát hiện drift."""
    cfg = load_config()
    report = run()
    out = cfg.path("drift_report")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log.info("Drift status: %s (n=%s) -> %s", report["status"], report.get("n_samples"), out)
    log.info("  PSI %-30s %.4f", "fraud_probability (score)", report.get("score_psi", float("nan")))
    excluded = set(report.get("excluded_features", []))
    monitored = [(k, v) for k, v in report.get("feature_psi", {}).items() if k not in excluded]
    for k, v in monitored[:5]:
        flag = (
            "ALERT"
            if k in report.get("alerts", {})
            else ("warn" if k in report.get("warnings", {}) else "")
        )
        log.info("  PSI %-30s %.4f %s", k, v, flag)
    return 2 if report["status"] == "drift" else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
