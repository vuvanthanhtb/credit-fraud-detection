"""Các hàm đánh giá model cho bài toán mất cân bằng nhãn (fraud << legit)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tìm ngưỡng cho F1 lớn nhất."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision_recall_curve trả về len(thresholds) = len(precision) - 1
    idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[idx])


def recall_at_precision(y_true: np.ndarray, scores: np.ndarray, min_precision: float) -> float:
    """Recall lớn nhất đạt được khi precision không thấp hơn mức yêu cầu."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = recall[precision >= min_precision]
    return float(ok.max()) if len(ok) else 0.0


def evaluate(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, amounts: np.ndarray | None = None
) -> dict[str, float]:
    """Tính các metric phân loại tại một ngưỡng (và tỉ lệ tiền gian lận chặn được)."""
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    metrics = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "recall_at_precision_90": recall_at_precision(y_true, scores, 0.90),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n_samples": int(len(y_true)),
        "fraud_rate": float(np.mean(y_true)),
    }
    if amounts is not None:
        fraud_amount = float(amounts[y_true == 1].sum())
        caught = float(amounts[(y_true == 1) & (y_pred == 1)].sum())
        metrics["fraud_amount_total"] = fraud_amount
        metrics["fraud_amount_caught_ratio"] = caught / max(fraud_amount, 1e-9)
    return metrics


# ---------------------------------------------------------------------------
# Tối ưu ngưỡng theo FPR / TPR / chi phí
# ---------------------------------------------------------------------------
def operating_curve(
    y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Mọi điểm vận hành "chặn nếu score >= t": threshold, TPR, FPR, precision, số tiền chặn được.

    Phần tử i ứng với việc gắn cờ tất cả giao dịch có score >= thresholds[i] (đã xử lý ties).
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    amt = np.ones_like(s) if amounts is None else np.asarray(amounts, dtype="float64")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted, a_sorted = s[order], y[order], amt[order]
    # chỉ lấy vị trí cuối của mỗi nhóm score bằng nhau
    last = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[last]
    fp = np.cumsum(1 - y_sorted)[last]
    caught = np.cumsum(a_sorted * y_sorted)[last]
    pos, neg = max(y.sum(), 1), max((1 - y).sum(), 1)
    return {
        "threshold": s_sorted[last],
        "tp": tp,
        "fp": fp,
        "tpr": tp / pos,
        "fpr": fp / neg,
        "precision": tp / np.maximum(tp + fp, 1),
        "caught_amount": caught,
        "fraud_amount": np.full(len(last), float((amt * y).sum())),
    }


def expected_cost(curve: dict[str, np.ndarray], fp_cost: float) -> np.ndarray:
    """Chi phí = tiền gian lận bị bỏ lọt + fp_cost × số giao dịch hợp lệ bị gắn cờ."""
    return (curve["fraud_amount"] - curve["caught_amount"]) + fp_cost * curve["fp"]


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    strategy: str = "f1",
    amounts: np.ndarray | None = None,
    target_fpr: float = 0.001,
    target_recall: float = 0.8,
    fp_cost: float = 10.0,
) -> float:
    """Chọn ngưỡng trên tập validation theo chiến lược:

    f1          tối đa F1
    target_fpr  TPR lớn nhất với FPR <= target_fpr  (giới hạn số khách hàng bị làm phiền)
    target_recall  FPR nhỏ nhất với TPR >= target_recall  (đảm bảo tỉ lệ bắt gian lận)
    cost        tối thiểu chi phí kỳ vọng (tiền mất do bỏ lọt + chi phí xử lý báo nhầm)
    """
    if strategy == "f1":
        return best_f1_threshold(y_true, scores)
    c = operating_curve(y_true, scores, amounts)
    if strategy == "target_fpr":
        ok = np.nonzero(c["fpr"] <= target_fpr)[0]
        return float(c["threshold"][ok[-1]]) if len(ok) else float(c["threshold"][0])
    if strategy == "target_recall":
        ok = np.nonzero(c["tpr"] >= target_recall)[0]
        return float(c["threshold"][ok[0]]) if len(ok) else float(c["threshold"][-1])
    if strategy == "cost":
        if amounts is None:
            raise ValueError("strategy=cost cần amounts")
        return float(c["threshold"][int(np.argmin(expected_cost(c, fp_cost)))])
    raise ValueError(f"Chiến lược ngưỡng không hợp lệ: {strategy}")


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """TPR lớn nhất đạt được khi FPR không vượt mức mục tiêu."""
    c = operating_curve(y_true, scores)
    ok = c["fpr"] <= target_fpr
    return float(c["tpr"][ok].max()) if ok.any() else 0.0
