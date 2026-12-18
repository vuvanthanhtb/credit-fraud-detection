"""So sánh mô hình (CLO1) + báo cáo tối ưu hóa FPR/TPR.

Bốn mô hình trên CÙNG feature, CÙNG cách chia theo thời gian (train/valid/test):
  * Random Forest       — có giám sát, class_weight="balanced_subsample"
  * XGBoost             — có giám sát, gradient boosting, early stopping theo PR-AUC
  * Isolation Forest    — không giám sát, phát hiện điểm bất thường
  * Autoencoder (MLP)   — không giám sát, chỉ học giao dịch hợp lệ, điểm = lỗi tái tạo

Mọi ngưỡng đều được CHỌN TRÊN VALIDATION rồi ĐO TRÊN TEST (không nhìn trộm tập test).

Chạy: python -m fraud_detection.training.compare
Dữ liệu: creditcard.csv được cấp (không gồm dữ liệu production).
Đầu ra: reports/model_comparison.json, reports/figures/*.png, reports/BAO_CAO_*.md
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

from fraud_detection.config import load_config
from fraud_detection.data.dataset import load_base
from fraud_detection.features.transform import MODEL_FEATURES, build_model_frame
from fraud_detection.training.evaluate import (
    evaluate,
    expected_cost,
    operating_curve,
    select_threshold,
    tpr_at_fpr,
)
from fraud_detection.training.train import time_split

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Định nghĩa mô hình
# ---------------------------------------------------------------------------
@dataclass
class FittedModel:
    name: str
    kind: str  # "supervised" | "unsupervised"
    score: Callable[[np.ndarray], np.ndarray]  # điểm càng cao càng nghi gian lận
    train_seconds: float
    notes: str


def fit_xgboost(cfg, X_tr, y_tr, X_va, y_va, scale_pos_weight: float = 1.0) -> FittedModel:
    """Huấn luyện XGBoost có early stopping trên tập validation."""
    params = dict(cfg["training"]["xgboost"])
    es = params.pop("early_stopping_rounds")
    params.pop("scale_pos_weight", None)
    t0 = time.perf_counter()
    m = xgb.XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=es,
        random_state=cfg["project"]["seed"],
        n_jobs=-1,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    booster = m.get_booster()[: m.best_iteration + 1]
    return FittedModel(
        "XGBoost",
        "supervised",
        lambda X: booster.inplace_predict(X),
        time.perf_counter() - t0,
        f"{m.best_iteration + 1} cây, scale_pos_weight={scale_pos_weight:.1f}",
    )


def fit_random_forest(cfg, X_tr, y_tr) -> FittedModel:
    """Huấn luyện Random Forest với trọng số lớp cân bằng."""
    t0 = time.perf_counter()
    m = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=cfg["project"]["seed"],
    )
    m.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - t0
    m.n_jobs = 1  # inference 1 giao dịch: tránh overhead song song hóa

    return FittedModel(
        "Random Forest",
        "supervised",
        lambda X: m.predict_proba(X)[:, 1],
        elapsed,
        "300 cây, class_weight=balanced_subsample",
    )


def fit_isolation_forest(cfg, X_tr) -> FittedModel:
    """Huấn luyện Isolation Forest (không dùng nhãn) để chấm điểm bất thường."""
    t0 = time.perf_counter()
    m = IsolationForest(n_estimators=300, max_samples=4096, random_state=cfg["project"]["seed"])
    m.fit(X_tr)  # không dùng nhãn
    return FittedModel(
        "Isolation Forest",
        "unsupervised",
        lambda X: -m.score_samples(X),
        time.perf_counter() - t0,
        "300 cây, không dùng nhãn, điểm = -score_samples",
    )


def fit_autoencoder(cfg, X_tr, y_tr) -> FittedModel:
    """Huấn luyện autoencoder chỉ trên giao dịch hợp lệ; điểm là lỗi tái tạo."""
    rng = np.random.default_rng(cfg["project"]["seed"])
    legit = X_tr[y_tr == 0]
    n_max = cfg["comparison"]["autoencoder_max_train"]
    if len(legit) > n_max:
        legit = legit[rng.choice(len(legit), n_max, replace=False)]
    t0 = time.perf_counter()
    prep = QuantileTransformer(output_distribution="normal", random_state=0)
    Z = prep.fit_transform(legit)
    # Kiến trúc đối xứng: d -> 24 -> 8 (bottleneck) -> 24 -> d
    ae = MLPRegressor(
        hidden_layer_sizes=(24, 8, 24),
        activation="relu",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=80,
        early_stopping=True,
        n_iter_no_change=8,
        random_state=cfg["project"]["seed"],
    )
    ae.fit(Z, Z)

    def score(X: np.ndarray) -> np.ndarray:
        """Điểm gian lận = lỗi tái tạo trung bình (MSE) của từng giao dịch."""
        z = prep.transform(X)
        return np.mean((z - ae.predict(z)) ** 2, axis=1)

    return FittedModel(
        "Autoencoder",
        "unsupervised",
        score,
        time.perf_counter() - t0,
        f"MLP {Z.shape[1]}-24-8-24-{Z.shape[1]}, chỉ học {len(legit):,} giao dịch hợp lệ, "
        f"{ae.n_iter_} epoch",
    )


def pr_auc_ci(
    y: np.ndarray, s: np.ndarray, n_boot: int = 300, seed: int = 0
) -> tuple[float, float]:
    """Khoảng tin cậy 95% của PR-AUC bằng bootstrap (test chỉ có vài chục gian lận => nhiễu lớn)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() > 0:
            vals.append(average_precision_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def single_row_latency_ms(model: FittedModel, X: np.ndarray, n: int = 200) -> float:
    """Đo độ trễ trung vị (ms) khi chấm điểm từng giao dịch một."""
    rows = X[np.random.default_rng(0).choice(len(X), n)]
    model.score(rows[:1])  # warm-up
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        model.score(rows[i : i + 1])
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------
def assess(cfg, model: FittedModel, data: dict[str, Any]) -> dict[str, Any]:
    """Đánh giá một mô hình: PR-AUC, ROC-AUC, TPR theo FPR và các ngưỡng chọn trên validation."""
    s_va, s_te = model.score(data["X_va"]), model.score(data["X_te"])
    y_va, y_te, a_va, a_te = data["y_va"], data["y_te"], data["a_va"], data["a_te"]
    result: dict[str, Any] = {
        "model": model.name,
        "kind": model.kind,
        "notes": model.notes,
        "train_seconds": round(model.train_seconds, 2),
        "latency_ms_single": round(single_row_latency_ms(model, data["X_te"]), 3),
        "pr_auc": float(average_precision_score(y_te, s_te)),
        "pr_auc_ci95": pr_auc_ci(y_te, s_te),
        "roc_auc": float(roc_auc_score(y_te, s_te)),
        "operating_points": {},
    }
    # TPR tại các mức FPR mục tiêu: ngưỡng chọn trên valid, đo trên test
    for target in cfg["comparison"]["fpr_targets"]:
        t = select_threshold(y_va, s_va, "target_fpr", target_fpr=target)
        m = evaluate(y_te, s_te, t, a_te)
        result["operating_points"][str(target)] = {
            "threshold": t,
            "test_tpr": m["recall"],
            "test_fpr": m["false_positive_rate"],
            "test_precision": m["precision"],
            "oracle_tpr_at_fpr": tpr_at_fpr(y_te, s_te, target),
        }
    t_f1 = select_threshold(y_va, s_va, "f1")
    result["best_f1"] = evaluate(y_te, s_te, t_f1, a_te)
    t_cost = select_threshold(
        y_va, s_va, "cost", a_va, fp_cost=cfg["training"]["threshold"]["fp_cost"]
    )
    m_cost = evaluate(y_te, s_te, t_cost, a_te)
    m_cost["expected_cost"] = float(
        (1 - m_cost["fraud_amount_caught_ratio"]) * m_cost["fraud_amount_total"]
        + cfg["training"]["threshold"]["fp_cost"] * m_cost["fp"]
    )
    result["min_cost"] = m_cost
    result["_scores"] = {"valid": s_va, "test": s_te}
    return result


def imbalance_ablation(cfg, data) -> list[dict[str, Any]]:
    """Ảnh hưởng của cách xử lý mất cân bằng lớp lên XGBoost."""
    X_tr, y_tr = data["X_tr"], data["y_tr"]
    ratio = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    rng = np.random.default_rng(cfg["project"]["seed"])
    pos = np.nonzero(y_tr == 1)[0]
    neg = rng.choice(
        np.nonzero(y_tr == 0)[0], size=min(20 * len(pos), (y_tr == 0).sum()), replace=False
    )
    under = np.sort(np.r_[pos, neg])
    variants = [
        ("Không xử lý (scale_pos_weight=1)", X_tr, y_tr, 1.0),
        (f"Trọng số lớp (scale_pos_weight={ratio:.0f})", X_tr, y_tr, ratio),
        ("Undersampling 1:20", X_tr[under], y_tr[under], 1.0),
    ]
    rows = []
    for name, X, y, spw in variants:
        m = fit_xgboost(cfg, X, y, data["X_va"], data["y_va"], scale_pos_weight=spw)
        s = m.score(data["X_te"])
        rows.append(
            {
                "strategy": name,
                "n_train": int(len(y)),
                "pr_auc": float(average_precision_score(data["y_te"], s)),
                "pr_auc_ci95": pr_auc_ci(data["y_te"], s),
                "roc_auc": float(roc_auc_score(data["y_te"], s)),
                "tpr_at_fpr_0.001": tpr_at_fpr(data["y_te"], s, 0.001),
                "tpr_at_fpr_0.005": tpr_at_fpr(data["y_te"], s, 0.005),
                "brier": float(brier_score_loss(data["y_te"], np.clip(s, 0, 1))),
                "mean_score_legit": float(s[data["y_te"] == 0].mean()),
            }
        )
        log.info("Ablation %-40s PR-AUC=%.4f", name, rows[-1]["pr_auc"])
    return rows


def threshold_study(cfg, scores: dict[str, np.ndarray], data) -> dict[str, Any]:
    """Tối ưu FPR/TPR cho mô hình được chọn: so sánh các chiến lược chọn ngưỡng."""
    tcfg = cfg["training"]["threshold"]
    y_va, y_te, a_va, a_te = data["y_va"], data["y_te"], data["a_va"], data["a_te"]
    s_va, s_te = scores["valid"], scores["test"]
    days_test = data["test_days"]
    strategies = [
        ("Tối đa F1", "f1", {}),
        (f"FPR ≤ {tcfg['target_fpr']:.1%}", "target_fpr", {"target_fpr": tcfg["target_fpr"]}),
        ("FPR ≤ 0.5%", "target_fpr", {"target_fpr": 0.005}),
        (
            f"TPR ≥ {tcfg['target_recall']:.0%}",
            "target_recall",
            {"target_recall": tcfg["target_recall"]},
        ),
        (
            f"Tối thiểu chi phí (FP = {tcfg['fp_cost']:.0f} EUR)",
            "cost",
            {"fp_cost": tcfg["fp_cost"]},
        ),
    ]
    rows = []
    for label, strategy, kw in strategies:
        t = select_threshold(y_va, s_va, strategy, a_va, **kw)
        m = evaluate(y_te, s_te, t, a_te)
        missed = (1 - m["fraud_amount_caught_ratio"]) * m["fraud_amount_total"]
        rows.append(
            {
                "strategy": label,
                "key": strategy,
                "threshold": t,
                "tpr": m["recall"],
                "fpr": m["false_positive_rate"],
                "precision": m["precision"],
                "f1": m["f1"],
                "fp": m["fp"],
                "fn": m["fn"],
                "alerts_per_day": (m["tp"] + m["fp"]) / days_test,
                "fp_per_10k": 1e4 * m["fp"] / max(m["fp"] + m["tn"], 1),
                "amount_caught_ratio": m["fraud_amount_caught_ratio"],
                "missed_amount": missed,
                "cost": missed + tcfg["fp_cost"] * m["fp"],
            }
        )
    # Độ nhạy theo chi phí 1 báo nhầm
    sensitivity = []
    for fp_cost in [2, 5, 10, 25, 50, 100]:
        t = select_threshold(y_va, s_va, "cost", a_va, fp_cost=fp_cost)
        m = evaluate(y_te, s_te, t, a_te)
        sensitivity.append(
            {
                "fp_cost": fp_cost,
                "threshold": t,
                "tpr": m["recall"],
                "fpr": m["false_positive_rate"],
                "precision": m["precision"],
            }
        )
    # Bảng điểm vận hành theo ngưỡng (trên test)
    grid = []
    for t in [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        m = evaluate(y_te, s_te, t, a_te)
        grid.append(
            {
                "threshold": t,
                "tpr": m["recall"],
                "fpr": m["false_positive_rate"],
                "precision": m["precision"],
                "fp_per_10k": 1e4 * m["fp"] / max(m["fp"] + m["tn"], 1),
                "amount_caught_ratio": m["fraud_amount_caught_ratio"],
            }
        )
    return {"strategies": rows, "cost_sensitivity": sensitivity, "threshold_grid": grid}


# ---------------------------------------------------------------------------
# Biểu đồ (palette đã kiểm định CVD: 4 slot đầu của bảng màu phân loại)
# ---------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LINESTYLES = ["-", "--", "-.", ":"]  # mã hóa phụ: không phụ thuộc chỉ vào màu
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    """Thiết lập giao diện chung cho biểu đồ matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.edgecolor": "#bdbdbd",
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2,
        }
    )
    return plt


def make_figures(results, study, data, out_dir, prod) -> dict[str, str]:
    """Vẽ và lưu các biểu đồ ROC, Precision-Recall, đánh đổi ngưỡng và chi phí."""
    plt = _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    y_te = data["y_te"]
    files = {}

    # 1) ROC với trục FPR log — vùng vận hành thực tế là FPR rất nhỏ
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for i, r in enumerate(results):
        c = operating_curve(y_te, r["_scores"]["test"])
        ax.plot(
            np.clip(c["fpr"], 1e-5, 1),
            c["tpr"],
            color=SERIES[i],
            ls=LINESTYLES[i],
            label=f"{r['model']}  (ROC-AUC {r['roc_auc']:.3f})",
        )
    for f in [0.001, 0.005, 0.01]:
        ax.axvline(f, color="#9e9e9e", lw=0.8, ls=(0, (2, 3)))
        ax.text(f, 0.02, f" FPR {f:.1%}", color=TEXT_2, fontsize=8, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("FPR — tỉ lệ giao dịch hợp lệ bị gắn cờ (thang log)")
    ax.set_ylabel("TPR — tỉ lệ gian lận bị phát hiện")
    ax.set_title("Đường ROC trên tập test", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    files["roc"] = "figures/roc_log_fpr.png"
    fig.savefig(out_dir.parent / files["roc"])
    plt.close(fig)

    # 2) Precision–Recall
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for i, r in enumerate(results):
        c = operating_curve(y_te, r["_scores"]["test"])
        ax.plot(
            c["tpr"],
            c["precision"],
            color=SERIES[i],
            ls=LINESTYLES[i],
            label=f"{r['model']}  (PR-AUC {r['pr_auc']:.3f})",
        )
    ax.axhline(
        y_te.mean(), color="#9e9e9e", lw=1, ls=(0, (2, 3)), label=f"Ngẫu nhiên ({y_te.mean():.2%})"
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (TPR)")
    ax.set_ylabel("Precision")
    ax.set_title("Đường Precision–Recall trên tập test", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    files["pr"] = "figures/precision_recall.png"
    fig.savefig(out_dir.parent / files["pr"])
    plt.close(fig)

    # 3) Đánh đổi TPR / FPR theo ngưỡng — hai panel (không dùng 2 trục y)
    best = prod  # đánh đổi ngưỡng & chi phí: vẽ cho model production
    c = operating_curve(y_te, best["_scores"]["test"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    a1.plot(c["threshold"], c["tpr"], color=SERIES[0], label="TPR (recall)")
    a1.plot(c["threshold"], c["precision"], color=SERIES[1], ls="--", label="Precision")
    a1.set_ylabel("Tỉ lệ")
    a1.set_ylim(0, 1.02)
    a1.set_title(f"{best['model']}: đánh đổi TPR / FPR theo ngưỡng (tập test)", loc="left")
    a2.plot(c["threshold"], np.clip(c["fpr"], 1e-5, 1), color=SERIES[0])
    a2.set_yscale("log")
    a2.set_ylabel("FPR (thang log)")
    a2.set_xlabel("Ngưỡng gắn cờ (fraud probability, thang log)")
    a2.set_xscale("log")
    a2.set_xlim(1e-3, 1)
    a1.legend(loc="center left")
    marks: dict[str, dict] = {}
    for r in study["strategies"]:
        marks.setdefault(r["key"], r)  # target_fpr đầu tiên = FPR mục tiêu trong config
    for j, (key, label) in enumerate(
        [("cost", "tối thiểu chi phí"), ("target_fpr", "FPR mục tiêu"), ("f1", "tối đa F1")]
    ):
        if key in marks:
            t = marks[key]["threshold"]
            for ax in (a1, a2):
                ax.axvline(t, color="#9e9e9e", lw=0.8, ls=(0, (2, 3)))
            a1.text(t, 0.30 - 0.1 * j, f" {label}\n t={t:.3f}", color=TEXT_2, fontsize=8, va="top")
    fig.tight_layout()
    files["tradeoff"] = "figures/threshold_tradeoff.png"
    fig.savefig(out_dir.parent / files["tradeoff"])
    plt.close(fig)

    # 4) Chi phí kỳ vọng theo ngưỡng, với các mức chi phí báo nhầm khác nhau (tập validation)
    cv = operating_curve(data["y_va"], best["_scores"]["valid"], data["a_va"])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, fp_cost in enumerate([5, 10, 25, 50]):
        cost = expected_cost(cv, fp_cost)
        ax.plot(
            cv["threshold"],
            cost / 1000,
            color=SERIES[i],
            ls=LINESTYLES[i],
            label=f"chi phí 1 báo nhầm = {fp_cost} EUR",
        )
        k = int(np.argmin(cost))
        ax.plot(cv["threshold"][k], cost[k] / 1000, "o", ms=8, color=SERIES[i], mec="white", mew=2)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0, 1.6 * cv["fraud_amount"][0] / 1000)  # cắt vùng "gắn cờ tất cả" (chi phí bùng nổ)
    ax.set_xlabel("Ngưỡng gắn cờ (thang log); chấm tròn = ngưỡng tối ưu")
    ax.set_ylabel("Chi phí kỳ vọng (nghìn EUR)")
    ax.set_title("Chi phí = tiền gian lận bỏ lọt + chi phí xử lý báo nhầm (validation)", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    files["cost"] = "figures/cost_curve.png"
    fig.savefig(out_dir.parent / files["cost"])
    plt.close(fig)
    return files


# ---------------------------------------------------------------------------
# Báo cáo Markdown
# ---------------------------------------------------------------------------
def _pct(x: float, d: int = 1) -> str:
    """Định dạng tỉ lệ thành chuỗi phần trăm."""
    return f"{100 * x:.{d}f}%"


def _overlap(a, b) -> bool:
    """True nếu hai khoảng tin cậy chồng lấp nhau."""
    return a[0] <= b[1] and b[0] <= a[1]


def conclusions(report: dict[str, Any]) -> list[str]:
    """Nhận xét suy ra từ số liệu (không viết cứng) để báo cáo đúng sau mỗi lần chạy lại."""
    out: list[str] = []
    res = report["models"]
    sup = [r for r in res if r["kind"] == "supervised"]
    uns = [r for r in res if r["kind"] == "unsupervised"]
    xgb_r = next((r for r in res if r["model"] == "XGBoost"), None)
    best = res[0]

    if sup and uns:
        bs, bu = max(sup, key=lambda r: r["pr_auc"]), max(uns, key=lambda r: r["pr_auc"])
        out.append(
            f"Mô hình có giám sát vượt xa không giám sát (PR-AUC {bs['pr_auc']:.3f} so với "
            f"{bu['pr_auc']:.3f}), dù ROC-AUC chỉ chênh {bs['roc_auc'] - bu['roc_auc']:.3f}: "
            "ROC-AUC gây hiểu lầm khi gian lận chỉ ~0,17%, nên PR-AUC là thước đo chính."
        )
    if xgb_r is not None and best is not xgb_r:
        if _overlap(best["pr_auc_ci95"], xgb_r["pr_auc_ci95"]):
            out.append(
                f"{best['model']} nhỉnh hơn XGBoost ({best['pr_auc']:.3f} so với {xgb_r['pr_auc']:.3f}) "
                "nhưng khoảng tin cậy chồng lấp, nên không có bằng chứng để đổi model production; "
                "XGBoost vẫn được ưu tiên vì suy luận nhanh hơn và có giải thích SHAP gốc."
            )
        else:
            out.append(
                f"{best['model']} tốt hơn XGBoost có ý nghĩa ({best['pr_auc']:.3f} so với "
                f"{xgb_r['pr_auc']:.3f}): nên tinh chỉnh siêu tham số XGBoost (độ sâu, "
                "min_child_weight) hoặc cân nhắc đổi mô hình production."
            )
    elif xgb_r is not None:
        out.append(f"XGBoost dẫn đầu (PR-AUC {xgb_r['pr_auc']:.3f}), khớp với lựa chọn production.")
    ab = report["imbalance_ablation"]
    if len(ab) > 1:
        base = ab[0]
        if all(_overlap(a["pr_auc_ci95"], base["pr_auc_ci95"]) for a in ab[1:]):
            worst = max(ab[1:], key=lambda a: a["brier"])
            out.append(
                "Trọng số lớp / undersampling không cải thiện PR-AUC có ý nghĩa nhưng làm xác suất kém "
                f"hiệu chỉnh hơn (Brier {base['brier']:.5f} → tới {worst['brier']:.5f}): giữ "
                "`scale_pos_weight = 1` và xử lý mất cân bằng ở bước chọn ngưỡng."
            )
    st = report["threshold_study"]["strategies"]
    cheapest = min(st, key=lambda r: r["cost"])
    n_va = report["data"]["splits"]["valid"]["n_fraud"]
    out.append(
        f"Trên test, chiến lược rẻ nhất là **{cheapest['strategy']}** ({cheapest['cost']:,.0f} EUR). "
        f"Validation chỉ có {n_va} gian lận nên ngưỡng chọn được nhạy với vài mẫu; khi có thêm dữ "
        "liệu production đã gán nhãn, cửa sổ validation dài hơn sẽ cho ngưỡng ổn định hơn."
    )
    return out


def write_report(cfg, report: dict[str, Any], out_path) -> None:
    """Ghi báo cáo Markdown so sánh mô hình và tối ưu FPR/TPR."""
    res = report["models"]
    best = res[0]
    prod = next(r for r in res if r["model"] == report["production_model"])
    st = report["threshold_study"]
    chosen = next(
        r for r in st["strategies"] if r["key"] == cfg["training"]["threshold"]["strategy"]
    )
    d = report["data"]
    fp_cost = cfg["training"]["threshold"]["fp_cost"]
    L: list[str] = []
    w = L.append
    w("# Báo cáo so sánh mô hình & tối ưu hóa FPR/TPR")
    w("")
    w(
        f"*Hệ thống Phát hiện Giao dịch Gian lận Tín dụng — sinh tự động lúc {report['generated_at']} "
        "bởi `make compare`*"
    )
    w("")
    w(
        "Dữ liệu: `creditcard.csv` được cấp: giao dịch thẻ của chủ thẻ châu Âu trong 2 ngày. "
        "Feature V1–V28 là thành phần PCA đã ẩn danh; chỉ `Time` và `Amount` (EUR) giữ nguyên."
    )
    w("")
    w("## 1. Tóm tắt")
    w("")
    w(
        f"- Bốn mô hình được so sánh trên cùng {d['n_total']:,} giao dịch (sau khi bỏ dòng trùng), "
        f"{d['n_fraud']} gian lận ({_pct(d['fraud_rate'], 3)}, mất cân bằng ~1:{d['imbalance_ratio']:.0f}), "
        "chia theo thời gian."
    )
    w(
        f"- **{best['model']}** tốt nhất: PR-AUC **{best['pr_auc']:.3f}** "
        f"(KTC 95% {best['pr_auc_ci95'][0]:.2f}–{best['pr_auc_ci95'][1]:.2f}), ROC-AUC {best['roc_auc']:.3f}, "
        f"TPR {_pct(best['operating_points']['0.001']['test_tpr'])} khi FPR được giới hạn ở 0,1%."
    )
    unsup = [r for r in res if r["kind"] == "unsupervised"]
    if unsup:
        u = max(unsup, key=lambda r: r["pr_auc"])
        w(
            f"- Mô hình không giám sát tốt nhất ({u['model']}) chỉ đạt PR-AUC {u['pr_auc']:.3f}: "
            'phát hiện được "bất thường" nhưng nhiều giao dịch bất thường lại hợp lệ.'
        )
    w(
        f"- Model production **{prod['model']}** (PR-AUC {prod['pr_auc']:.3f}) với "
        f"`threshold.strategy = {cfg['training']['threshold']['strategy']}`: "
        f"TPR **{_pct(chosen['tpr'])}**, FPR **{_pct(chosen['fpr'], 3)}** "
        f"({chosen['fp_per_10k']:.1f} báo nhầm / 10.000 giao dịch hợp lệ), precision {_pct(chosen['precision'])}, "
        f"chặn {_pct(chosen['amount_caught_ratio'])} giá trị gian lận."
    )
    if report.get("api_latency_ms_p50") is not None:
        w(
            f"- Độ trễ suy luận 1 giao dịch: {prod['model']} {prod['latency_ms_single']:.2f} ms; "
            f"toàn bộ API p50 ≈ {report['api_latency_ms_p50']} ms (yêu cầu < 50 ms)."
        )
    w("")
    w("## 2. Dữ liệu và thiết lập thí nghiệm")
    w("")
    w("| Tập | Số giao dịch | Số gian lận | Tỉ lệ gian lận | Khoảng thời gian (giờ) |")
    w("|---|---:|---:|---:|---|")
    for k, label in [("train", "Train"), ("valid", "Validation"), ("test", "Test")]:
        s = d["splits"][k]
        w(
            f"| {label} | {s['n']:,} | {s['n_fraud']} | {_pct(s['fraud_rate'], 3)} | "
            f"{s['start_hour']:.1f} → {s['end_hour']:.1f} |"
        )
    w("")
    w(
        f"- {len(MODEL_FEATURES)} feature: V1–V28, `log(1 + Amount)`, giờ trong ngày suy từ `Time` "
        "(cùng hàm biến đổi `features/transform.py` cho training và serving)."
    )
    w("- Chia theo thời gian (không xáo trộn) để mô phỏng đúng việc dự đoán tương lai.")
    w("- Ngưỡng luôn được chọn trên **validation** và đo trên **test**.")
    w(
        "- PR-AUC (AUPRC) là thước đo chính: với dữ liệu mất cân bằng "
        "nặng, ROC-AUC dễ cao giả tạo vì số giao dịch hợp lệ (TN) quá lớn."
    )
    w("")
    w("## 3. So sánh bốn mô hình")
    w("")
    w(
        "| Mô hình | Loại | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | TPR @ FPR 1% | Train (s) | Latency 1 GD (ms) |"
    )
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in res:
        op = r["operating_points"]
        kind = "Có giám sát" if r["kind"] == "supervised" else "Không giám sát"
        w(
            f"| {r['model']} | {kind} | **{r['pr_auc']:.3f}** | {r['pr_auc_ci95'][0]:.2f}–{r['pr_auc_ci95'][1]:.2f} | {r['roc_auc']:.3f} | "
            f"{_pct(op['0.001']['test_tpr'])} | {_pct(op['0.005']['test_tpr'])} | {_pct(op['0.01']['test_tpr'])} | "
            f"{r['train_seconds']:.1f} | {r['latency_ms_single']:.2f} |"
        )
    w("")
    w(
        "*TPR @ FPR x: ngưỡng chọn trên validation sao cho FPR ≤ x, sau đó đo TPR thực tế trên test. "
        f"KTC 95%: khoảng tin cậy bootstrap của PR-AUC (test chỉ có {d['splits']['test']['n_fraud']} "
        "gian lận); chênh lệch nằm trong KTC chồng lấp không có ý nghĩa thống kê.*"
    )
    w("")
    w("Tại ngưỡng tối ưu F1 (chọn trên validation):")
    w("")
    w("| Mô hình | Precision | Recall (TPR) | FPR | F1 | % giá trị gian lận chặn được |")
    w("|---|---:|---:|---:|---:|---:|")
    for r in res:
        m = r["best_f1"]
        w(
            f"| {r['model']} | {_pct(m['precision'])} | {_pct(m['recall'])} | {_pct(m['false_positive_rate'], 3)} | "
            f"{m['f1']:.3f} | {_pct(m['fraud_amount_caught_ratio'])} |"
        )
    w("")
    w(f"![ROC]({report['figures']['roc']})")
    w("")
    w(f"![Precision-Recall]({report['figures']['pr']})")
    w("")
    w("## 4. Xử lý mất cân bằng lớp (XGBoost)")
    w("")
    w(
        "| Chiến lược | Số mẫu train | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | Brier | Điểm TB giao dịch hợp lệ |"
    )
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in report["imbalance_ablation"]:
        w(
            f"| {a['strategy']} | {a['n_train']:,} | {a['pr_auc']:.3f} | {a['pr_auc_ci95'][0]:.2f}–{a['pr_auc_ci95'][1]:.2f} | {a['roc_auc']:.3f} | "
            f"{_pct(a['tpr_at_fpr_0.001'])} | {_pct(a['tpr_at_fpr_0.005'])} | {a['brier']:.5f} | {a['mean_score_legit']:.5f} |"
        )
    w("")
    ab = report["imbalance_ablation"]
    base = ab[0]
    for a in ab[1:]:
        delta = a["pr_auc"] - base["pr_auc"]
        w(
            f"- **{a['strategy']}**: PR-AUC {delta:+.3f} so với không xử lý"
            + (
                " (khoảng tin cậy chồng lấp → không khác biệt có ý nghĩa)"
                if _overlap(a["pr_auc_ci95"], base["pr_auc_ci95"])
                else ""
            )
            + f"; điểm trung bình của giao dịch hợp lệ {base['mean_score_legit']:.5f} → "
            f"{a['mean_score_legit']:.5f} (×{a['mean_score_legit'] / max(base['mean_score_legit'], 1e-12):.1f})."
        )
    w(
        "- Điểm số bị phóng đại thì ngưỡng DECLINE cố định (0,9) mất ý nghĩa nếu không hiệu chỉnh lại "
        "xác suất; production giữ `scale_pos_weight = 1` và xử lý mất cân bằng ở **bước chọn ngưỡng** "
        "(mục 5) cùng PR-AUC làm metric early-stopping."
    )
    w("")
    w(f"## 5. Tối ưu hóa FPR/TPR (model production: {prod['model']})")
    w("")
    w("### 5.1 Các chiến lược chọn ngưỡng")
    w("")
    w(
        "| Chiến lược (chọn trên validation) | Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | Cảnh báo / ngày | % giá trị chặn | Chi phí test (EUR) |"
    )
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in st["strategies"]:
        mark = " ✅" if r is chosen else ""
        w(
            f"| {r['strategy']}{mark} | {r['threshold']:.3f} | {_pct(r['tpr'])} | {_pct(r['fpr'], 3)} | "
            f"{_pct(r['precision'])} | {r['fp_per_10k']:.1f} | {r['alerts_per_day']:.1f} | "
            f"{_pct(r['amount_caught_ratio'])} | {r['cost']:,.0f} |"
        )
    w("")
    w(
        f"Chi phí = tiền gian lận bị bỏ lọt + {fp_cost:.0f} EUR × số báo nhầm (chi phí review + phiền hà "
        "khách hàng). ✅ = cấu hình đang dùng trong production."
    )
    w("")
    w(f"![Threshold trade-off]({report['figures']['tradeoff']})")
    w("")
    w("### 5.2 Bảng điểm vận hành theo ngưỡng (test)")
    w("")
    w("| Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | % giá trị chặn |")
    w("|---:|---:|---:|---:|---:|---:|")
    for g in st["threshold_grid"]:
        w(
            f"| {g['threshold']:.2f} | {_pct(g['tpr'])} | {_pct(g['fpr'], 3)} | {_pct(g['precision'])} | "
            f"{g['fp_per_10k']:.1f} | {_pct(g['amount_caught_ratio'])} |"
        )
    w("")
    w("### 5.3 Độ nhạy theo chi phí của một báo nhầm")
    w("")
    w("| Chi phí 1 báo nhầm (EUR) | Ngưỡng tối ưu | TPR | FPR | Precision |")
    w("|---:|---:|---:|---:|---:|")
    for s in st["cost_sensitivity"]:
        w(
            f"| {s['fp_cost']} | {s['threshold']:.3f} | {_pct(s['tpr'])} | {_pct(s['fpr'], 3)} | {_pct(s['precision'])} |"
        )
    w("")
    w(f"![Cost curve]({report['figures']['cost']})")
    w("")
    if report.get("latency_benchmarks"):
        w("## 6. Độ trễ của service (yêu cầu < 50 ms)")
        w("")
        w(
            "Đo bằng `scripts/benchmark_latency.py`: request HTTP thật tới `/v1/predict` "
            "(biến đổi feature + XGBoost + SHAP), client chạy trên cùng máy."
        )
        w("")
        w(
            "| Client đồng thời | Worker | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server p99 (ms) | Đạt < 50 ms (p99) |"
        )
        w("|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for b in report["latency_benchmarks"]:
            c, sv = b["client_roundtrip_ms"], b["server_processing_ms"]
            w(
                f"| {b['concurrency']} | {b.get('server_workers', 1)} | {b['throughput_rps']:.0f} | {c['p50']:.1f} | "
                f"{c['p95']:.1f} | {c['p99']:.1f} | {sv['p99']:.1f} | {'✅' if b['slo_met'] else '❌'} |"
            )
        w("")
    w("## 7. Kết luận & khuyến nghị cấu hình")
    w("")
    for line in conclusions(report):
        w(f"- {line}")
    w(
        "- **Hai ngưỡng:** `REVIEW` theo chiến lược tối thiểu chi phí (hoặc FPR mục tiêu nếu đội review "
        "có năng lực giới hạn); `DECLINE` ở 0,9 để chỉ tự động từ chối các ca gần như chắc chắn. "
        "Khi chi phí báo nhầm thay đổi, dịch ngưỡng theo bảng 5.3: chỉ cần sửa `configs/config.yaml` và retrain."
    )
    w(
        "- Theo dõi TPR/FPR thực tế từ nhãn phản hồi (`/v1/feedback`); auto-retrain khi recall < "
        f"{_pct(cfg['monitoring']['retrain']['min_recall'], 0)} hoặc FPR > {_pct(cfg['monitoring']['retrain']['max_fpr'], 0)}."
    )
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
def build_data(cfg, df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ma trận feature + nhãn cho 3 tập (chia theo thời gian) và thống kê mô tả."""
    tcfg = cfg["training"]
    tr, va, te = time_split(df, tcfg["valid_fraction"], tcfg["test_fraction"])
    data = {
        "X_tr": build_model_frame(tr).to_numpy(),
        "X_va": build_model_frame(va).to_numpy(),
        "X_te": build_model_frame(te).to_numpy(),
        "y_tr": tr["Class"].to_numpy(),
        "y_va": va["Class"].to_numpy(),
        "y_te": te["Class"].to_numpy(),
        "a_va": va["Amount"].to_numpy(),
        "a_te": te["Amount"].to_numpy(),
        "test_days": max((te.Time.max() - te.Time.min()) / 86400, 1e-9),
    }

    def info(part: pd.DataFrame) -> dict[str, Any]:
        """Thống kê số giao dịch, số gian lận và khoảng thời gian của một tập."""
        return {
            "n": int(len(part)),
            "n_fraud": int(part.Class.sum()),
            "fraud_rate": float(part.Class.mean()),
            "start_hour": float(part.Time.min() / 3600),
            "end_hour": float(part.Time.max() / 3600),
        }

    meta = {
        "n_total": int(len(df)),
        "n_fraud": int(df.Class.sum()),
        "fraud_rate": float(df.Class.mean()),
        "imbalance_ratio": float((df.Class == 0).sum() / max(df.Class.sum(), 1)),
        "splits": {"train": info(tr), "valid": info(va), "test": info(te)},
    }
    return data, meta


def run() -> dict[str, Any]:
    """Chạy toàn bộ so sánh mô hình và ghi báo cáo, biểu đồ, JSON kết quả."""
    cfg = load_config()
    # So sánh trên bộ dữ liệu gốc (không gồm dữ liệu production) để kết quả tái lập được
    df = load_base(cfg)
    data, meta = build_data(cfg, df)
    log.info(
        "creditcard.csv: %d giao dịch, %d gian lận (test %d)",
        meta["n_total"],
        meta["n_fraud"],
        meta["splits"]["test"]["n_fraud"],
    )

    models = []
    for fit in [
        lambda: fit_xgboost(cfg, data["X_tr"], data["y_tr"], data["X_va"], data["y_va"]),
        lambda: fit_random_forest(cfg, data["X_tr"], data["y_tr"]),
        lambda: fit_isolation_forest(cfg, data["X_tr"]),
        lambda: fit_autoencoder(cfg, data["X_tr"], data["y_tr"]),
    ]:
        r = assess(cfg, fit(), data)
        log.info(
            "%-17s PR-AUC=%.4f ROC-AUC=%.4f train=%.1fs latency=%.2fms",
            r["model"],
            r["pr_auc"],
            r["roc_auc"],
            r["train_seconds"],
            r["latency_ms_single"],
        )
        models.append(r)
    models.sort(key=lambda r: -r["pr_auc"])

    prod = next(r for r in models if r["model"] == "XGBoost")
    study = threshold_study(cfg, prod["_scores"], data)
    ablation = imbalance_ablation(cfg, data)

    out_dir = cfg.path("reports")
    figures = make_figures(models, study, data, out_dir / "figures", prod)
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": cfg["paths"]["dataset"],
        "features": MODEL_FEATURES,
        "data": meta,
        "models": models,
        "production_model": prod["model"],
        "threshold_study": study,
        "imbalance_ablation": ablation,
        "figures": figures,
    }
    benches = sorted(
        (json.loads(f.read_text()) for f in (out_dir / "latency").glob("benchmark_c*.json")),
        key=lambda b: b["concurrency"],
    )
    report["latency_benchmarks"] = benches
    if benches:
        report["api_latency_ms_p50"] = benches[0]["client_roundtrip_ms"]["p50"]
    write_report(cfg, report, out_dir / "BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md")
    clean = {**report, "models": [{k: v for k, v in r.items() if k != "_scores"} for r in models]}
    (out_dir / "model_comparison.json").write_text(
        json.dumps(clean, indent=2, ensure_ascii=False, default=float)
    )
    log.info("Báo cáo: %s", out_dir / "BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    run()
