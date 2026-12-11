"""Training pipeline: Feast (point-in-time) -> feature velocity -> XGBoost -> đánh giá
-> quality gate (so champion/challenger) -> lưu registry -> promote.

Chạy: python -m fraud_detection.training.train [--no-promote]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

import fraud_detection
from fraud_detection.config import load_config
from fraud_detection.features.realtime import compute_velocity_offline
from fraud_detection.features.store import feature_service_name, get_historical_features
from fraud_detection.features.transform import MODEL_FEATURES, build_model_frame
from fraud_detection.monitoring.drift import build_reference
from fraud_detection.training.evaluate import evaluate, select_threshold
from fraud_detection.training.registry import ModelRegistry

log = logging.getLogger(__name__)


def build_training_frame(cfg) -> pd.DataFrame:
    tx = pd.read_parquet(cfg.path("raw_data"))
    t0 = time.perf_counter()
    velocity = compute_velocity_offline(tx, cfg["serving"]["velocity_window_seconds"])
    log.info("Velocity features (offline replay): %.1fs", time.perf_counter() - t0)

    # Chỉ gửi các khóa entity + timestamp (duy nhất) cho Feast: nhanh hơn và tránh việc Feast
    # gộp/loại các dòng trùng khóa. Kết quả được ghép ngược lại theo khóa (left join).
    keys = ["user_id", "merchant_id", "event_timestamp"]
    t0 = time.perf_counter()
    entity_df = tx[keys].drop_duplicates()
    hist = get_historical_features(entity_df).drop_duplicates(keys)
    hist["event_timestamp"] = pd.to_datetime(hist["event_timestamp"], utc=True)
    log.info("Feast get_historical_features: %d dòng, %.1fs", len(hist), time.perf_counter() - t0)

    df = tx.join(velocity).merge(hist, on=keys, how="left", validate="many_to_one")
    assert len(df) == len(tx)
    return df.sort_values("event_timestamp").reset_index(drop=True)


def load_training_frame(cfg, refresh: bool = False) -> pd.DataFrame:
    """Training frame có cache: chỉ build lại khi dữ liệu thô / feature mới hơn bản cache."""
    cache = cfg.path("training_frame")
    sources = [cfg.path("raw_data"), *cfg.path("feature_dir").glob("*.parquet")]
    newest_source = max(p.stat().st_mtime for p in sources if p.exists())
    if not refresh and cache.exists() and cache.stat().st_mtime > newest_source:
        log.info("Dùng training frame cache: %s", cache)
        return pd.read_parquet(cache)
    df = build_training_frame(cfg)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def threshold_for(cfg, y_valid, valid_scores, valid_amounts) -> float:
    t = cfg["training"]["threshold"]
    return select_threshold(
        y_valid,
        valid_scores,
        strategy=t["strategy"],
        amounts=valid_amounts,
        target_fpr=t["target_fpr"],
        target_recall=t["target_recall"],
        fp_cost=t["fp_cost"],
    )


def time_split(df: pd.DataFrame, valid_frac: float, test_frac: float):
    """Chia theo thời gian (không shuffle) để mô phỏng đúng việc dự đoán tương lai."""
    n = len(df)
    i_valid = int(n * (1 - valid_frac - test_frac))
    i_test = int(n * (1 - test_frac))
    return df.iloc[:i_valid], df.iloc[i_valid:i_test], df.iloc[i_test:]


def split_new_window(df, train_df, valid_df, test_df, registry, min_positives: int):
    """Xử lý "cửa sổ dữ liệu mới" (giao dịch mới hơn lúc champion được train).

    Chia theo thời gian đẩy toàn bộ dữ liệu mới nhất vào tập test: nếu một kiểu gian lận mới
    vừa xuất hiện, challenger không bao giờ được học nó. Vì vậy cửa sổ mới được chia THEO NHÓM
    KHÁCH HÀNG (băm user_id): nhóm A đưa vào train, nhóm B giữ lại làm tập so sánh
    champion/challenger. Không rò rỉ: một nạn nhân chỉ nằm ở một phía.

    Trả về (train_df, valid_df, test_df, info) với info["holdout_ids"] = transaction_id của nhóm B.
    """
    info: dict = {"applied": False}
    version = registry.production_version()
    if version is None:
        return train_df, valid_df, test_df, info
    trained_until = registry.load(version).metadata.get("trained_until")
    if not trained_until:
        return train_df, valid_df, test_df, info
    new = df[df["event_timestamp"] > pd.Timestamp(trained_until)]
    if int(new["is_fraud"].sum()) < 2 * min_positives:
        info["reason"] = f"cửa sổ mới chỉ có {int(new['is_fraud'].sum())} gian lận"
        return train_df, valid_df, test_df, info
    bucket = pd.util.hash_array(new["user_id"].to_numpy()) % 2
    learn_ids = set(new.loc[bucket == 0, "transaction_id"])
    holdout_ids = set(new.loc[bucket == 1, "transaction_id"])
    learn = df[df["transaction_id"].isin(learn_ids)]
    train_df = pd.concat([train_df[~train_df["transaction_id"].isin(learn_ids)], learn])
    valid_df = valid_df[~valid_df["transaction_id"].isin(learn_ids)]
    test_df = test_df[~test_df["transaction_id"].isin(learn_ids)]
    info = {
        "applied": True,
        "trained_until": trained_until,
        "n_new": len(new),
        "n_learn": len(learn_ids),
        "n_learn_fraud": int(learn["is_fraud"].sum()),
        "n_holdout": len(holdout_ids),
        "holdout_ids": holdout_ids,
    }
    log.info(
        "Cửa sổ dữ liệu mới (> %s): %d GD -> %d vào train (%d gian lận), %d giữ lại để so sánh",
        trained_until,
        len(new),
        len(learn_ids),
        info["n_learn_fraud"],
        len(holdout_ids),
    )
    return train_df, valid_df, test_df, info


def train(promote: bool = True) -> dict:
    cfg = load_config()
    tcfg = cfg["training"]
    registry = ModelRegistry(cfg.path("model_registry"))

    df = load_training_frame(cfg)
    train_df, valid_df, test_df = time_split(df, tcfg["valid_fraction"], tcfg["test_fraction"])
    train_df, valid_df, test_df, new_split = split_new_window(
        df, train_df, valid_df, test_df, registry, tcfg["promotion"]["min_oos_positives"]
    )
    X_train, X_valid, X_test = (build_model_frame(d) for d in (train_df, valid_df, test_df))
    y_train, y_valid, y_test = (d["is_fraud"].to_numpy() for d in (train_df, valid_df, test_df))
    log.info(
        "Split theo thời gian: train=%d (fraud %.3f%%) valid=%d test=%d",
        len(X_train),
        100 * y_train.mean(),
        len(X_valid),
        len(X_test),
    )

    params = dict(tcfg["xgboost"])
    early_stopping = params.pop("early_stopping_rounds")
    spw = params.pop("scale_pos_weight", 1.0)
    scale_pos_weight = (
        float((y_train == 0).sum() / max((y_train == 1).sum(), 1)) if spw == "auto" else float(spw)
    )
    model = xgb.XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=early_stopping,
        random_state=cfg["project"]["seed"],
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    log.info("XGBoost: best_iteration=%d, %.1fs", model.best_iteration, time.perf_counter() - t0)

    valid_scores = model.predict_proba(X_valid)[:, 1]
    threshold = threshold_for(cfg, y_valid, valid_scores, valid_df["amount"].to_numpy())
    test_scores = model.predict_proba(X_test)[:, 1]
    metrics = {
        "valid": evaluate(y_valid, valid_scores, threshold),
        "test": evaluate(y_test, test_scores, threshold, test_df["amount"].to_numpy()),
    }
    log.info("Test metrics: %s", json.dumps({k: round(v, 4) for k, v in metrics["test"].items()}))

    # ---------------------------------------------------------- quality gate
    gate = tcfg["promotion"]
    floor_failures = []
    if metrics["test"]["pr_auc"] < gate["min_pr_auc"]:
        floor_failures.append(f"pr_auc {metrics['test']['pr_auc']:.4f} < {gate['min_pr_auc']}")
    if metrics["test"]["recall"] < gate["min_recall_at_threshold"]:
        floor_failures.append(
            f"recall {metrics['test']['recall']:.4f} < {gate['min_recall_at_threshold']}"
        )
    reasons: list[str] = []
    gate_notes: list[str] = []

    champion = None
    if registry.production_version():
        champ = registry.load()
        # Champion (đã refit) từng thấy dữ liệu cũ -> chỉ so trên giao dịch MỚI mà CẢ HAI chưa
        # từng thấy (nhóm khách hàng B của cửa sổ mới), nếu không phép so sánh thiên vị champion.
        if new_split["applied"]:
            oos = test_df["transaction_id"].isin(new_split["holdout_ids"]).to_numpy()
        elif champ.metadata.get("trained_until"):
            oos = (
                test_df["event_timestamp"] > pd.Timestamp(champ.metadata["trained_until"])
            ).to_numpy()
        else:
            oos = np.ones(len(test_df), bool)
        n_pos = int(y_test[oos].sum())
        if champ.features != MODEL_FEATURES:
            gate_notes.append(f"champion {champ.version} dùng bộ feature khác: bỏ qua so sánh")
        elif n_pos < gate["min_oos_positives"]:
            gate_notes.append(
                f"chỉ {n_pos} gian lận mới hơn champion (< {gate['min_oos_positives']}): "
                "bỏ qua so sánh champion"
            )
        else:
            champ_scores = champ.booster.predict(xgb.DMatrix(X_test[oos][champ.features]))
            champion = evaluate(y_test[oos], champ_scores, champ.threshold)
            challenger_oos = evaluate(y_test[oos], test_scores[oos], threshold)
            champion.update(version=champ.version, n_oos=int(oos.sum()), n_oos_fraud=n_pos)
            champion["challenger_pr_auc"] = challenger_oos["pr_auc"]
            log.info(
                "Champion %s vs challenger trên %d GD mới (%d gian lận): PR-AUC %.4f vs %.4f",
                champ.version,
                oos.sum(),
                n_pos,
                champion["pr_auc"],
                challenger_oos["pr_auc"],
            )
            if challenger_oos["pr_auc"] < champion["pr_auc"] - gate["max_regression"]:
                reasons.append(
                    f"kém champion {champ.version} trên dữ liệu mới: "
                    f"{challenger_oos['pr_auc']:.4f} < {champion['pr_auc']:.4f} "
                    f"- {gate['max_regression']}"
                )
            if champion["pr_auc"] < gate["min_pr_auc"] and floor_failures:
                # Champion cũng không đạt ngưỡng trên dữ liệu mới => dữ liệu đã thay đổi (kiểu
                # gian lận mới). Chặn retrain lúc này sẽ giữ lại model kém hơn -> miễn ngưỡng
                # tuyệt đối, chỉ yêu cầu không kém champion.
                gate_notes.append(
                    f"champion chỉ đạt PR-AUC {champion['pr_auc']:.4f} trên dữ liệu mới: "
                    "miễn ngưỡng tuyệt đối (" + "; ".join(floor_failures) + ")"
                )
                floor_failures = []
    reasons = floor_failures + reasons
    for note in gate_notes:
        log.info("Quality gate: %s", note)

    # ---------------------------------------------------------- refit
    # Chia theo thời gian khiến dữ liệu MỚI NHẤT (kiểu gian lận mới từ feedback) luôn nằm ở
    # tập test. Sau khi đã đánh giá trung thực trên holdout, refit trên toàn bộ dữ liệu với số
    # cây đã chọn để model production học được cả các mẫu hình mới nhất.
    n_trees = model.best_iteration + 1
    refit = bool(tcfg.get("refit_on_full_data", False) and not reasons)
    if refit:
        t0 = time.perf_counter()
        final = xgb.XGBClassifier(
            **{**params, "n_estimators": n_trees},
            scale_pos_weight=scale_pos_weight,
            random_state=cfg["project"]["seed"],
            n_jobs=-1,
        )
        final.fit(pd.concat([X_train, X_valid, X_test]), np.concatenate([y_train, y_valid, y_test]))
        booster = final.get_booster()
        log.info(
            "Refit trên toàn bộ %d giao dịch (%d cây): %.1fs",
            len(df),
            n_trees,
            time.perf_counter() - t0,
        )
    else:
        # Chỉ giữ các cây tới best_iteration -> Booster.predict khi serving khớp với lúc đánh giá
        booster = model.get_booster()[:n_trees]

    # ---------------------------------------------------------- registry
    version = registry.new_version()
    importance = booster.get_score(importance_type="gain")
    metadata = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_version": fraud_detection.__version__,
        "algorithm": "xgboost",
        "xgboost_version": xgb.__version__,
        "features": MODEL_FEATURES,
        "feature_service": feature_service_name(),
        "threshold": threshold,
        "threshold_strategy": dict(cfg["training"]["threshold"]),
        "refit_on_full_data": refit,
        # mốc dữ liệu mới nhất model đã thấy -> dùng cho so sánh champion/challenger lần sau
        "trained_until": str(
            df["event_timestamp"].max() if refit else train_df["event_timestamp"].max()
        ),
        "params": {
            **params,
            "scale_pos_weight": scale_pos_weight,
            "best_iteration": model.best_iteration,
        },
        "data": {
            "train_window": [
                str(train_df.event_timestamp.min()),
                str(train_df.event_timestamp.max()),
            ],
            "valid_window": [
                str(valid_df.event_timestamp.min()),
                str(valid_df.event_timestamp.max()),
            ],
            "test_window": [str(test_df.event_timestamp.min()), str(test_df.event_timestamp.max())],
            "n_train": len(train_df),
        },
        "metrics": metrics,
        "champion_metrics": champion,
        "feature_importance_gain": dict(sorted(importance.items(), key=lambda kv: -kv[1])),
        "quality_gate": {"passed": not reasons, "reasons": reasons, "notes": gate_notes},
        "new_window_split": {k: v for k, v in new_split.items() if k != "holdout_ids"},
    }
    reference = build_reference(X_test, test_scores, cfg["monitoring"]["psi_bins"])
    path = registry.save(version, booster, metadata, reference)
    log.info("Đã lưu model %s -> %s", version, path)

    if reasons:
        log.warning("Quality gate KHÔNG đạt, không promote: %s", "; ".join(reasons))
    elif promote:
        registry.promote(version, reason=f"pr_auc={metrics['test']['pr_auc']:.4f}")
        log.info("Đã promote %s lên production", version)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-promote", action="store_true", help="chỉ train + đăng ký, không promote"
    )
    args = parser.parse_args()
    train(promote=not args.no_promote)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
