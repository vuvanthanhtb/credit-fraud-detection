"""Kịch bản kiểm chứng Model Drift & Auto-retraining end-to-end (cần API đang chạy).

  Pha 1  Traffic bình thường (+ nhãn phản hồi)      -> monitor: KHÔNG được retrain
  Pha 2  Xuất hiện kiểu gian lận mới (card testing)  -> model cũ bỏ lọt -> monitor tự retrain
  Pha 3  Đợt card testing mới (user khác)            -> model mới (API tự nạp) phải bắt được

Kết quả: reports/auto_retrain_demo.md (+ .json)

  python scripts/demo_auto_retrain.py
Cảnh báo: xoá log giám sát và Redis DB velocity/cache (serving.redis_db) để bắt đầu sạch.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import redis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipelines"))
sys.path.insert(0, str(ROOT / "scripts"))

from simulate_traffic import simulate  # noqa: E402

import run_pipeline  # noqa: E402
from fraud_detection.config import load_config  # noqa: E402
from fraud_detection.features.realtime import VelocityStore  # noqa: E402
from fraud_detection.monitoring import retrain_policy  # noqa: E402

log = logging.getLogger("demo")
URL = "http://localhost:8000"


def serving_version() -> str:
    return httpx.get(f"{URL}/ready", timeout=5).json()["model_version"]


def wait_for_version(version: str, timeout: int = 180) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if serving_version() == version:
            return time.time() - t0
        time.sleep(2)
    raise TimeoutError(f"API chưa chuyển sang {version} sau {timeout}s")


def reset(cfg) -> None:
    for key in ("prediction_log", "feedback_log", "retrain_state", "drift_report"):
        cfg.path(key).unlink(missing_ok=True)
    client = redis.Redis(host=cfg.redis_host, port=cfg.redis_port, db=cfg["serving"]["redis_db"])
    client.flushdb()
    # Traffic pha 1 là replay tuần trước (+7 ngày) -> lịch sử velocity cũng phải là 24h đi trước
    # cửa sổ replay (dịch +7 ngày), để chuỗi giao dịch của từng khách hàng liền mạch.
    tx = pd.read_parquet(cfg.path("raw_data"))
    last, week = tx["event_timestamp"].max(), pd.Timedelta(days=7)
    prev = tx[
        (tx["event_timestamp"] > last - week - pd.Timedelta(days=1))
        & (tx["event_timestamp"] <= last - week)
    ].copy()
    prev["event_timestamp"] += week
    prev["transaction_id"] = "BF-" + prev["transaction_id"]
    VelocityStore(client, cfg["serving"]["velocity_window_seconds"]).backfill(prev, now=last)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s"
    )
    logging.getLogger("feast").setLevel(logging.WARNING)
    cfg = load_config()
    reset(cfg)
    v0 = serving_version()
    result: dict = {"started_at": datetime.now(timezone.utc).isoformat(), "initial_version": v0}

    log.info("PHA 1: traffic bình thường")
    result["phase1_traffic"] = simulate(URL, n=800, fraud_bursts=6, seed=101, verbose=False)
    check1 = retrain_policy.check()
    result["phase1_monitor"] = {
        "live_performance": check1["live_performance"],
        "decision": check1["decision"],
        "drift_status": check1["status"],
        "n_feature_alerts": len(check1.get("alerts", {})),
        "score_psi": check1.get("score_psi"),
    }

    log.info("PHA 2: kiểu gian lận mới (card testing)")
    result["phase2_traffic"] = simulate(
        URL, n=400, fraud_bursts=2, card_testing=8, seed=202, verbose=False
    )
    run_pipeline.step_monitor()  # tự quyết định & retrain
    state = retrain_policy.read_state(cfg.path("retrain_state"))
    check2 = json.loads(cfg.path("drift_report").read_text())
    result["phase2_monitor"] = {
        "live_performance": check2["live_performance"],
        "decision": check2["decision"],
        "retrain_state": state,
    }
    v1 = state.get("production_version", v0)
    result["switch_seconds"] = wait_for_version(v1) if state.get("promoted") else None
    result["new_version"] = serving_version()

    log.info("PHA 3: đợt card testing mới, model %s", result["new_version"])
    result["phase3_traffic"] = simulate(
        URL, n=400, fraud_bursts=2, card_testing=8, seed=303, verbose=False
    )

    out = cfg.path("reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "auto_retrain_demo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_markdown(result, out / "auto_retrain_demo.md")
    log.info("Đã ghi %s", out / "auto_retrain_demo.md")


def _rate(phase: dict, kind: str) -> str:
    return f"{phase[kind]['flagged_ratio']:.1%} ({phase[kind]['n']} GD)" if kind in phase else "—"


def write_markdown(r: dict, path: Path) -> None:
    p1, p2 = r["phase1_monitor"], r["phase2_monitor"]
    lp1, lp2 = p1["live_performance"], p2["live_performance"]
    st = p2["retrain_state"]

    def f(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"

    lines = [
        "# Kiểm chứng Model Drift & Auto-retraining",
        "",
        f"*Chạy bằng `scripts/demo_auto_retrain.py` lúc {r['started_at'][:16]} UTC trên API thật "
        "(Feast + Redis + FastAPI).*",
        "",
        "## Kịch bản",
        "",
        "1. **Pha 1 — Bình thường:** phát lại traffic thật của tuần trước + vài vụ chiếm đoạt thẻ đã biết; "
        "nhãn gian lận gửi về qua `/v1/feedback`.",
        "2. **Pha 2 — Kiểu gian lận mới:** *card testing* (chuỗi giao dịch nhỏ 1–6 USD, online, "
        "vị trí gần nhà nạn nhân) — chưa từng có trong dữ liệu huấn luyện.",
        "3. Monitor (`run_pipeline.py --steps monitor`) đánh giá drift + hiệu năng thực tế và tự quyết định.",
        "4. **Pha 3 — Sau retrain:** đợt card testing mới trên các nạn nhân khác.",
        "",
        "## Kết quả",
        "",
        "| | Pha 1 (bình thường) | Pha 2 (gian lận mới) | Pha 3 (sau retrain) |",
        "|---|---|---|---|",
        f"| Model phục vụ | `{r['initial_version']}` | `{r['initial_version']}` | `{r['new_version']}` |",
        f"| Tỉ lệ bắt gian lận đã biết (takeover) | {_rate(r['phase1_traffic'], 'fraud')} | "
        f"{_rate(r['phase2_traffic'], 'fraud')} | {_rate(r['phase3_traffic'], 'fraud')} |",
        f"| Tỉ lệ bắt **card testing** | — | {_rate(r['phase2_traffic'], 'card_testing')} | "
        f"**{_rate(r['phase3_traffic'], 'card_testing')}** |",
        f"| Tỉ lệ gắn cờ giao dịch hợp lệ | {_rate(r['phase1_traffic'], 'legit')} | "
        f"{_rate(r['phase2_traffic'], 'legit')} | {_rate(r['phase3_traffic'], 'legit')} |",
        "",
        "## Quyết định của monitor",
        "",
        "| Lần kiểm tra | TPR thực tế | FPR thực tế | Số nhãn gian lận | Retrain? | Lý do |",
        "|---|---:|---:|---:|:---:|---|",
        f"| Sau pha 1 | {f(lp1['tpr'])} | {f(lp1['fpr'], 4)} | {lp1['n_fraud_labeled']} | "
        f"{'✅' if p1['decision']['retrain'] else 'Không'} | {'; '.join(p1['decision']['reasons']) or '—'} |",
        f"| Sau pha 2 | {f(lp2['tpr'])} | {f(lp2['fpr'], 4)} | {lp2['n_fraud_labeled']} | "
        f"{'✅' if p2['decision']['retrain'] else 'Không'} | {'; '.join(p2['decision']['reasons']) or '—'} |",
        "",
        f"- Sau pha 1: drift `{p1['drift_status']}` với {p1['n_feature_alerts']} feature vượt ngưỡng PSI, "
        f"score PSI {f(p1['score_psi'])} — dưới ngưỡng chính sách nên **không retrain** (tránh retrain thừa).",
    ]
    if st:
        lines += [
            f"- Auto-retrain: `ingest → features → apply → train → materialize`; "
            f"{'promote' if st.get('promoted') else 'không promote'} "
            f"`{st.get('previous_version')}` → `{st.get('production_version')}`.",
            f"- API (mọi worker) tự chuyển sang model mới sau **{r['switch_seconds']:.0f} giây**, "
            "không restart, không downtime."
            if r.get("switch_seconds") is not None
            else "- Model mới không qua quality gate nên production giữ nguyên.",
        ]
    lines += [
        "",
        "## Cơ chế",
        "",
        "- **Data drift:** PSI từng feature so với phân phối lúc train (`monitoring/drift.py`).",
        "- **Prediction drift:** PSI của phân phối score.",
        "- **Model/concept drift:** TPR/FPR thực tế tính từ nhãn phản hồi (`monitoring/retrain_policy.py`).",
        "- **Vòng phản hồi:** giao dịch production + nhãn được nạp lại vào dữ liệu huấn luyện (`data/ingest.py`).",
        "- **Refit:** đánh giá trên holdout theo thời gian (quality gate, champion/challenger), sau đó train lại "
        "trên toàn bộ dữ liệu để học cả mẫu gian lận mới nhất.",
        "- **Cooldown** giữa hai lần retrain; **API watcher** tự nạp model khi production pointer thay đổi.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
