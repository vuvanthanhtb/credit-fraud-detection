# Kiểm chứng Model Drift & Auto-retraining

*Chạy bằng `scripts/demo_auto_retrain.py` lúc 2026-12-11T07:33 UTC trên API thật (Feast + Redis + FastAPI).*

## Kịch bản

1. **Pha 1 — Bình thường:** phát lại traffic thật của tuần trước + vài vụ chiếm đoạt thẻ đã biết; nhãn gian lận gửi về qua `/v1/feedback`.
2. **Pha 2 — Kiểu gian lận mới:** *card testing* (chuỗi giao dịch nhỏ 1–6 USD, online, vị trí gần nhà nạn nhân) — chưa từng có trong dữ liệu huấn luyện.
3. Monitor (`run_pipeline.py --steps monitor`) đánh giá drift + hiệu năng thực tế và tự quyết định.
4. **Pha 3 — Sau retrain:** đợt card testing mới trên các nạn nhân khác.

## Kết quả

| | Pha 1 (bình thường) | Pha 2 (gian lận mới) | Pha 3 (sau retrain) |
|---|---|---|---|
| Model phục vụ | `v20261211_073151` | `v20261211_073151` | `v20261211_073455` |
| Tỉ lệ bắt gian lận đã biết (takeover) | 100.0% (29 GD) | 100.0% (7 GD) | 83.3% (6 GD) |
| Tỉ lệ bắt **card testing** | — | 0.0% (51 GD) | **96.7% (61 GD)** |
| Tỉ lệ gắn cờ giao dịch hợp lệ | 1.4% (800 GD) | 1.8% (400 GD) | 0.8% (400 GD) |

## Quyết định của monitor

| Lần kiểm tra | TPR thực tế | FPR thực tế | Số nhãn gian lận | Retrain? | Lý do |
|---|---:|---:|---:|:---:|---|
| Sau pha 1 | 1.000 | 0.0138 | 29 | Không | — |
| Sau pha 2 | 0.414 | 0.0150 | 87 | ✅ | model drift: TPR thực tế 0.414 < 0.6 |

- Sau pha 1: drift `drift` với 2 feature vượt ngưỡng PSI, score PSI 0.113 — dưới ngưỡng chính sách nên **không retrain** (tránh retrain thừa).
- Auto-retrain: `ingest → features → apply → train → materialize`; promote `v20261211_073151` → `v20261211_073455`.
- API (mọi worker) tự chuyển sang model mới sau **7 giây**, không restart, không downtime.

## Cơ chế

- **Data drift:** PSI từng feature so với phân phối lúc train (`monitoring/drift.py`).
- **Prediction drift:** PSI của phân phối score.
- **Model/concept drift:** TPR/FPR thực tế tính từ nhãn phản hồi (`monitoring/retrain_policy.py`).
- **Vòng phản hồi:** giao dịch production + nhãn được nạp lại vào dữ liệu huấn luyện (`data/ingest.py`).
- **Refit:** đánh giá trên holdout theo thời gian (quality gate, champion/challenger), sau đó train lại trên toàn bộ dữ liệu để học cả mẫu gian lận mới nhất.
- **Cooldown** giữa hai lần retrain; **API watcher** tự nạp model khi production pointer thay đổi.
