# Hệ thống Phát hiện Giao dịch Gian lận Tín dụng

Service chấm điểm gian lận thẻ tín dụng **thời gian thực**, xây dựng theo quy trình **MLOps** đầy đủ:
Feature Store (Feast) → so sánh mô hình → tối ưu ngưỡng FPR/TPR → API độ trễ thấp (FastAPI + Redis)
→ giám sát drift → **tự động retrain**.

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Feature Store | **Feast** | Định nghĩa feature tập trung; offline store (parquet) cho training với *point-in-time join*; online store cho serving |
| Online store / Cache | **Redis** | Feast online store · velocity store (Sorted Set) · cache idempotency theo `transaction_id` |
| Mô hình | **XGBoost** (+ Random Forest, Isolation Forest, Autoencoder để so sánh) | Phân loại trên dữ liệu mất cân bằng nặng (~0,4% gian lận), giải thích bằng SHAP |
| Serving | **FastAPI** | `/v1/predict` p50 ≈ 8 ms, Prometheus metrics, tự nạp model mới |
| MLOps | Orchestrator Python, model registry, GitHub Actions, Docker Compose | Pipeline, quality gate, champion/challenger, drift monitoring, auto-retraining |

---

## Đối chiếu yêu cầu

| Yêu cầu | Hiện thực | Bằng chứng |
|---|---|---|
| **Dữ liệu** giao dịch tài chính có cấu trúc, mất cân bằng nghiêm trọng | `data/generate.py`: ~180k giao dịch / 60 ngày / 2.000 chủ thẻ, gian lận 0,4% (1:250) gồm chiếm đoạt thẻ, giao dịch dồn dập, di chuyển bất khả thi, merchant rủi ro | `make data` |
| **CLO1** — So sánh Random Forest, XGBoost, Isolation Forest, Autoencoder | `training/compare.py`: cùng feature, cùng cách chia theo thời gian; ngưỡng chọn trên validation, đo trên test; khoảng tin cậy bootstrap; thử nghiệm xử lý mất cân bằng | [Báo cáo §3–4](reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md) |
| **CLO2** — Quy trình MLOps | `pipelines/run_pipeline.py`: generate → features → apply → train (gate) → materialize → monitor → retrain; registry có version / promote / rollback; CI chạy pipeline thật | `make pipeline`, `.github/workflows/ci.yml` |
| Feature Store với **Feast** | `feature_repo/`: 2 entity, 3 feature view, feature service có version; offline (file) + online (Redis) | `make apply materialize` |
| API độ trễ thấp **< 50 ms** với **Redis Cache & FastAPI** | `serving/`: transform numpy thuần (~0,5 ms), Redis pipeline 1 round-trip cho velocity, cache idempotency, nhiều worker | [Báo cáo §6](reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md#6-độ-trễ-của-service-yêu-cầu--50-ms): p99 25 ms (1 client), 31 ms (4 client) |
| Giám sát **Model Drift** & **Auto retraining** | `monitoring/`: PSI (data/prediction drift) + TPR/FPR thực tế từ nhãn phản hồi (model drift); chính sách retrain có cooldown; vòng phản hồi nạp dữ liệu production; API tự nạp model mới | [Báo cáo auto-retrain](reports/auto_retrain_demo.md): kiểu gian lận mới 0% → **96,7%** bị phát hiện sau khi tự retrain |
| **Bàn giao:** Service phát hiện gian lận thời gian thực | FastAPI + Docker | `make serve-prod`, `make docker-up` |
| **Bàn giao:** Feature Store & MLOps pipeline | Feast repo + orchestrator + registry + monitor loop | `make pipeline`, `make monitor-loop` |
| **Bàn giao:** Báo cáo tối ưu hóa FPR/TPR | Sinh tự động, có biểu đồ ROC (FPR thang log), PR, đánh đổi theo ngưỡng, đường chi phí | [`reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md`](reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md) |

---

## Kết quả chính

**So sánh mô hình** (tập test = 15% thời gian cuối, 103 giao dịch gian lận):

| Mô hình | PR-AUC (KTC 95%) | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 1% | Latency 1 GD |
|---|---|---:|---:|---:|---:|
| **XGBoost** | **0,820** (0,76–0,88) | 0,993 | **76,7%** | **88,3%** | 0,3 ms |
| Random Forest | 0,692 (0,62–0,77) | 0,991 | 64,1% | 84,5% | 22 ms |
| Isolation Forest | 0,277 (0,19–0,38) | 0,925 | 29,1% | 41,7% | 24 ms |
| Autoencoder | 0,159 (0,08–0,24) | 0,772 | 17,5% | 26,2% | 10 ms |

**Tối ưu ngưỡng FPR/TPR** (XGBoost): chiến lược *tối thiểu chi phí* (tiền gian lận bỏ lọt + 10 USD × báo nhầm)
đạt **TPR 80,6% với FPR 0,32%**, chặn 85,9% giá trị gian lận. So với ngưỡng tối đa F1 (TPR 67%),
cách này bắt thêm 13,6 điểm % gian lận và giảm chi phí từ 9.311 xuống 6.341 USD trên test.

**Độ trễ** (`/v1/predict` qua HTTP, 4 worker): p50 8 ms · p99 25 ms với 1 client; p99 31 ms ở 234 req/s (4 client).
Ở 8 client đồng thời (~285 req/s), p99 là 54 ms, nghĩa là máy test đã bão hòa và cần scale ngang.

**Auto-retraining** (`make demo-retrain`): một kiểu gian lận mới (*card testing*) xuất hiện → model cũ bỏ lọt 100% →
TPR thực tế từ phản hồi tụt còn 41% → monitor tự retrain → challenger thắng champion trên khách hàng chưa thấy
(PR-AUC 0,999 so với 0,662) → promote → API tự chuyển model, không restart → **96,7%** card testing bị phát hiện.

> Số liệu trên dữ liệu **tổng hợp**; với dữ liệu thật chạy lại `make compare` và hiệu chỉnh `configs/config.yaml`.

---

## Kiến trúc

```mermaid
flowchart LR
    subgraph Offline["Offline / Batch"]
        A[Giao dịch thô] --> B[Feature pipeline<br/>snapshot hằng ngày]
        B --> C[(Feast offline store)]
        C -->|point-in-time join| D[Training XGBoost]
        A -->|replay velocity| D
        D --> E{Quality gate<br/>champion/challenger}
        E -->|đạt| F[(Model registry)]
        C -->|materialize| G[(Redis<br/>Feast online)]
    end

    subgraph Online["Online / Real-time"]
        R[Payment gateway] -->|POST /v1/predict| API[FastAPI × N worker]
        API --> G
        API -->|velocity 1h/24h| V[(Redis<br/>velocity + cache)]
        F -->|watcher tự nạp| API
        API --> L[(Prediction log)]
        R -->|POST /v1/feedback| FB[(Nhãn thật)]
    end

    subgraph Monitor["Monitor loop"]
        L --> M{Drift PSI<br/>+ TPR/FPR thực tế}
        FB --> M
        M -->|cần retrain| I[Ingest dữ liệu<br/>production + nhãn] --> B
    end
```

### Một request `/v1/predict`
1. **Idempotency:** `transaction_id` đã chấm → trả kết quả từ cache Redis, không đếm velocity lần nữa.
2. **Feast online** (Redis): hồ sơ chủ thẻ, thống kê chi tiêu 7/30 ngày, tỉ lệ gian lận của merchant.
3. **Velocity** (Redis Sorted Set, 1 round-trip MULTI): số giao dịch / tổng tiền 1h & 24h, số merchant khác nhau,
   thời gian & khoảng cách từ giao dịch trước, tốc độ di chuyển (phát hiện *impossible travel*).
4. **Transform numpy thuần** dùng chung công thức với training → XGBoost → xác suất + 3 lý do chính (SHAP).
5. Quyết định: `DECLINE` (≥ 0,9) · `REVIEW` (≥ ngưỡng tối ưu chi phí) · `APPROVE`.
6. Ghi log dự đoán (background) cho giám sát và vòng phản hồi.

### Model drift & auto-retraining
| Tín hiệu | Cách đo | Ngưỡng mặc định |
|---|---|---|
| Data drift | PSI từng feature so với lúc train | ≥ 3 feature có PSI ≥ 0,25 |
| Prediction drift | PSI phân phối score | ≥ 0,25 |
| Model (concept) drift | TPR / FPR thực tế từ nhãn `/v1/feedback` (≥ 30 nhãn) | TPR < 60% hoặc FPR > 3% |

Khi retrain: **ingest** (giao dịch production + nhãn) → features → apply → train → materialize.
Điểm thiết kế quan trọng:
- **Cửa sổ dữ liệu mới chia theo nhóm khách hàng.** Chia theo thời gian sẽ đẩy toàn bộ dữ liệu mới nhất vào tập test, nên kiểu gian lận mới không bao giờ được học. Vì vậy giao dịch mới của một nửa số khách hàng được đưa vào train, nửa còn lại dùng để so champion/challenger. Không rò rỉ vì mỗi nạn nhân chỉ nằm ở một phía.
- **Champion/challenger so trên dữ liệu cả hai chưa thấy.** Ngưỡng tuyệt đối được miễn khi chính champion cũng không đạt, tức là dữ liệu đã thay đổi.
- **Refit:** sau khi qua gate, model được train lại trên toàn bộ dữ liệu.
- **Không gián đoạn:** có cooldown giữa các lần retrain, và API watcher tự nạp model mới.

### Chống training/serving skew
- Velocity: một hàm `compute_velocity_features()` dùng cho cả Redis lẫn replay offline. Test `test_offline_matches_redis_serving_path` khẳng định hai đường cho kết quả trùng khớp.
- Transform: lõi numpy `compute_features()` dùng chung. Test `test_online_vector_matches_batch_frame` khẳng định đường 1 dòng (serving) khớp đường DataFrame (training).
- Feast point-in-time: snapshot tại D chỉ dùng dữ liệu `< D`; nhãn gian lận của merchant trễ 7 ngày (chargeback).

---

## Cấu trúc dự án

```
├── configs/config.yaml              # cấu hình trung tâm (data, feature, train, ngưỡng, gate, serving, monitoring)
├── feature_repo/                    # Feast: feature_store.yaml + definitions.py
├── src/fraud_detection/
│   ├── data/        generate.py     # sinh dữ liệu         ingest.py  # vòng phản hồi production -> train
│   ├── features/    build.py        # feature batch        realtime.py / transform.py / store.py
│   ├── training/    train.py        # train + gate + refit compare.py  # CLO1 + báo cáo FPR/TPR
│   │                evaluate.py     # chiến lược ngưỡng    registry.py # version/promote/rollback
│   ├── serving/     app.py · predictor.py · schemas.py
│   └── monitoring/  drift.py        # PSI                  retrain_policy.py # TPR/FPR thực tế + chính sách
├── pipelines/run_pipeline.py        # orchestrator (+ --loop cho monitor)
├── scripts/                         # simulate_traffic · benchmark_latency · demo_auto_retrain
├── reports/                         # BÁO CÁO + biểu đồ + benchmark + demo auto-retrain
├── tests/                           # 47 test (feature, skew, leakage, registry, drift, API, ngưỡng, retrain)
└── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
```

---

## Chạy

### Docker Compose
```bash
make docker-up     # Redis → pipeline → API (4 worker) + monitor (auto-retrain mỗi 10 phút)
open http://localhost:8000/docs
```

### Local
Yêu cầu Python 3.11, Redis, [uv](https://github.com/astral-sh/uv). Trên macOS, XGBoost cần `brew install libomp`.

```bash
make install       # .venv + dependency
make pipeline      # generate → features → apply → train → materialize → backfill
make serve-prod    # API 4 worker tại :8000   (hoặc `make serve` cho chế độ dev)

# Ở terminal khác:
make compare       # CLO1: so sánh 4 mô hình + báo cáo FPR/TPR -> reports/
make bench         # đo độ trễ 1/4/8 client đồng thời
make demo-retrain  # kịch bản model drift -> auto-retrain -> reports/auto_retrain_demo.md
make monitor-loop  # giám sát + auto-retrain liên tục
make help          # toàn bộ lệnh
```

### Gọi API
```bash
curl -X POST localhost:8000/v1/predict -H 'content-type: application/json' -d '{
  "transaction_id": "T-demo-0001", "user_id": 42, "merchant_id": 17,
  "amount": 899.0, "channel": "online", "merchant_category": "electronics",
  "latitude": 1.3521, "longitude": 103.8198
}'
```
```json
{
  "transaction_id": "T-demo-0001",
  "fraud_probability": 0.98679,
  "decision": "DECLINE",
  "model_version": "v20261211_073455",
  "review_threshold": 0.015092,
  "decline_threshold": 0.9,
  "reasons": [
    {"feature": "distance_from_home_km", "value": 1707.093, "contribution": 3.9307},
    {"feature": "channel_code", "value": 1.0, "contribution": 2.526},
    {"feature": "amount_to_mean_7d", "value": 7.2794, "contribution": 1.5316}
  ],
  "cached": false,
  "latency_ms": 4.62
}
```

| Endpoint | Mô tả |
|---|---|
| `POST /v1/predict` | Chấm điểm một giao dịch |
| `POST /v1/feedback` | Gửi nhãn thật (chargeback / kết quả review) → giám sát TPR/FPR thực tế + dữ liệu retrain |
| `GET /v1/model` | Model đang chạy + metric test |
| `POST /v1/model/reload?version=` | Nạp lại model thủ công (thường không cần vì đã có watcher tự động) |
| `GET /health` · `GET /ready` | Liveness · readiness (Redis + model) |
| `GET /metrics` | Prometheus: số dự đoán theo quyết định, latency, phân phối score, lỗi, model version |

### Quản lý model
```bash
python -m fraud_detection.training.registry list               # * = production
python -m fraud_detection.training.registry rollback
python -m fraud_detection.training.registry promote v20261211_073151
```

---

## Phát triển

```bash
make test    # 47 test, không cần hạ tầng (fakeredis)
make lint    # ruff
```
Cấu hình qua `configs/config.yaml` hoặc biến môi trường: `FRAUD_CONFIG`, `REDIS_HOST`, `REDIS_PORT`,
`FEAST_REDIS_CONNECTION`, `FRAUD_PROJECT_ROOT`, `WEB_CONCURRENCY`, `PROMETHEUS_MULTIPROC_DIR`.

### Giới hạn & hướng mở rộng
- Dữ liệu tổng hợp; số liệu phản ánh mô phỏng, không phải hiệu năng trên dữ liệu ngân hàng thật.
- Registry dạng thư mục; có thể thay bằng **MLflow**. Orchestrator Python; có thể thay bằng **Airflow/Prefect**.
- Streaming feature qua **Kafka → Feast PushSource**; shadow deployment trước khi promote; dashboard Grafana.
- Điểm bất thường từ Isolation Forest/Autoencoder có thể thêm làm feature cho XGBoost để hỗ trợ phát hiện kiểu gian lận mới khi chưa có nhãn.
