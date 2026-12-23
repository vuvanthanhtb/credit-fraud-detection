# Hệ thống Phát hiện Giao dịch Gian lận Tín dụng

Service chấm điểm gian lận thẻ tín dụng **thời gian thực** trên bộ dữ liệu được cấp `creditcard.csv`,
xây dựng theo quy trình **MLOps**: so sánh mô hình → tối ưu ngưỡng FPR/TPR → API độ trễ thấp (FastAPI)
→ giám sát drift → **tự động retrain** từ nhãn phản hồi.

> **Mới tìm hiểu dự án?** Bắt đầu từ [Hướng dẫn cho người mới](docs/HUONG_DAN_NGUOI_MOI.md) → [Các bước đọc code](docs/HUONG_DAN_DOC_CODE.md).

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Dữ liệu | `data/raw/creditcard.csv` | 284.807 giao dịch thẻ trong 2 ngày, 492 gian lận (0,17%); V1–V28 (PCA), `Time`, `Amount` (EUR), `Class` |
| Mô hình | **XGBoost** (+ Random Forest, Isolation Forest, Autoencoder để so sánh) | Phân loại trên dữ liệu mất cân bằng nặng (~1:600) |
| Serving | **FastAPI** | `/v1/predict` p50 < 1 ms, giải thích SHAP, Prometheus metrics, tự nạp model mới |
| MLOps | **MLflow** (tracking + model registry), orchestrator Python, GitHub Actions, Docker Compose | Ghi lại mọi lần train, quality gate, champion/challenger, alias `production`, drift monitoring, auto-retraining |
| CI/CD | GitHub Actions → GHCR → SSH tới máy chủ | Mỗi lần push `main`: test → build image → **train trên máy chủ → model đạt chuẩn tự lên production** → cập nhật API |

---

## Đối chiếu yêu cầu

| Yêu cầu | Hiện thực | Bằng chứng |
|---|---|---|
| **Dữ liệu** giao dịch tài chính có cấu trúc, mất cân bằng nghiêm trọng | `data/dataset.py`: đọc `creditcard.csv`, kiểm tra schema, bỏ 1.081 dòng trùng, sắp theo `Time` | 283.726 giao dịch, 473 gian lận (0,167%) |
| **CLO1**: So sánh Random Forest, XGBoost, Isolation Forest, Autoencoder | `training/compare.py`: cùng feature, cùng cách chia theo thời gian; ngưỡng chọn trên validation, đo trên test; KTC bootstrap | `make compare` → [báo cáo](reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md) |
| **CLO2**: Quy trình MLOps | `pipelines/run_pipeline.py`: train (gate) → serve → monitor → ingest → retrain; MLflow ghi params/metrics/model, registry có version/promote (alias `production`)/rollback; CI/CD train + deploy | `make train`, `make mlflow-ui`, `make monitor-loop`, `.github/workflows/ci.yml` |
| API độ trễ thấp **< 50 ms** | `serving/`: transform numpy thuần, XGBoost + SHAP, cache idempotency trong bộ nhớ | `make bench` → `reports/latency/` |
| Giám sát **Model Drift** & **Auto retraining** | `monitoring/`: PSI (data/prediction drift) + TPR/FPR thực tế từ nhãn phản hồi (model drift) | `make simulate-drift && make monitor` |
| **Bàn giao:** Báo cáo tối ưu hóa FPR/TPR | Sinh tự động, có biểu đồ ROC (FPR thang log), PR, đánh đổi theo ngưỡng, đường chi phí | `reports/` |

---

## Kết quả chính (trên `creditcard.csv`)

**So sánh mô hình** (test = 15% thời gian cuối, giờ 42 → 48, 52 giao dịch gian lận):

| Mô hình | PR-AUC (KTC 95%) | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 1% | Latency 1 GD |
|---|---|---:|---:|---:|---:|
| Random Forest | **0,776** (0,67–0,88) | 0,981 | 75,0% | 84,6% | 7,2 ms |
| **XGBoost** (production) | 0,751 (0,64–0,86) | 0,981 | 75,0% | 78,8% | **0,1 ms** |
| Autoencoder | 0,264 (0,17–0,39) | 0,936 | 36,5% | 65,4% | 3,2 ms |
| Isolation Forest | 0,096 (0,06–0,15) | 0,945 | 0,0% | 59,6% | 7,7 ms |

- Mô hình có giám sát vượt xa không giám sát. ROC-AUC của cả 4 đều > 0,93 nên **PR-AUC** mới là thước đo phân biệt được.
- Random Forest và XGBoost có khoảng tin cậy chồng lấp nên chênh lệch không có ý nghĩa thống kê. XGBoost được chọn cho
  production vì suy luận nhanh hơn ~75 lần và có SHAP gốc.
- Trọng số lớp / undersampling không cải thiện PR-AUC mà làm xác suất kém hiệu chỉnh, nên giữ `scale_pos_weight = 1`.

**Tối ưu ngưỡng FPR/TPR** (XGBoost, chiến lược *tối thiểu chi phí* = tiền gian lận bỏ lọt + 10 EUR × báo nhầm):
**TPR 75,0%, FPR 0,028%** (2,8 báo nhầm / 10.000 giao dịch hợp lệ), precision 76,5%.

**Độ trễ** (`/v1/predict` qua HTTP, 4 worker): p99 **1,3 ms** với 1 client (1.119 req/s); p99 7,3 ms ở 8 client
(2.323 req/s). Cả ba mức đều thấp hơn nhiều so với yêu cầu 50 ms.

---

## Kiến trúc

```mermaid
flowchart LR
    subgraph Offline["Offline / Batch"]
        A[(creditcard.csv)] --> D[Training XGBoost<br/>chia theo thời gian]
        P[(production.parquet<br/>giao dịch + nhãn)] --> D
        D --> E{Quality gate<br/>champion/challenger}
        D -.->|params, metrics, model| F
        E -->|đạt: alias production| F[(MLflow<br/>tracking + registry)]
    end

    subgraph Online["Online / Real-time"]
        R[Payment gateway] -->|POST /v1/predict| API[FastAPI × N worker]
        F -->|watcher tự nạp model<br/>mang alias production| API
        API --> L[(Prediction log)]
        R -->|POST /v1/feedback| FB[(Nhãn thật)]
    end

    subgraph Monitor["Monitor loop"]
        L --> M{Drift PSI<br/>+ TPR/FPR thực tế}
        FB --> M
        M -->|cần retrain| I[Ingest] --> P
    end
```

### Feature
30 feature, tính bằng **một** module `features/transform.py` cho cả training (pandas) và serving (numpy):
V1–V28 giữ nguyên, `log_amount = log(1 + Amount)`, `hour_of_day` suy từ `Time`. Test
`test_batch_and_online_features_match` khẳng định hai đường cho cùng vector (chống training/serving skew).
Feature quan trọng nhất (gain): V10, V14, V17, V12, V4.

### Một request `/v1/predict`
1. **Idempotency:** `transaction_id` đã chấm → trả kết quả từ cache (LRU trong bộ nhớ, mỗi worker).
2. Transform numpy → XGBoost → xác suất + 3 lý do chính (SHAP).
3. Quyết định: `DECLINE` (≥ 0,9) · `REVIEW` (≥ ngưỡng tối ưu chi phí) · `APPROVE`.
4. Ghi log dự đoán (background) cho giám sát và vòng phản hồi.

### Model drift & auto-retraining
| Tín hiệu | Cách đo | Ngưỡng mặc định |
|---|---|---|
| Data drift | PSI từng feature so với lúc train (trừ `hour_of_day`) | ≥ 3 feature có PSI ≥ 0,25 |
| Prediction drift | PSI phân phối score | ≥ 0,25 |
| Model (concept) drift | TPR / FPR thực tế từ nhãn `/v1/feedback` (≥ 30 nhãn gian lận) | TPR < 60% hoặc FPR > 3% |

Khi retrain: **ingest** (giao dịch production + nhãn → `data/raw/production.parquet`, nối sau bộ gốc) → **train**.
- **Cửa sổ dữ liệu mới** (các dòng champion chưa thấy) được chia đôi theo băm `transaction_id`: một nửa đưa vào train
  để challenger học được kiểu gian lận mới, nửa kia giữ lại để so champion/challenger công bằng.
- **Refit:** sau khi qua gate, model được train lại trên toàn bộ dữ liệu.
- **Không gián đoạn:** có cooldown giữa các lần retrain, và API watcher tự nạp model mới.

> `make simulate` phát lại chính các giao dịch trong `creditcard.csv`, và model production đã refit trên toàn bộ dữ liệu
> nên đã thấy chúng. Vì vậy khi demo, so sánh champion/challenger sẽ thiên vị champion. Traffic mô phỏng cũng trộn gian lận ở
> tỉ lệ cao hơn thực tế để có đủ nhãn, nên có thể kích hoạt cảnh báo *prediction drift*.

---

## Cấu trúc dự án

```
├── configs/config.yaml              # cấu hình trung tâm (đường dẫn, train, ngưỡng, gate, serving, monitoring)
├── data/raw/creditcard.csv          # dữ liệu được cấp (không commit)
├── docs/HUONG_DAN_NGUOI_MOI.md      # hướng dẫn cho người mới
├── docs/HUONG_DAN_DOC_CODE.md       # các bước đọc và nghiên cứu mã nguồn
├── docs/MO_TA_DU_LIEU.md            # mô tả dữ liệu + cách chia train / validation / test
├── src/fraud_detection/
│   ├── data/        dataset.py      # đọc creditcard.csv   ingest.py  # vòng phản hồi production -> train
│   ├── features/    transform.py    # feature dùng chung training/serving
│   ├── training/    train.py        # train + gate + refit compare.py  # CLO1 + báo cáo FPR/TPR
│   │                evaluate.py     # chiến lược ngưỡng    registry.py # registry thư mục + get_registry()
│   │                mlflow_registry.py  # MLflow: tracking + model registry (alias production)
│   ├── serving/     app.py · predictor.py · schemas.py
│   └── monitoring/  drift.py        # PSI                  retrain_policy.py # TPR/FPR thực tế + chính sách
├── pipelines/run_pipeline.py        # orchestrator (+ --loop cho monitor)
├── scripts/                         # simulate_traffic · benchmark_latency · deploy.sh (chạy trên máy chủ)
├── reports/                         # BÁO CÁO + biểu đồ + benchmark độ trễ
├── tests/                           # 47 test (dữ liệu, skew, registry, MLflow, drift, API, ngưỡng, retrain)
└── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml (CI/CD)
```

---

## Chạy

Đặt file dữ liệu được cấp tại `data/raw/creditcard.csv` (đổi bằng `paths.dataset` trong config).
Chi tiết về dữ liệu và cách chia tập: [docs/MO_TA_DU_LIEU.md](docs/MO_TA_DU_LIEU.md).

### Docker Compose
```bash
make docker-up     # MLflow → pipeline (train → production) → API (4 worker) + monitor (auto-retrain mỗi 10 phút)
make docker-train  # train lại; model đạt quality gate tự lên production, API tự chuyển trong ≤ 30 giây
open http://localhost:8000/docs   # API
open http://localhost:5000        # MLflow UI: các lần train, metric, model version
```

### Local
Yêu cầu Python 3.10–3.12. Trên macOS, XGBoost cần `brew install libomp`.

```bash
make install       # .venv + dependency
make train         # train + quality gate + promote (ghi vào MLflow cục bộ: data/mlflow/mlflow.db)
make mlflow-ui     # xem các lần train + model registry tại http://localhost:5000
make serve-prod    # API 4 worker tại :8000   (hoặc `make serve` cho chế độ dev)

# Ở terminal khác:
make compare       # CLO1: so sánh 4 mô hình + báo cáo FPR/TPR -> reports/
make bench         # đo độ trễ 1/4/8 client đồng thời
make simulate      # phát lại giao dịch thật + gửi nhãn phản hồi
make monitor       # drift + TPR/FPR thực tế -> tự retrain nếu cần
make help          # toàn bộ lệnh
```

### Gọi API
```bash
curl -X POST localhost:8000/v1/predict -H 'content-type: application/json' -d '{
  "transaction_id": "T-demo-0001", "Time": 406, "Amount": 0.0,
  "V1": -2.312, "V2": 1.952, "V3": -1.610, "V4": 3.998, "V5": -0.522, "V6": -1.427, "V7": -2.537,
  "V8": 1.392, "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.900, "V13": -0.595, "V14": -4.289,
  "V15": 0.390, "V16": -1.141, "V17": -2.830, "V18": -0.017, "V19": 0.417, "V20": 0.127, "V21": 0.517,
  "V22": -0.035, "V23": -0.465, "V24": 0.320, "V25": 0.045, "V26": 0.178, "V27": 0.261, "V28": -0.143
}'
```
```json
{
  "transaction_id": "T-demo-0001",
  "fraud_probability": 0.917957,
  "decision": "DECLINE",
  "model_version": "v20261218_142504",
  "review_threshold": 0.124148,
  "decline_threshold": 0.9,
  "reasons": [
    {"feature": "V14", "value": -4.289, "contribution": 3.2814},
    {"feature": "V10", "value": -2.772, "contribution": 2.6024},
    {"feature": "V4", "value": 3.998, "contribution": 0.9917}
  ],
  "cached": false,
  "latency_ms": 2.02
}
```
`Time` (giây, như cột trong `creditcard.csv`) là tùy chọn: bỏ trống thì dùng giờ hiện tại của server (UTC).

| Endpoint | Mô tả |
|---|---|
| `POST /v1/predict` | Chấm điểm một giao dịch |
| `POST /v1/feedback` | Gửi nhãn thật (chargeback / kết quả review) → giám sát TPR/FPR thực tế + dữ liệu retrain |
| `GET /v1/model` | Model đang chạy + metric test |
| `POST /v1/model/reload?version=` | Nạp lại model thủ công (thường không cần vì đã có watcher tự động) |
| `GET /health` · `GET /ready` | Liveness · readiness (đã nạp model) |
| `GET /metrics` | Prometheus: số dự đoán theo quyết định, latency, phân phối score, lỗi, model version |

### Quản lý model (MLflow)

Mỗi lần train là một **MLflow run** trong experiment `credit_fraud_detection`: tham số XGBoost, metric
validation/test (`test_pr_auc`, `test_recall`, …), tag `quality_gate`, artifact model + metadata + thống kê
tham chiếu cho drift. Model được đăng ký thành một version của `credit-fraud-xgboost`.
**Đưa lên production = gán alias `production`** cho version đó; API kiểm tra alias mỗi 30 giây và tự nạp
model mới, không cần restart.

```bash
make registry                                                  # * = production
make rollback                                                  # alias production -> version trước
python -m fraud_detection.training.registry promote v20261218_142504
```

Không có MLflow (hoặc chạy test): `MODEL_REGISTRY_BACKEND=local` dùng registry dạng thư mục `models/`.
Cấu hình trong `configs/config.yaml`, mục `registry`; `MLFLOW_TRACKING_URI` ghi đè địa chỉ MLflow.

---

## CI/CD: train và đưa lên production

```mermaid
flowchart LR
    G[push main] --> T[lint + 47 test] --> B[build image<br/>→ ghcr.io] --> S[SSH máy chủ:<br/>scripts/deploy.sh]
    S --> M[MLflow server] --> TR[train trên creditcard.csv<br/>của máy chủ] --> Q{quality gate}
    Q -->|đạt| PR[alias production] --> API[API + monitor<br/>image mới]
    Q -->|không đạt| KEEP[giữ model cũ] --> API
```

`deploy.sh` chỉ báo thành công khi `/ready` của API trả về đúng version đang mang alias `production`.

**Chuẩn bị máy chủ một lần** (Linux có Docker + Docker Compose v2):
```bash
sudo mkdir -p /opt/credit-fraud-detection/data/raw && sudo chown -R $USER /opt/credit-fraud-detection
# copy dữ liệu được cấp lên máy chủ (không đi qua GitHub):
scp data/raw/creditcard.csv <user>@<server>:/opt/credit-fraud-detection/data/raw/
```
Container chạy với uid 1000: nếu user trên máy chủ khác uid 1000, cấp quyền ghi cho `data/` và `mlflow/`.

**Cấu hình GitHub**: secret đặt trong Settings → Environments → `production` (có thể bật *Required reviewers*
để duyệt tay trước khi deploy); variable `DEPLOY_PATH` đặt ở Settings → Secrets and variables → Actions →
Variables (cấp repository). Chưa đặt `DEPLOY_PATH` thì CI/CD chỉ test + build, bỏ qua deploy.

| Loại | Tên | Giá trị |
|---|---|---|
| Secret | `DEPLOY_HOST` | IP / tên miền máy chủ |
| Secret | `DEPLOY_USER` | user SSH (thuộc nhóm `docker`) |
| Secret | `DEPLOY_SSH_KEY` | private key dành riêng cho deploy |
| Secret | `DEPLOY_KNOWN_HOSTS` | kết quả `ssh-keyscan <server>` |
| Variable (repository) | `DEPLOY_PATH` | `/opt/credit-fraud-detection` |

Chạy lại train + deploy bất kỳ lúc nào: Actions → CI/CD → *Run workflow*.

**Bảo mật:** MLflow server không có đăng nhập, nên chỉ mở trên `127.0.0.1:5000` của máy chủ. Xem UI từ máy
mình bằng SSH tunnel: `ssh -L 5000:localhost:5000 <user>@<server>` rồi mở http://localhost:5000.
API mở cổng 8000; khi public ra Internet nên đặt sau reverse proxy có HTTPS và xác thực.

---

## Phát triển

```bash
make test    # 47 test, dùng dữ liệu giả cùng schema, không cần creditcard.csv
make lint    # ruff
```
Cấu hình qua `configs/config.yaml` hoặc biến môi trường: `FRAUD_CONFIG`, `FRAUD_PROJECT_ROOT`,
`MODEL_REGISTRY_BACKEND`, `MLFLOW_TRACKING_URI`, `WEB_CONCURRENCY`, `PROMETHEUS_MULTIPROC_DIR`.

### Giới hạn & hướng mở rộng
- V1–V28 là thành phần PCA đã ẩn danh: hệ thống nguồn phải áp dụng đúng phép biến đổi PCA đó trước khi gọi API.
- Dữ liệu chỉ có 2 ngày và không có định danh thẻ/merchant, nên không có feature lịch sử (velocity, hồ sơ chủ thẻ).
  Test chỉ có 52 gian lận, nên khoảng tin cậy của metric rộng.
- Cache idempotency nằm trong bộ nhớ từng worker; khi chạy nhiều replica nên chuyển sang cache dùng chung (vd. Redis).
- MLflow dùng SQLite + artifact trên đĩa máy chủ; khi mở rộng nên chuyển sang PostgreSQL + S3/MinIO.
- Orchestrator Python; có thể thay bằng **Airflow/Prefect**.
