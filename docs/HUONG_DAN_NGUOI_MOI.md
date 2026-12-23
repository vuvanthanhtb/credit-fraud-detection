# Hướng dẫn cho người mới

Tài liệu này dành cho người lần đầu mở dự án: biết Python cơ bản, chưa cần biết về phát hiện gian lận hay MLOps.
Đọc xong, bạn sẽ hiểu hệ thống làm gì, chạy được nó trên máy mình, và biết phải mở file nào khi muốn sửa một thứ cụ thể.

| Bạn muốn | Đọc |
|---|---|
| Hiểu dự án trong 5 phút | [Mục 1](#1-dự-án-làm-gì) và [2](#2-các-khái-niệm-cần-biết) |
| Chạy thử ngay | [Mục 3](#3-chạy-lần-đầu) |
| Hiểu code | [Mục 4](#4-bản-đồ-mã-nguồn) đến [7](#7-giám-sát-và-tự-động-retrain) |
| Bắt tay vào sửa | [Mục 8](#8-muốn-sửa-x-thì-mở-file-nào) đến [10](#10-các-bẫy-thường-gặp) |

Tài liệu liên quan: [README](../README.md) (tổng quan, cách deploy) · [Mô tả dữ liệu](MO_TA_DU_LIEU.md) ·
[Báo cáo so sánh mô hình](../reports/BAO_CAO_SO_SANH_MO_HINH_VA_TOI_UU_FPR_TPR.md)

---

## 1. Dự án làm gì

Khi khách quẹt thẻ, hệ thống thanh toán gửi giao dịch tới một API. API trả về trong vài mili giây:
xác suất giao dịch là gian lận, kèm một trong ba quyết định.

| Quyết định | Điều kiện | Ý nghĩa |
|---|---|---|
| `APPROVE` | xác suất < 0,124 | Cho qua |
| `REVIEW` | 0,124 ≤ xác suất < 0,9 | Chuyển cho người kiểm tra |
| `DECLINE` | xác suất ≥ 0,9 | Từ chối tự động |

Ngưỡng 0,124 không do ai gõ vào: nó được **tính ra khi train** và lưu kèm model, nên có thể thay đổi sau mỗi lần train.
Ngưỡng 0,9 thì cố định trong `configs/config.yaml`.

Ngoài việc chấm điểm, dự án còn lo phần vòng đời của model: train, kiểm tra chất lượng, đưa lên production, theo dõi,
và tự train lại khi model cũ đi. Phần này gọi là **MLOps**, và chiếm phần lớn mã nguồn.

```mermaid
flowchart LR
    D[(creditcard.csv)] --> T[Train] --> G{Đủ tốt?}
    G -->|có| R[(Registry<br/>model production)]
    G -->|không| X[Giữ model cũ]
    R --> API[API chấm điểm]
    API --> L[(Log dự đoán)]
    FB[(Nhãn phản hồi)] --> M
    L --> M{Giám sát:<br/>cần train lại?}
    M -->|có: nạp dữ liệu mới| T
```

**Dữ liệu:** `creditcard.csv` gồm 284.807 giao dịch thẻ trong 2 ngày, chỉ 492 là gian lận (0,17%).
Các cột `V1`–`V28` là dữ liệu gốc đã biến đổi để ẩn danh, nên không ai biết `V14` nghĩa là gì ngoài đời.
Ba cột còn lại đọc được: `Time` (giây), `Amount` (EUR), `Class` (1 = gian lận).

---

## 2. Các khái niệm cần biết

### Vì sao không dùng accuracy

Tập test có 42.559 giao dịch, trong đó 52 là gian lận. Một "model" luôn trả lời "hợp lệ" đúng 99,88% nhưng không bắt được
ca nào. Vì vậy dự án dùng các thước đo khác. Đây là kết quả thật của model XGBoost trên tập test:

| | Model gắn cờ | Model cho qua |
|---|---:|---:|
| **Gian lận thật** (52) | 39 (TP) | 13 (FN, bỏ lọt) |
| **Hợp lệ thật** (42.507) | 12 (FP, báo nhầm) | 42.495 (TN) |

| Thước đo | Câu hỏi nó trả lời | Cách tính | Kết quả |
|---|---|---|---:|
| **TPR** (= recall) | Trong các ca gian lận, bắt được bao nhiêu? | 39 / 52 | 75,0% |
| **FPR** | Trong các khách hợp lệ, bao nhiêu người bị làm phiền? | 12 / 42.507 | 0,028% |
| **Precision** | Trong các cảnh báo, bao nhiêu là đúng? | 39 / 51 | 76,5% |
| **PR-AUC** | Nhìn chung model xếp hạng gian lận tốt đến đâu, không phụ thuộc ngưỡng? | Diện tích dưới đường precision–recall | 0,751 |

PR-AUC là thước đo chính. Đoán ngẫu nhiên chỉ đạt khoảng 0,001 trên dữ liệu này, nên 0,751 là cao.

### Ngưỡng là sự đánh đổi

Hạ ngưỡng thì bắt được nhiều gian lận hơn nhưng làm phiền nhiều khách hơn, và ngược lại. Dự án chọn ngưỡng có tổng chi phí thấp nhất:

> chi phí = tiền gian lận bị bỏ lọt + 10 EUR × số lần báo nhầm

### Từ điển nhanh

| Thuật ngữ | Nghĩa trong dự án này |
|---|---|
| **Feature** | Một con số đưa vào model. Có 30 feature: `V1`–`V28`, `log_amount`, `hour_of_day` |
| **Train / validation / test** | 70% đầu để học, 15% tiếp để chọn số cây và ngưỡng, 15% cuối chỉ để đo. Chia theo thời gian, không xáo trộn |
| **XGBoost** | Thuật toán của model production: nhiều cây quyết định nhỏ, cây sau sửa lỗi cây trước |
| **SHAP** | Cách tính mỗi feature đã đẩy điểm của một giao dịch lên hay xuống bao nhiêu |
| **Registry** | Kho lưu mọi version model và cho biết version nào đang ở production |
| **MLflow** | Công cụ dùng làm registry và ghi lại tham số, kết quả của từng lần train |
| **Alias `production`** | Cái nhãn gắn vào một version trong MLflow. Chuyển nhãn = đổi model đang chạy |
| **Promote / rollback** | Đưa một version lên production / quay về version trước |
| **Quality gate** | Các điều kiện model mới phải đạt thì mới được promote |
| **Champion / challenger** | Model đang production / model mới muốn thay thế nó |
| **Drift** | Dữ liệu hoặc hiệu năng thực tế lệch đi so với lúc train |
| **PSI** | Con số đo độ lệch giữa hai phân phối: < 0,10 ổn định, ≥ 0,25 là lệch đáng kể |
| **Refit** | Sau khi đánh giá xong, train lại trên toàn bộ dữ liệu rồi mới đem dùng |

---

## 3. Chạy lần đầu

### Chuẩn bị

- Python **3.10, 3.11 hoặc 3.12** (kiểm tra bằng `python3 --version`; 3.13 chưa được hỗ trợ) và `make`.
- File dữ liệu đặt tại `data/raw/creditcard.csv` (~151 MB). File **không có trong git**, hãy xin người phụ trách dự án.
- Trên macOS cần thêm `brew install libomp`.

### Các bước

```bash
make install       # tạo .venv và cài thư viện
make test          # 47 test; dùng dữ liệu giả nên chạy được cả khi chưa có creditcard.csv
make train         # train, kiểm tra chất lượng, đưa lên production
make registry      # xem các version; dấu * là version production
make serve         # chạy API, giữ terminal này mở
```

`make registry` in ra dòng dạng:

```
* v20261218_154023  pr_auc=0.7508  recall=0.750  pass
```

Mở <http://localhost:8000/docs>, chọn `POST /v1/predict` → **Try it out** → **Execute**. Trang đã điền sẵn một giao dịch
gian lận thật. Kết quả (rút gọn):

```json
{
  "fraud_probability": 0.917957,
  "decision": "DECLINE",
  "review_threshold": 0.124148,
  "reasons": [
    {"feature": "V14", "value": -4.289, "contribution": 3.2814},
    {"feature": "V10", "value": -2.772, "contribution": 2.6024},
    {"feature": "V4", "value": 3.998, "contribution": 0.9917}
  ]
}
```

Cách đọc: model tin 91,8% đây là gian lận, vượt 0,9 nên từ chối. Lý do lớn nhất là `V14` thấp bất thường.

### Xem cả vòng đời hoạt động

Giữ API chạy, mở terminal thứ hai:

```bash
make simulate        # gửi 300 giao dịch hợp lệ + 20 gian lận vào API, kèm nhãn phản hồi
make simulate-drift  # gửi traffic đã bị làm lệch phân phối
make drift           # chỉ xem báo cáo drift (không train lại)
make monitor         # kiểm tra, và tự train lại nếu cần
make mlflow-ui       # xem các lần train tại http://localhost:5000
```

Lưu ý: `make drift` thoát với mã 2 khi **phát hiện drift**, nên `make` in ra `Error 2`. Đó là kết quả mong muốn, không phải lỗi.

Chơi xong, nên xóa dữ liệu mô phỏng để nó không lẫn vào lần train sau:

```bash
rm -rf data/monitoring data/raw/production.parquet
```

### Chạy bằng Docker

`make docker-up` bật bốn thành phần: MLflow → `pipeline` (train một lần rồi thoát) → `api` và `monitor`.
Docker lưu MLflow ở `./mlflow`, còn chạy trực tiếp thì lưu ở `data/mlflow`: **hai kho model tách biệt**, train ở bên này
sẽ không thấy ở bên kia.

---

## 4. Bản đồ mã nguồn

```
configs/config.yaml          mọi con số điều chỉnh được: tham số train, ngưỡng, gate, giám sát
pipelines/run_pipeline.py    điểm vào: gọi lần lượt các bước train / monitor / ...
src/fraud_detection/
├── config.py                đọc config.yaml
├── data/dataset.py          đọc creditcard.csv, bỏ dòng trùng, sắp theo thời gian
├── data/ingest.py           biến log API + nhãn phản hồi thành dữ liệu train
├── features/transform.py    giao dịch → 30 feature
├── training/train.py        luồng train chính
├── training/evaluate.py     tính thước đo, chọn ngưỡng
├── training/registry.py     registry dạng thư mục + lệnh list/promote/rollback
├── training/mlflow_registry.py  registry dùng MLflow (mặc định)
├── training/compare.py      so sánh 4 mô hình, sinh báo cáo
├── serving/app.py           các endpoint FastAPI
├── serving/predictor.py     chấm điểm một giao dịch
├── serving/schemas.py       định dạng request / response
├── monitoring/drift.py      tính PSI
└── monitoring/retrain_policy.py  quyết định có train lại không
scripts/                     giả lập traffic, đo độ trễ, deploy
tests/                       47 test
```

**Thứ tự đọc gợi ý:** `config.yaml` → `dataset.py` → `transform.py` → `train.py` → `predictor.py` → `app.py` →
`retrain_policy.py`. Hướng dẫn chi tiết từng bước: [Các bước đọc code](HUONG_DAN_DOC_CODE.md). `compare.py` dài nhất (~900 dòng) nhưng chỉ phục vụ báo cáo, có thể để sau cùng.

Các thư mục được sinh ra khi chạy và **không** nằm trong git: `data/`, `models/`, `mlflow/`.

---

## 5. Chuyện gì xảy ra khi `make train`

Toàn bộ nằm trong hàm `train()` của `training/train.py`:

1. **Đọc dữ liệu.** Bỏ 1.081 dòng trùng, còn 283.726 giao dịch. Nối thêm giao dịch production đã có nhãn, nếu có.
2. **Chia theo thời gian** 70/15/15. Không xáo trộn, vì ngoài đời model luôn học từ quá khứ để đoán tương lai.
3. **Tạo feature** bằng `build_model_frame()`.
4. **Train XGBoost.** Tối đa 600 cây, dừng sớm khi validation không tốt lên sau 50 cây. Thực tế dừng ở 72 cây.
5. **Chọn ngưỡng** `REVIEW` trên validation, theo chi phí thấp nhất.
6. **Đánh giá** trên test.
7. **Quality gate** (bên dưới).
8. **Refit.** Nếu đạt, train lại với đúng 72 cây trên *toàn bộ* dữ liệu. Các thước đo được lưu vẫn là của model ở bước 6,
   vì sau refit không còn dữ liệu nào model chưa thấy để đo.
9. **Lưu** vào registry, và **promote** nếu đạt gate. Model trượt gate vẫn được lưu để xem lại.

### Quality gate

| Điều kiện | Khóa trong `training.promotion` |
|---|---|
| PR-AUC trên test ≥ 0,60 | `min_pr_auc` |
| Recall trên test ≥ 0,50 | `min_recall_at_threshold` |
| Không kém champion quá 0,01 PR-AUC | `max_regression` |

Điều kiện thứ ba chỉ áp dụng khi có ít nhất 20 ca gian lận mà champion **chưa từng thấy**. Champion đã refit trên toàn bộ dữ liệu cũ,
nên so trên dữ liệu đó là không công bằng. Hệ quả: chạy `make train` hai lần liên tiếp trên cùng dữ liệu thì
bước so sánh được bỏ qua, và model thứ hai vẫn được promote.

Có một ngoại lệ: nếu trên dữ liệu mới chính champion cũng dưới 0,60, hai ngưỡng tuyệt đối được miễn và model mới chỉ cần
không kém champion. Lý do: khi kiểu gian lận đã thay đổi, giữ ngưỡng cứng sẽ giữ lại model cũ còn tệ hơn.

### Vì sao là XGBoost

Dự án đã so bốn mô hình (`make compare`):

| Mô hình | PR-AUC | Thời gian chấm 1 giao dịch |
|---|---:|---:|
| Random Forest | 0,776 | 7,25 ms |
| **XGBoost** | 0,751 | **0,10 ms** |
| Autoencoder | 0,264 | 3,18 ms |
| Isolation Forest | 0,096 | 7,69 ms |

Random Forest nhỉnh hơn, nhưng test chỉ có 52 ca gian lận nên chênh lệch nằm trong sai số. XGBoost nhanh hơn hẳn
và có sẵn giải thích SHAP.

---

## 6. Chuyện gì xảy ra khi gọi `/v1/predict`

1. **Kiểm tra đầu vào** (`schemas.py`). Thiếu cột `V` hay `Amount` âm thì trả lỗi 422. `Time` được phép bỏ trống, khi đó dùng giờ UTC hiện tại.
2. **Kiểm tra cache** (`predictor.py`). `transaction_id` đã chấm rồi thì trả lại kết quả cũ, với `"cached": true`.
   Nhờ vậy hệ thống nguồn gửi lại do lỗi mạng cũng không nhận hai quyết định khác nhau.
3. **Tạo feature** bằng `build_feature_vector()`, rồi XGBoost tính xác suất và SHAP.
4. **Ra quyết định** theo hai ngưỡng, trả kết quả.
5. **Ghi log** vào `data/monitoring/predictions.jsonl` sau khi đã trả lời, nên không làm chậm khách.

Song song, một luồng nền cứ 30 giây hỏi registry "version production là gì?". Nếu đã đổi, nó nạp model mới mà không cần restart API.

| Endpoint | Dùng để |
|---|---|
| `POST /v1/predict` | Chấm điểm |
| `POST /v1/feedback` | Báo nhãn thật: `{"transaction_id": "...", "is_fraud": true}` |
| `GET /v1/model` | Xem model đang chạy |
| `POST /v1/model/reload` | Nạp lại model thủ công |
| `GET /health`, `GET /ready` | Tiến trình còn sống? / Đã có model để chấm? |
| `GET /metrics` | Số liệu cho Prometheus |

> **Quy tắc quan trọng nhất của code:** `transform.py` có hai hàm tạo feature, một cho train (cả bảng) và một cho API (một dòng).
> Chúng phải luôn cho cùng kết quả. Nếu chỉ sửa một hàm, API vẫn chạy bình thường nhưng **chấm điểm sai mà không báo lỗi**.
> Test `test_batch_and_online_features_match` canh giữ điều này.

---

## 7. Giám sát và tự động retrain

`make monitor` xét ba tín hiệu trên model production hiện tại. Chỉ cần **một** tín hiệu vượt ngưỡng là train lại:

| Tín hiệu | Train lại khi | Cần nhãn? |
|---|---|---|
| Data drift: feature đầu vào bị lệch | ≥ 3 feature có PSI ≥ 0,25 | Không |
| Prediction drift: phân phối điểm bị lệch | PSI của điểm ≥ 0,25 | Không |
| Model drift: model thực sự kém đi | TPR < 60% hoặc FPR > 3% | Có, ≥ 30 ca gian lận |

- Hai tín hiệu đầu cần ít nhất **200** dự đoán của version hiện tại; thiếu thì trạng thái là `insufficient_data`.
- Sau mỗi lần retrain có 60 phút **cooldown**, kể cả khi model mới không được promote.
- `hour_of_day` bị loại khỏi cảnh báo, vì quan sát trong một giờ thì giờ luôn "lệch".
- Báo cáo `status: drift` chưa chắc dẫn tới retrain: một feature lệch là đủ để báo, nhưng phải có 3 mới train lại.

Khi retrain, `ingest.py` ghép log dự đoán với nhãn phản hồi. Giao dịch **không có phản hồi được coi là hợp lệ**,
giống thực tế ngân hàng: không ai khiếu nại nghĩa là ổn.

Dữ liệu mới được chia đôi nếu có từ 40 ca gian lận trở lên: một nửa cho model mới học, một nửa giữ lại để so với champion.
Nếu không làm vậy, dữ liệu mới nhất sẽ nằm hết trong tập test và model mới không được học kiểu gian lận mới trước khi đánh giá.

---

## 8. Muốn sửa X thì mở file nào

| Muốn | Sửa ở | Sau đó |
|---|---|---|
| Bắt nhiều gian lận hơn / ít báo nhầm hơn | `training.threshold` trong `config.yaml` | `make train` |
| Đổi ngưỡng từ chối tự động | `serving.decline_threshold` | Restart API |
| Đổi tham số XGBoost | `training.xgboost` | `make train` |
| Siết / nới điều kiện lên production | `training.promotion` | `make train` |
| Đổi độ nhạy retrain | `monitoring.retrain` | Restart monitor |
| Thêm feature | `transform.py`: `MODEL_FEATURES` và **cả hai** hàm tạo feature | `make test`, `make train`, restart API |
| Thêm trường vào request / response | `schemas.py`, `predictor.py` | `make test` |
| Thêm bước pipeline | `STEPS` trong `run_pipeline.py` | Thêm lệnh vào `Makefile` |

**Thử cấu hình khác mà không sửa file gốc:** tạo `configs/thu_nghiem.yaml`, chỉ ghi phần cần đổi:

```yaml
extends: config.yaml
training:
  threshold:
    strategy: target_fpr
    target_fpr: 0.005
```

```bash
FRAUD_CONFIG=configs/thu_nghiem.yaml PYTHONPATH=src \
  .venv/bin/python -m fraud_detection.training.train --no-promote
```

`--no-promote` lưu model để so sánh mà không đụng tới production. Nếu thích kết quả, promote bằng tay:

```bash
PYTHONPATH=src .venv/bin/python -m fraud_detection.training.registry promote <version>
make rollback   # nếu đổi ý
```

Biến môi trường chỉ ghi đè được một số thứ nhất định (file config, loại registry, địa chỉ MLflow…), không phải mọi khóa trong `config.yaml`.

---

## 9. Quy trình đóng góp

```bash
git switch -c ten-nhanh
# ... sửa code, thêm test ...
make format && make lint && make test
```

Mở pull request: CI chạy lint và test. **Khi merge vào `main`**, CI/CD build image, rồi, nếu máy chủ đã được cấu hình
(biến `DEPLOY_PATH`), tự train và cập nhật production. Vì vậy hãy coi mỗi lần push lên `main` là một lần deploy.

Không commit `creditcard.csv`, model hay khóa bí mật.

---

## 10. Các bẫy thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `Không thấy dữ liệu …` | Chưa có `data/raw/creditcard.csv` |
| `make install` báo sai phiên bản Python | `python3` không nằm trong 3.10–3.12. Xóa `.venv`, rồi tạo lại bằng `python3.12 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"` |
| `ModuleNotFoundError: fraud_detection` | Chạy lệnh bằng Python ngoài `.venv`, hoặc chưa `make install`. Dùng lệnh `make`, hoặc thêm `PYTHONPATH=src` |
| `/ready` trả 503 | Chưa có model production. Chạy `make train`, đợi tối đa 30 giây |
| API không đổi theo config mới | Config chỉ đọc một lần khi khởi động. Restart API |
| Nạp version cũ bằng `/v1/model/reload?version=` rồi nó tự quay lại | Luồng nền luôn đưa API về version production trong 30 giây; với nhiều worker, lệnh này cũng chỉ tác động một worker. Muốn đổi thật, dùng `registry promote` |
| `make monitor` báo `insufficient_data` | Chưa đủ 200 dự đoán cho version *hiện tại*. Sau khi đổi model, số đếm bắt đầu lại từ đầu |
| Gửi nhiều nhãn mà không thấy TPR được xét | Cần ≥ 30 nhãn gian lận; mỗi lần `make simulate` chỉ gửi 20 |
| Train sau khi `make bench` / `make simulate` ra kết quả lạ | Cả hai đều ghi vào log dự đoán. `bench` không gửi nhãn, nên ca gian lận trong đó sẽ bị `ingest` coi là hợp lệ. Xóa `data/monitoring` trước khi `make retrain` |
| `make clean` làm mất model | Đúng thiết kế: lệnh này xóa **toàn bộ** model, MLflow cục bộ và log, chỉ giữ `creditcard.csv` |
| MLflow UI không hiện các lần train, log báo `Blocked cross-origin request from http://0.0.0.0:5000` | Đang mở UI bằng địa chỉ `0.0.0.0`, MLflow chặn vì lý do bảo mật. Mở <http://localhost:5000> |
| Cổng 5000 đã bị dùng | `make mlflow-ui` và Docker cùng dùng cổng 5000. Tắt một bên, hoặc đặt `MLFLOW_PORT` cho Docker |

---

## 11. Giới hạn cần biết

- **Ít dữ liệu gian lận.** Test chỉ có 52 ca, nên PR-AUC 0,751 thực ra nằm đâu đó trong khoảng 0,64–0,86. Đừng kết luận từ chênh lệch 0,01–0,02.
- **Không gọi API với dữ liệu thẻ thô được.** Hệ thống nguồn phải tính sẵn `V1`–`V28` bằng đúng phép biến đổi PCA của bộ dữ liệu gốc, mà phép biến đổi này không được công bố.
- **Không có mã thẻ hay cửa hàng**, nên không thể tạo feature kiểu "thẻ này vừa quẹt 5 lần trong 1 phút".
- **Cache nằm riêng trong từng worker.** Gửi lại cùng giao dịch mà rơi vào worker khác thì nó được chấm lại.
- **API và MLflow không có đăng nhập.** Không mở thẳng ra Internet.

## 12. Bài tập làm quen

1. Chạy hết mục 3, gọi API hai lần với cùng `transaction_id` và so `cached`, `latency_ms`.
2. Đổi `fp_cost` hoặc `strategy`, train với `--no-promote`, rồi so `threshold` và `test_recall` trong MLflow.
3. Thêm feature `is_night` (1 nếu `hour_of_day` < 6). Cố tình chỉ sửa một trong hai hàm trước để thấy test bắt lỗi.
4. Làm cho `make monitor` tự retrain bằng `make simulate-drift`, rồi đọc `data/monitoring/drift_report.json` để tìm lý do.
