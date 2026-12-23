# Nghiên cứu mã nguồn: các bước đọc code từ đầu

Tài liệu này dẫn bạn đọc toàn bộ code của dự án theo 8 bước. Mỗi bước gồm: đọc file nào, đoạn nào quan trọng,
một thí nghiệm để tự thấy kết quả, và câu hỏi kiểm tra. Đáp án ở [cuối tài liệu](#đáp-án).

Bạn cần biết Python cơ bản (hàm, class, dict) và một chút pandas. Nếu chưa biết dự án làm gì, hoặc chưa rõ các từ như
TPR, ngưỡng, drift, hãy đọc [Hướng dẫn cho người mới](HUONG_DAN_NGUOI_MOI.md) trước.

| Bước | Chủ đề | File chính | Độ khó |
|---:|---|---|---|
| [0](#bước-0-chuẩn-bị) | Chuẩn bị, nhìn toàn cảnh | `config.yaml`, `run_pipeline.py` | ★ |
| [1](#bước-1-đọc-dữ-liệu) | Đọc dữ liệu | `data/dataset.py` | ★ |
| [2](#bước-2-tạo-feature) | Tạo feature | `features/transform.py` | ★ |
| [3](#bước-3-đánh-giá-và-chọn-ngưỡng) | Đánh giá, chọn ngưỡng | `training/evaluate.py` | ★★ |
| [4](#bước-4-train-model) | Train model | `training/train.py` | ★★★ |
| [5](#bước-5-lưu-và-đổi-model) | Lưu và đổi model | `training/registry.py` | ★★ |
| [6](#bước-6-api-chấm-điểm) | API chấm điểm | `serving/` | ★★ |
| [7](#bước-7-giám-sát-và-tự-retrain) | Giám sát, tự retrain | `monitoring/`, `data/ingest.py` | ★★ |
| [8](#bước-8-quay-lại-phần-khó) | Phần khó đã bỏ qua | `train.py`, `compare.py` | ★★★ |

> Số dòng trong tài liệu đúng tại thời điểm viết và sẽ lệch khi code thay đổi. Khi đó hãy tìm theo **tên hàm**.

---

## Cách đọc một file

Áp dụng cùng một trình tự cho mọi file:

1. **Docstring đầu file.** File nào quan trọng cũng có một đoạn tiếng Việt nói nó làm gì.
2. **Danh sách hàm**, chưa đọc thân hàm: `grep -nE "^ *(def|class) " <file>`.
3. **Đầu vào và đầu ra** của hàm chính: nhận gì, trả gì, ghi file nào?
4. **Đường chạy bình thường.** Tạm bỏ qua `try/except`, `log.info`, các nhánh "nếu chưa có file".
5. **Chạy thử** với dữ liệu nhỏ, rồi mới đọc các nhánh ngoại lệ.

Khi gặp một hàm lạ, hỏi ai gọi nó: `grep -rn "select_threshold(" src/ scripts/ pipelines/ tests/`.

---

## Bước 0: Chuẩn bị

```bash
make install
make train       # các thí nghiệm ở bước 6 cần có model production
```

Các thí nghiệm bên dưới **dùng chung một phiên Python**, chạy từ thư mục gốc dự án. Mở một lần và giữ nguyên đến hết:

```bash
PYTHONPATH=src .venv/bin/python
```

### Nhìn toàn cảnh

Hệ thống có ba luồng, nối với nhau qua registry và các file log:

```mermaid
flowchart TB
    subgraph A["Luồng train (bước 1-5)"]
        A1[load_training_data] --> A2[time_split] --> A3[build_model_frame] --> A4[XGBClassifier.fit]
        A4 --> A5[select_threshold] --> A6[evaluate + quality gate] --> A7[registry.save / promote]
    end
    subgraph B["Luồng API (bước 6)"]
        B1[app.predict] --> B2[FraudPredictor.predict] --> B3[build_feature_vector] --> B4[booster.predict] --> B5[_decide]
        B5 --> B6[log_prediction]
    end
    subgraph C["Luồng giám sát (bước 7)"]
        C1[drift.run] --> C3[decide]
        C2[live_performance] --> C3
        C3 -->|retrain| C4[ingest]
    end
    A7 -->|model production| B2
    B6 -->|predictions.jsonl| C1
    B6 -->|predictions.jsonl| C2
    C4 -->|production.parquet| A1
```

### Đọc hai file đầu tiên

**`configs/config.yaml`**: lướt qua để biết có những nhóm nào (`paths`, `registry`, `training`, `serving`, `monitoring`).
Chưa cần nhớ giá trị.

**`pipelines/run_pipeline.py`**: đây là mục lục của dự án. Tìm dict `STEPS` (dòng 99): mỗi lệnh `make` về train hoặc giám sát
đều đi qua một dòng trong đó. Ví dụ `make train` → `--steps train` → `step_train()` → `train.train()`.

Các `import` nằm *bên trong* từng hàm `step_*` là có chủ ý: chạy bước nào mới nạp thư viện của bước đó.

---

## Bước 1: Đọc dữ liệu

**File:** `src/fraud_detection/data/dataset.py` (62 dòng), phụ thêm `config.py` (55 dòng).

| Hàm | Làm gì |
|---|---|
| `load_creditcard` (dòng 26) | Đọc CSV → kiểm tra cột → bỏ dòng trùng → gán `transaction_id` → sắp theo `Time` |
| `load_base` (dòng 44) | Như trên, nhưng lấy đường dẫn từ cấu hình |
| `load_training_data` (dòng 54) | Dữ liệu gốc + giao dịch production đã có nhãn (nếu có) |

Đoạn cần đọc kỹ:

```text
df = df[RAW_COLUMNS].drop_duplicates()
df.insert(0, "transaction_id", [f"CC-{i:06d}" for i in df.index])
df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
```

- `drop_duplicates` đứng trước vì nếu giữ dòng trùng, cùng một giao dịch có thể nằm ở cả train lẫn test, làm điểm đẹp giả tạo.
- `df.index` sau khi bỏ trùng vẫn là số dòng **trong file gốc**, nên mã giao dịch không đổi giữa các lần chạy.
- `mergesort` là kiểu sắp xếp ổn định: các giao dịch cùng giây giữ nguyên thứ tự.

**Thí nghiệm:**

```python
from fraud_detection.config import load_config
from fraud_detection.data.dataset import load_base

cfg = load_config()
df = load_base(cfg)
print(df.shape, df["Class"].sum())     # (283726, 32) 473
```

32 cột = 31 cột của file + `transaction_id`.

**Quy ước ngầm cần nhớ:** *thứ tự dòng chính là thứ tự thời gian*. Bước 4 và bước 8 đều dựa vào điều này.

❓ **Câu 1.** Trong `load_training_data`, vì sao dữ liệu production được nối vào cuối mà không sắp lại theo `Time`?

---

## Bước 2: Tạo feature

**File:** `src/fraud_detection/features/transform.py` (39 dòng). File ngắn nhất nhưng quan trọng nhất.

Có hai hàm làm **cùng một việc** theo hai cách:

| Hàm | Dùng khi | Nhận | Trả |
|---|---|---|---|
| `build_model_frame` (dòng 26) | Train | DataFrame nhiều dòng | DataFrame 30 cột |
| `build_feature_vector` (dòng 34) | API | dict một giao dịch | mảng numpy (1, 30) |

Viết hai bản vì tạo DataFrame cho từng giao dịch đơn lẻ chậm hơn nhiều so với mảng numpy.
Cái giá là hai bản phải luôn khớp nhau. `MODEL_FEATURES` cố định thứ tự cột cho cả hai.

**Thí nghiệm:**

```python
import numpy as np
from fraud_detection.features.transform import build_feature_vector, build_model_frame

a = build_model_frame(df.head(1)).to_numpy()
b = build_feature_vector(df.iloc[0].to_dict())
print(a.shape, np.allclose(a, b))      # (1, 30) True
print(build_model_frame(df.head(3))[["V1", "log_amount", "hour_of_day"]])
```

**Đọc test đi kèm:** `test_batch_and_online_features_match` trong `tests/test_dataset.py` làm đúng thí nghiệm trên.

❓ **Câu 2.** Nếu sửa `log_amount` trong `build_model_frame` mà quên `build_feature_vector`, API có báo lỗi không?

---

## Bước 3: Đánh giá và chọn ngưỡng

**File:** `src/fraud_detection/training/evaluate.py` (136 dòng). Chỉ có toán, không đọc ghi file, nên dễ thử.

Đọc theo thứ tự:

1. `evaluate` (dòng 30): nhận nhãn thật, điểm, ngưỡng → trả dict các thước đo.
2. `select_threshold` (dòng 100): chọn ngưỡng theo một trong bốn chiến lược `f1`, `target_fpr`, `target_recall`, `cost`.
3. `operating_curve` (dòng 65): khó nhất, đọc sau cùng.

**Ý tưởng của `operating_curve`:** sắp giao dịch theo điểm giảm dần rồi đi từ trên xuống. Dừng ở dòng nào nghĩa là "gắn cờ mọi
giao dịch từ đầu tới đây". `np.cumsum` đếm luôn số gian lận bắt được và số báo nhầm tại *mọi* điểm dừng, trong một lần tính.

**Thí nghiệm** với 8 giao dịch, 3 trong số đó là gian lận:

```python
from fraud_detection.training.evaluate import evaluate, select_threshold

y = np.array([0, 0, 0, 0, 1, 0, 1, 1])                             # nhãn thật
s = np.array([0.01, 0.02, 0.05, 0.10, 0.30, 0.40, 0.80, 0.95])     # điểm của model
amt = np.array([20.0, 5, 50, 10, 15, 30, 200, 500])                # số tiền

for t in (0.3, 0.5):
    m = evaluate(y, s, t)
    print(t, {k: round(m[k], 3) for k in ("precision", "recall", "tp", "fp", "fn")})
# 0.3 {'precision': 0.75, 'recall': 1.0, 'tp': 3, 'fp': 1, 'fn': 0}
# 0.5 {'precision': 1.0, 'recall': 0.667, 'tp': 2, 'fp': 0, 'fn': 1}

print(select_threshold(y, s, "cost", amounts=amt, fp_cost=10))     # 0.3
print(select_threshold(y, s, "cost", amounts=amt, fp_cost=20))     # 0.8
```

Vì sao ngưỡng nhảy từ 0,3 lên 0,8? Giao dịch gian lận điểm 0,30 chỉ trị giá 15 EUR. Muốn bắt nó phải chấp nhận một báo nhầm (điểm 0,40):

| Ngưỡng | Bỏ lọt | Báo nhầm | Chi phí khi `fp_cost=10` | Chi phí khi `fp_cost=20` |
|---:|---:|---:|---:|---:|
| 0,3 | 0 EUR | 1 | **10** | 20 |
| 0,8 | 15 EUR | 0 | 15 | **15** |

❓ **Câu 3.** Với `fp_cost` bằng bao nhiêu thì hai ngưỡng có chi phí bằng nhau?

---

## Bước 4: Train model

**File:** `src/fraud_detection/training/train.py` (297 dòng). Hàm `train()` (dòng 103) dài khoảng 180 dòng.
**Đừng đọc liền một mạch.** Nó là chuỗi các khối:

| Dòng | Khối | Lần đọc đầu |
|---|---|---|
| 105–109 | Nạp cấu hình, registry, dữ liệu | Đọc |
| 110 | `time_split`: chia 70/15/15 | Đọc |
| 111–113 | `split_new_window` | **Bỏ qua**, xem bước 8 |
| 114–115 | Tạo feature và nhãn | Đọc |
| 124–138 | Tạo `XGBClassifier` và `fit` | Đọc |
| 141–148 | Chọn ngưỡng trên validation, đo trên test | **Đọc kỹ** |
| 150–160 | Quality gate: hai ngưỡng tối thiểu | Đọc |
| 162–211 | So với champion | **Bỏ qua**, xem bước 8 |
| 213–237 | Refit trên toàn bộ dữ liệu | Đọc |
| 239–274 | Gom metadata, lưu vào registry | Lướt |
| 277–281 | Promote nếu đạt | Đọc |

Đoạn cốt lõi (rút gọn):

```text
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])     # học trên train, dừng sớm theo validation
valid_scores = model.predict_proba(X_valid)[:, 1]
threshold = threshold_for(cfg, y_valid, valid_scores, ...)     # chọn ngưỡng trên validation
test_scores = model.predict_proba(X_test)[:, 1]
metrics = {"test": evaluate(y_test, test_scores, threshold)}   # chỉ đo trên test
```

Test chỉ xuất hiện ở bước đo. Nó không được tham gia chọn bất cứ thứ gì, nên con số trên test mới đáng tin.

Vài chi tiết dễ vướng:

- `predict_proba(...)[:, 1]`: cột 0 là xác suất hợp lệ, cột 1 là xác suất gian lận.
- `reasons` rỗng nghĩa là **đạt** gate. Mỗi điều kiện trượt thêm một chuỗi vào danh sách này.
- `n_trees = model.best_iteration + 1`: XGBoost đếm từ 0, nên vòng tốt nhất 71 tương ứng 72 cây.

**Thí nghiệm** (không ghi gì xuống đĩa):

```python
from fraud_detection.training.train import time_split

tr, va, te = time_split(df, 0.15, 0.15)
print([len(d) for d in (tr, va, te)])                # [198608, 42559, 42559]
print([int(d["Class"].sum()) for d in (tr, va, te)]) # [366, 55, 52]
print(tr["Time"].max() <= va["Time"].min())          # True: không trộn tương lai vào quá khứ
```

❓ **Câu 4.** Sau refit, vì sao không đo lại model mới trên tập test?

---

## Bước 5: Lưu và đổi model

**File:** `src/fraud_detection/training/registry.py` (196 dòng).

Đọc class `ModelRegistry` (dòng 51) trước: nó lưu model bằng thư mục và file JSON, nhìn thấy được bằng mắt.

| Hàm | Làm gì |
|---|---|
| `save` (dòng 63) | Ghi `model.json`, `metadata.json`, `reference_stats.json` |
| `promote` (dòng 78) | Đổi con trỏ trong `production.json`, thêm một dòng lịch sử |
| `rollback` (dòng 96) | Promote lại version áp chót trong lịch sử |
| `load` (dòng 123) | Trả `LoadedModel`: booster + metadata, gồm cả ngưỡng |

Hai kỹ thuật đáng chú ý:

- **Ghi atomic** trong `promote`: ghi ra file `.tmp` rồi `replace`. API đọc đúng lúc đó sẽ thấy bản cũ hoặc bản mới,
  không bao giờ thấy file ghi dở.
- **Kiểm tra tên version** bằng `VERSION_PATTERN` trong `load`: chặn người gọi API truyền `../../etc` để đọc file ngoài thư mục.

Sau đó mở `mlflow_registry.py` (bản dùng **mặc định**). Nó có cùng các hàm với cùng ý nghĩa, chỉ khác nơi lưu:

| Khái niệm | `ModelRegistry` | `MlflowModelRegistry` |
|---|---|---|
| Model production là | nội dung `production.json` | version mang alias `production` |
| Metadata | file `metadata.json` | artifact `bundle/metadata.json` của run |
| Lịch sử promote | trong `production.json` | tag `production_history` |

`get_registry()` (dòng 150) chọn một trong hai. Phần còn lại của dự án không cần biết đang dùng bản nào.

❓ **Câu 5.** Gọi `rollback()` hai lần liên tiếp thì model production là version nào? (Gợi ý: `rollback` gọi `promote`.)

---

## Bước 6: API chấm điểm

**File:** `src/fraud_detection/serving/`. Đọc `schemas.py` → `predictor.py` → `app.py`.

**`schemas.py`**: định dạng request và response. `create_model` sinh tự động 28 trường `V1`…`V28` thay vì viết tay.

**`predictor.py`**: mọi logic nằm ở đây. Đọc `predict` (dòng 110):

| Dòng | Việc |
|---|---|
| 114 | Đã chấm `transaction_id` này chưa? Có thì trả luôn kết quả cũ |
| 120 | `model = self.model`: giữ một bản cho cả request, kể cả khi model được thay giữa chừng |
| 125 | Tạo feature |
| 127 | Tính xác suất |
| 128 | Tính SHAP; `[:-1]` bỏ cột cuối là giá trị nền, không thuộc feature nào |
| 131 | Lấy 3 feature đẩy điểm lên nhiều nhất |
| 150–156 | Lưu cache, chuẩn bị thông tin để ghi log |

**`app.py`**: chỉ nối HTTP với predictor. Tất cả nằm trong `create_app` (dòng 85):

- `lifespan` (dòng 89): phần trước `yield` chạy khi bật server, phần sau chạy khi tắt.
- `watch` (dòng 103): luồng nền, cứ 30 giây gọi `refresh_if_changed()` để tự chuyển sang model mới.
- `background.add_task(...)` (dòng 162): ghi log *sau khi* đã trả lời khách.

`create_app(predictor=None)` nhận predictor từ ngoài để test có thể đưa vào một model giả nhỏ.

**Thí nghiệm** (gọi thẳng predictor, không cần bật server):

```python
from fraud_detection.serving.predictor import FraudPredictor
from fraud_detection.serving.schemas import _EXAMPLE, TransactionRequest
from fraud_detection.training.registry import get_registry

p = FraudPredictor(get_registry(cfg), cfg)      # không truyền prediction_log nên không ghi log
_ = p.load_model()
req = TransactionRequest(**_EXAMPLE)            # một giao dịch gian lận thật
resp, log_info = p.predict(req)
print(resp["fraud_probability"], resp["decision"], resp["cached"])    # 0.917957 DECLINE False
resp, log_info = p.predict(req)
print(resp["cached"], log_info)                                       # True None
print([p._decide(x, p.model.threshold) for x in (0.05, 0.5, 0.95)])   # ['APPROVE', 'REVIEW', 'DECLINE']
```

Báo `Chưa có model…` nghĩa là chưa chạy `make train`.

**Dừng giữa chừng để xem biến:** thêm `breakpoint()` ngay sau dòng 127 của `predictor.py`, rồi ở terminal khác chạy:

```bash
.venv/bin/python -m pytest tests/test_api.py -k response_shape -s
```

Khi dừng: `p prob` in biến, `n` sang dòng tiếp, `c` chạy tiếp, `q` thoát. Nhớ xóa `breakpoint()`.

❓ **Câu 6.** Lần gọi thứ hai trả `log_info = None`. Nếu vẫn ghi log thì giám sát sẽ sai ở đâu?

---

## Bước 7: Giám sát và tự retrain

Đọc `step_monitor` (dòng 61) trong `run_pipeline.py` để thấy cả vòng lặp, rồi tới từng phần:

| Thứ tự | Hàm | Làm gì |
|---:|---|---|
| 1 | `decide`, `retrain_policy.py:50` | Nhận số liệu, trả có retrain hay không, và vì sao |
| 2 | `live_performance`, `retrain_policy.py:24` | Ghép log với nhãn phản hồi → TPR, FPR thực tế |
| 3 | `psi`, `drift.py:51` | Đo độ lệch giữa hai phân phối |
| 4 | `run`, `drift.py:105` | Tính PSI cho mọi feature từ log |
| 5 | `logged_transactions`, `ingest.py:43` | Log API → dòng dữ liệu train |
| 6 | `ingest`, `ingest.py:63` | Gộp vào `production.parquet`; chạy lại nhiều lần vẫn an toàn |

`decide` không đọc file, không gọi đồng hồ: thời gian `now` được truyền vào. Nhờ vậy test cooldown không phải chờ 60 phút.

**Thí nghiệm PSI:** lúc train, feature chia đều 4 khoảng, mỗi khoảng 25%. Thực tế lệch dần:

```python
from fraud_detection.monitoring.drift import psi

base = [0.25] * 4
print(round(psi(base, [0.25, 0.25, 0.25, 0.25]), 3))    # 0.0    giống hệt
print(round(psi(base, [0.20, 0.25, 0.25, 0.30]), 3))    # 0.02   ổn định
print(round(psi(base, [0.10, 0.20, 0.30, 0.40]), 3))    # 0.228  cảnh báo
print(round(psi(base, [0.05, 0.15, 0.30, 0.50]), 3))    # 0.555  lệch đáng kể (>= 0.25)
```

**Thí nghiệm `decide`:** model chỉ bắt được 50% gian lận (dưới mức 60%):

```python
from datetime import datetime, timezone
from fraud_detection.monitoring.retrain_policy import decide

now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
perf = {"n_fraud_labeled": 40, "tpr": 0.5, "fpr": 0.001}
print(decide({}, perf, {}, cfg, now)["reasons"])                               # ['model drift: TPR thực tế 0.500 < 0.6']
print(decide({}, {**perf, "n_fraud_labeled": 10}, {}, cfg, now)["retrain"])    # False: quá ít nhãn
vua_train = {"last_retrain_at": "2026-01-01T11:30:00+00:00"}
print(decide({}, perf, vua_train, cfg, now)["retrain"])                        # False: đang cooldown
```

❓ **Câu 7.** Data drift không cần nhãn, model drift cần nhãn. Vì sao vẫn cần cả hai?

---

## Bước 8: Quay lại phần khó

### `split_new_window` (`train.py:57`)

Vấn đề: dữ liệu mới nằm cuối, mà 15% cuối là test. Kiểu gian lận vừa xuất hiện sẽ rơi hết vào test, nên model mới bị
*kiểm tra* về nó mà chưa từng được *học*.

Cách giải:

1. `n_rows_seen` trong metadata của champion cho biết nó đã thấy bao nhiêu dòng đầu. Các dòng sau đó là dữ liệu mới.
2. Có dưới 40 ca gian lận mới (2 × `min_oos_positives`) thì thôi, giữ nguyên cách chia.
3. Nếu đủ, chia đôi bằng băm `transaction_id`: nửa A vào train, nửa B ở lại để so sánh.

Dùng băm thay vì ngẫu nhiên để một giao dịch luôn rơi vào cùng một nửa ở mọi lần chạy.

### So champion với challenger (`train.py:162`)

Chỉ so trên dữ liệu cả hai chưa thấy (`oos`, viết tắt của *out-of-sample*). Đọc từng nhánh:

| Tình huống | Kết quả |
|---|---|
| Chưa có champion | Chỉ cần đạt hai ngưỡng tối thiểu |
| Champion dùng bộ feature khác | Bỏ qua so sánh |
| Dưới 20 ca gian lận mới | Bỏ qua so sánh |
| Challenger kém hơn quá 0,01 PR-AUC | **Trượt** |
| Champion cũng dưới 0,60 trên dữ liệu mới | Miễn ngưỡng tối thiểu, chỉ cần không kém champion |

Đọc cùng `test_new_window_split_halves_unseen_rows` trong `tests/test_mlops.py`.

### `compare.py` (897 dòng)

Chỉ phục vụ `make compare`. Đọc `run()` (dòng 829) trước, rồi `fit_random_forest`, `fit_isolation_forest`, `fit_autoencoder`.
Phần vẽ hình và viết báo cáo (dòng 346–790) có thể bỏ qua.

---

## Các mẫu code lặp lại trong dự án

| Gặp | Nghĩa | Ví dụ |
|---|---|---|
| `from __future__ import annotations` | Cho phép viết kiểu như `str \| None` mà Python không tính ngay | Đầu hầu hết các file |
| `@lru_cache(maxsize=1)` | Chạy một lần rồi nhớ kết quả; vì vậy sửa config phải restart | `config.py`, `load_config` |
| `@dataclass` | Class chỉ để chứa dữ liệu | `LoadedModel` |
| `@property` | Gọi như thuộc tính, không cần `()` | `model.threshold` |
| `with self._lock:` | Mỗi lúc chỉ một luồng được vào đoạn này | `LRUCache` |
| `{**a, "k": v}` | Dict mới: chép `a`, rồi ghi đè `k` | `predictor.predict` |
| `import` trong hàm | Chỉ nạp khi cần, hoặc tránh import vòng | `get_registry` |
| JSONL | File text, mỗi dòng một JSON, ghi thêm vào cuối rất rẻ | `predictions.jsonl` |

---

## Kiểm tra xem đã hiểu chưa

Làm theo thứ tự, mỗi bài trên một nhánh git riêng:

1. **Dễ.** Tự vẽ lại sơ đồ ở bước 0 mà không nhìn.
2. **Vừa.** Cho response trả thêm trường `amount`. Cần sửa `schemas.py` và `predictor.py`. Chạy `make test`.
3. **Vừa.** Viết test cho `decide`: FPR = 5% với đủ nhãn thì phải retrain. So với test có sẵn trong `tests/test_mlops.py`.
4. **Khó.** Thêm chiến lược ngưỡng `target_precision` vào `select_threshold`, kèm test.

---

## Đáp án

<details>
<summary>Mở khi đã tự trả lời</summary>

1. `Time` của giao dịch production tính từ 00:00 trong ngày, không nối tiếp mốc của file gốc. Sắp lại theo `Time` sẽ trộn giao dịch mới
   vào giữa dữ liệu cũ, làm hỏng quy ước "thứ tự dòng là thứ tự thời gian".
2. Không. API vẫn chạy và trả kết quả, nhưng điểm sai vì model nhận giá trị khác với lúc học. Chỉ có test phát hiện được.
3. 15 EUR, bằng đúng số tiền của giao dịch gian lận bị bỏ lọt.
4. Vì model refit đã học cả tập test. Đo trên dữ liệu đã học sẽ cho kết quả đẹp giả tạo.
5. Quay lại version ban đầu. Đang ở B sau A: lần một về A và lịch sử thành A, B, A; lần hai lấy phần tử áp chót là B.
   Vì vậy `rollback` không đi lùi mãi được; muốn về xa hơn hãy dùng `promote <version>`.
6. Một giao dịch gửi lại sẽ được đếm nhiều lần, làm lệch cả PSI lẫn TPR/FPR.
7. Nhãn gian lận thường về chậm (khách khiếu nại sau nhiều ngày), nên cần data drift để cảnh báo sớm. Nhưng dữ liệu lệch chưa chắc model đã kém,
   và kiểu gian lận mới có thể làm model kém đi mà phân phối chung hầu như không đổi; chỉ nhãn thật mới cho biết điều đó.

</details>
