# Mô tả dữ liệu `creditcard.csv` và cách chia tập train / validation / test

Tài liệu này mô tả file dữ liệu được cấp, các bước tiền xử lý, và cách dự án chia dữ liệu thành
ba tập train, validation, test: chia ở đâu trong code, theo tỉ lệ nào, và mỗi tập được dùng vào việc gì.

Mọi con số dưới đây được tính trực tiếp từ file dữ liệu và code của dự án.

---

## 1. Thông tin chung về file

| Thuộc tính | Giá trị |
|---|---|
| Đường dẫn | `data/raw/creditcard.csv` (khóa `paths.dataset` trong `configs/config.yaml`) |
| Dung lượng | ~151 MB |
| Số dòng | 284.807 giao dịch |
| Số cột | 31: `Time`, `V1`…`V28`, `Amount`, `Class` |
| Kiểu dữ liệu | 30 cột số thực (`float64`), `Class` là số nguyên (`int64`) |
| Giá trị thiếu | Không có |
| Khoảng thời gian | 2 ngày liên tiếp (`Time` từ 0 đến 172.792 giây ≈ 48 giờ) |
| Thứ tự | Đã sắp xếp tăng dần theo `Time` |
| Đơn vị tiền | EUR |

File không nằm trong git (thư mục `data/` có trong `.gitignore`). Nếu không tìm thấy file, code
báo lỗi rõ ràng: `Không thấy dữ liệu …: đặt file creditcard.csv được cấp vào đây`.

---

## 2. Ý nghĩa các cột

| Cột | Ý nghĩa | Ghi chú |
|---|---|---|
| `Time` | Số giây tính từ giao dịch đầu tiên trong file | 0 → 172.792. Dự án suy ra giờ trong ngày bằng `(Time mod 86400) / 3600` |
| `V1` … `V28` | 28 thành phần chính (PCA) của các thuộc tính gốc | Đã ẩn danh để bảo mật; trung bình ≈ 0, độ lệch chuẩn giảm dần từ ~1,96 (`V1`) đến ~0,33 (`V28`); giá trị nhỏ nhất −113,7, lớn nhất 120,6 |
| `Amount` | Số tiền giao dịch (EUR) | Không qua PCA, giữ nguyên giá trị gốc |
| `Class` | Nhãn | `1` = gian lận, `0` = hợp lệ |

Vì `V1`–`V28` là kết quả PCA nên không biết được ý nghĩa nghiệp vụ của từng cột. Hệ thống nguồn
phải áp dụng đúng phép biến đổi PCA đó trước khi gửi giao dịch tới API (xem mục 2.1).

### 2.1 PCA là gì?

**PCA (Principal Component Analysis, phân tích thành phần chính)** là phương pháp biến đổi một tập
thuộc tính ban đầu (thường có tương quan với nhau) thành một tập thuộc tính mới gọi là **thành phần chính**,
với ba tính chất:

1. **Không tương quan với nhau:** mỗi thành phần chính mang một phần thông tin riêng, không trùng lặp.
2. **Sắp theo lượng thông tin giảm dần:** thành phần thứ nhất giữ được nhiều biến thiên (phương sai)
   của dữ liệu nhất, thành phần thứ hai giữ nhiều thứ hai, v.v.
3. **Là tổ hợp tuyến tính của các thuộc tính gốc:** mỗi thành phần là một tổng có trọng số của tất cả
   thuộc tính ban đầu.

**Cách tính**, với vector thuộc tính gốc `x` của một giao dịch:

1. Trừ đi giá trị trung bình `μ` của từng thuộc tính (đưa dữ liệu về tâm 0), thường chuẩn hóa thêm về cùng thang đo.
2. Tính ma trận hiệp phương sai giữa các thuộc tính.
3. Tìm các **vector riêng** của ma trận này (các "hướng" dữ liệu biến thiên nhiều nhất), sắp theo **giá trị riêng**
   giảm dần. Mỗi giá trị riêng chính là phương sai của thành phần tương ứng.
4. Chiếu dữ liệu lên các hướng đó: `z = Wᵀ · (x − μ)`, trong đó các cột của `W` là các vector riêng.
   `z₁, z₂, …` chính là `V1, V2, …` trong file.

Ví dụ trực quan: dữ liệu 2 chiều phân bố thành một đám mây hình elip nằm chéo. PCA xoay hệ trục sao cho
trục thứ nhất nằm dọc theo chiều dài elip (biến thiên nhiều nhất), trục thứ hai vuông góc với nó.

**Vì sao bộ dữ liệu dùng PCA?** Các thuộc tính gốc của giao dịch thẻ (thông tin chủ thẻ, merchant, thiết bị…)
là dữ liệu nhạy cảm. Bên cung cấp dữ liệu công bố kết quả PCA thay cho dữ liệu gốc để **ẩn danh**:
người dùng vẫn huấn luyện được mô hình, nhưng không suy ngược ra thông tin khách hàng vì không có `μ` và `W`.
Chỉ `Time` và `Amount` được giữ nguyên.

**Kiểm chứng trên chính file dữ liệu:**

| Tính chất của PCA | Quan sát trong `creditcard.csv` |
|---|---|
| Dữ liệu được đưa về tâm 0 | Trung bình mọi cột `V1`–`V28` ≈ 0 (sai lệch < 10⁻¹⁴) |
| Các thành phần không tương quan | Hệ số tương quan lớn nhất giữa hai cột V bất kỳ ≈ 2·10⁻¹⁴, tức bằng 0 |
| Sắp theo phương sai giảm dần | Độ lệch chuẩn giảm đều: `V1` 1,96 → `V2` 1,65 → `V3` 1,52 → … → `V27` 0,40 → `V28` 0,33 |
| Thành phần đầu giữ nhiều thông tin nhất | 5 cột đầu (`V1`–`V5`) chiếm ~42% tổng phương sai của 28 cột |
| `Amount` không qua PCA | `Amount` vẫn tương quan với các cột V (mạnh nhất với `V2`, độ lớn hệ số tương quan 0,53) |

**Hệ quả cho dự án:**

- **Không giải thích được bằng nghiệp vụ:** SHAP cho biết `V14` đẩy điểm gian lận lên, nhưng không thể nói `V14`
  là "khoảng cách địa lý" hay "loại merchant".
- **Không cần chuẩn hóa thêm:** các cột V đã cùng tâm 0 và cùng thang đo nên dự án giữ nguyên, chỉ biến đổi `Amount`
  (lấy log) và `Time` (đổi ra giờ trong ngày).
- **Ràng buộc khi triển khai:** giao dịch mới phải được biến đổi bằng **đúng** `μ` và `W` mà bên cung cấp đã dùng,
  ở hệ thống nguồn, trước khi gọi API. Dự án không có `μ`, `W` nên API nhận trực tiếp `V1`–`V28`.

### Thống kê cột `Amount`

| | Nhỏ nhất | Trung vị | Trung bình | Phân vị 99% | Lớn nhất |
|---|---:|---:|---:|---:|---:|
| Toàn bộ | 0,00 | 22,00 | 88,35 | 1.017,97 | 25.691,16 |
| Giao dịch hợp lệ | | 22,00 | 88,29 | | 25.691,16 |
| Giao dịch gian lận | | 9,25 | 122,21 | | 2.125,87 |

- Phân phối lệch phải rất mạnh, nên dự án dùng `log(1 + Amount)` làm feature.
- Có 1.825 giao dịch với `Amount = 0`.
- Giao dịch gian lận có trung vị nhỏ hơn (9,25 so với 22) nhưng trung bình lớn hơn: phần lớn là giao dịch nhỏ, xen lẫn một số giao dịch rất lớn.

---

## 3. Phân phối nhãn: mất cân bằng nghiêm trọng

| Nhãn | Số giao dịch | Tỉ lệ |
|---|---:|---:|
| Hợp lệ (`Class = 0`) | 284.315 | 99,827% |
| Gian lận (`Class = 1`) | 492 | 0,173% |

Cứ khoảng 578 giao dịch hợp lệ mới có 1 giao dịch gian lận. Hệ quả:

- **Accuracy vô nghĩa:** mô hình đoán "hợp lệ" cho mọi giao dịch vẫn đúng 99,83% mà không bắt được ca nào.
- **Thước đo chính là PR-AUC** (diện tích dưới đường Precision–Recall); ROC-AUC dễ cao giả tạo.
- **Ngưỡng quyết định** được chọn theo chi phí, không dùng ngưỡng mặc định 0,5.

### Theo thời gian

| | Số giao dịch | Số gian lận |
|---|---:|---:|
| Ngày 1 (`Time` < 86.400) | 144.786 | 281 |
| Ngày 2 | 140.021 | 211 |

Ban đêm (0h–6h) chỉ chiếm 8,4% số giao dịch nhưng tỉ lệ gian lận là 0,52%, cao gấp ~3,7 lần ban ngày (0,14%).
Đây là lý do dự án thêm feature `hour_of_day`.

---

## 4. Tiền xử lý khi đọc file

Thực hiện trong `load_creditcard()` (`src/fraud_detection/data/dataset.py:26`):

1. **Kiểm tra schema:** file phải có đủ 31 cột; thiếu cột thì báo lỗi `sai schema creditcard.csv`.
2. **Bỏ dòng trùng lặp** (dòng 35): file có **1.081 dòng trùng hoàn toàn** (19 trong số đó là gian lận).
   Nếu giữ lại, cùng một giao dịch có thể rơi vào cả train lẫn test, làm kết quả đánh giá đẹp giả tạo.
3. **Gán `transaction_id`** (dòng 36): `CC-` + số thứ tự dòng trong file gốc, ví dụ `CC-000000` … `CC-284806`.
   Mã này ổn định giữa các lần chạy, dùng để chia nhóm khi retrain.
4. **Sắp xếp theo `Time`** (dòng 37), dùng thuật toán sắp xếp ổn định (`mergesort`) nên các dòng cùng `Time`
   giữ nguyên thứ tự gốc.

Kết quả sau tiền xử lý:

| | Trước | Sau |
|---|---:|---:|
| Số giao dịch | 284.807 | **283.726** |
| Số gian lận | 492 | **473** |
| Tỉ lệ gian lận | 0,173% | **0,167%** (≈ 1 : 599) |

### Feature đưa vào mô hình (30 feature)

Tính trong `src/fraud_detection/features/transform.py`, dùng chung cho cả training và API:

| Feature | Cách tính |
|---|---|
| `V1` … `V28` | Giữ nguyên |
| `log_amount` | `log(1 + Amount)` |
| `hour_of_day` | `(Time mod 86400) / 3600`, trong khoảng [0, 24) |

Cột `Time` và `Amount` gốc không đưa trực tiếp vào mô hình. `Amount` vẫn được giữ lại để tính chi phí
(tiền gian lận bị bỏ lọt) khi chọn ngưỡng.

---

## 5. Cách chia train / validation / test

### 5.1 Nguyên tắc: chia theo thời gian, không xáo trộn

Dữ liệu đã sắp theo `Time`, nên dự án cắt theo **vị trí dòng**: phần đầu làm train, phần giữa làm
validation, phần cuối làm test. Không dùng `train_test_split` ngẫu nhiên vì:

- Trong thực tế, model được train trên quá khứ và dùng để dự đoán **tương lai**. Chia theo thời gian mô phỏng đúng điều đó.
- Chia ngẫu nhiên cho phép model "nhìn thấy tương lai" lúc train, nên kết quả trên test thường lạc quan hơn thực tế.

### 5.2 Tỉ lệ và vị trí trong code

Tỉ lệ đặt trong `configs/config.yaml`:

```yaml
training:
  valid_fraction: 0.15   # 15% validation
  test_fraction: 0.15    # 15% test  -> train = 70%
```

Hàm chia: `time_split()` (`src/fraud_detection/training/train.py:44`):

```python
def time_split(df, valid_frac, test_frac):
    n = len(df)
    i_valid = int(n * (1 - valid_frac - test_frac))  # = int(283726 * 0.70) = 198608
    i_test = int(n * (1 - test_frac))  # = int(283726 * 0.85) = 241167
    return df.iloc[:i_valid], df.iloc[i_valid:i_test], df.iloc[i_test:]
```

Hàm này được gọi ở hai nơi:

| Nơi gọi | Mục đích | Dữ liệu đầu vào |
|---|---|---|
| `train()`, `train.py:110` (`make train`) | Huấn luyện model production | `creditcard.csv` + dữ liệu production đã gán nhãn (nếu có) |
| `build_data()`, `compare.py:796` (`make compare`) | So sánh 4 mô hình, viết báo cáo | Chỉ `creditcard.csv` (để kết quả tái lập được) |

### 5.3 Kết quả chia

| Tập | Tỉ lệ | Dòng (vị trí) | Số giao dịch | Số gian lận | Tỉ lệ gian lận | Khoảng thời gian | Tổng tiền gian lận |
|---|---:|---|---:|---:|---:|---|---:|
| **Train** | 70% | 0 → 198.607 | 198.608 | 366 | 0,184% | giờ 0,0 → 36,9 | 44.026 EUR |
| **Validation** | 15% | 198.608 → 241.166 | 42.559 | 55 | 0,129% | giờ 36,9 → 42,0 | 8.396 EUR |
| **Test** | 15% | 241.167 → 283.725 | 42.559 | 52 | 0,122% | giờ 42,0 → 48,0 | 6.169 EUR |

```
Time (giờ)  0                                    36,9        42,0        48,0
            |============ TRAIN (70%) ============|== VALID ==|== TEST ===|
            ngày 1 (0–24h) + sáng/trưa ngày 2      chiều ngày 2  tối ngày 2
```

Một số điểm cần lưu ý:

- **Tỉ lệ gian lận giảm dần** từ train (0,184%) sang test (0,122%), vì ngày 2 ít gian lận hơn ngày 1.
  Đây là một dạng dịch chuyển dữ liệu thật mà chia theo thời gian giữ lại được.
- **Validation và test chỉ có 55 và 52 ca gian lận**, nên metric dao động khá lớn. Vì vậy báo cáo luôn
  kèm khoảng tin cậy 95% (bootstrap 300 lần).
- **Test chỉ là ~6 giờ cuối của ngày 2** (tối), không bao phủ đủ một chu kỳ ngày đêm.
- Ranh giới cắt theo số dòng nên **các giao dịch cùng một giây có thể nằm ở hai tập liền kề**: dòng cuối
  của train và dòng đầu của validation đều có `Time = 132.906`, tương tự ở mốc `Time = 151.320`. Ảnh hưởng
  rất nhỏ vì đây là các giao dịch khác nhau (dòng trùng đã bị loại).

### 5.4 Mỗi tập được dùng vào việc gì

| Tập | Dùng để | Vị trí trong code |
|---|---|---|
| **Train** | Học tham số mô hình (các cây XGBoost) | `model.fit(X_train, …)`, `train.py:138` |
| **Validation** | (1) **Early stopping:** dừng thêm cây khi PR-AUC trên validation không tăng sau 50 vòng (kết quả: 72 cây) | `eval_set=[(X_valid, y_valid)]`, `train.py:138` |
| | (2) **Chọn ngưỡng REVIEW** theo chiến lược chi phí (kết quả: 0,124) | `threshold_for(...)`, `train.py:142` |
| **Test** | (1) **Đánh giá cuối cùng:** PR-AUC, recall, FPR… ghi vào metadata model | `evaluate(y_test, …)`, `train.py:146` |
| | (2) **Quality gate:** model chỉ được promote nếu PR-AUC ≥ 0,60 và recall ≥ 0,50 trên test | `train.py`, phần quality gate |
| | (3) **So sánh champion / challenger** trên phần dữ liệu model cũ chưa thấy | `train.py:182–183` |
| | (4) **Phân phối tham chiếu cho giám sát drift:** PSI so với phân phối feature và score trên test | `build_reference(X_test, …)`, `train.py:273` |
| | (5) **Mô phỏng traffic:** `make simulate` phát lại giao dịch lấy từ 15% cuối | `scripts/simulate_traffic.py:31` |

Nguyên tắc: **tập test không được dùng để chọn bất cứ thứ gì** (số cây, ngưỡng, siêu tham số). Mọi lựa
chọn đều làm trên validation, test chỉ để đo. Vì vậy số liệu trên test là ước lượng trung thực cho dữ liệu tương lai.

### 5.5 Sau khi đánh giá: refit trên toàn bộ dữ liệu

Khi model qua quality gate (`train.py:218`, bật bằng `refit_on_full_data: true`), dự án **train lại một
model mới trên cả train + validation + test**, giữ nguyên số cây đã chọn (72). Model refit này mới là model
được lưu và đưa lên production, để học được cả những giao dịch mới nhất.

Số liệu đánh giá trong metadata vẫn là của model trước khi refit, đo trên test chưa từng thấy.
Metadata cũng lưu `n_rows_seen`: số dòng model đã thấy, dùng cho lần retrain sau.

---

## 6. Khi có dữ liệu production (vòng retrain)

Khi chạy `make retrain` (hoặc monitor tự kích hoạt), giao dịch thật từ API cùng nhãn phản hồi được ghi vào
`data/raw/production.parquet` (cùng schema với `creditcard.csv`) và **nối vào sau** bộ gốc trong
`load_training_data()` (`dataset.py:54`). Vì nối vào cuối nên thứ tự dòng vẫn là thứ tự thời gian, và
`time_split()` hoạt động như trên.

Có một vấn đề: chia theo thời gian sẽ đẩy toàn bộ dữ liệu mới nhất vào tập test, nên model mới không bao giờ
học được kiểu gian lận vừa xuất hiện. `split_new_window()` (`train.py:57`) xử lý bằng cách:

1. Lấy các dòng mà model production **chưa từng thấy** (vị trí ≥ `n_rows_seen`).
2. Nếu có ít nhất 40 ca gian lận mới, chia đôi các dòng này theo băm `transaction_id`:
   - **Nửa A** chuyển vào tập train, để model mới học được dữ liệu mới.
   - **Nửa B** giữ lại trong test, để so sánh model cũ (champion) và model mới (challenger) công bằng,
     vì cả hai đều chưa thấy nửa này.
3. Model mới chỉ được promote nếu không kém model cũ quá 0,01 PR-AUC trên nửa B.

---

## 7. Tóm tắt

| Câu hỏi | Trả lời |
|---|---|
| File nào? | `data/raw/creditcard.csv`: 284.807 giao dịch, 31 cột, 2 ngày |
| Tiền xử lý? | Bỏ 1.081 dòng trùng → 283.726 giao dịch, 473 gian lận; sắp theo `Time` |
| Chia thế nào? | Theo thời gian, không xáo trộn: 70% train / 15% validation / 15% test |
| Chia ở đâu? | `time_split()` trong `src/fraud_detection/training/train.py`; tỉ lệ trong `configs/config.yaml` |
| Validation dùng làm gì? | Early stopping và chọn ngưỡng |
| Test dùng làm gì? | Chỉ để đo: metric cuối, quality gate, so champion/challenger, tham chiếu drift |
