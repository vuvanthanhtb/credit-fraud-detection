# Báo cáo so sánh mô hình & tối ưu hóa FPR/TPR

*Hệ thống Phát hiện Giao dịch Gian lận Tín dụng — sinh tự động lúc 2026-12-19 15:02 UTC bởi `make compare`*

Dữ liệu: `creditcard.csv` được cấp: giao dịch thẻ của chủ thẻ châu Âu trong 2 ngày. Feature V1–V28 là thành phần PCA đã ẩn danh; chỉ `Time` và `Amount` (EUR) giữ nguyên.

## 1. Tóm tắt

- Bốn mô hình được so sánh trên cùng 283,726 giao dịch (sau khi bỏ dòng trùng), 473 gian lận (0.167%, mất cân bằng ~1:599), chia theo thời gian.
- **Random Forest** tốt nhất: PR-AUC **0.776** (KTC 95% 0.67–0.88), ROC-AUC 0.981, TPR 75.0% khi FPR được giới hạn ở 0,1%.
- Mô hình không giám sát tốt nhất (Autoencoder) chỉ đạt PR-AUC 0.264: phát hiện được "bất thường" nhưng nhiều giao dịch bất thường lại hợp lệ.
- Model production **XGBoost** (PR-AUC 0.751) với `threshold.strategy = cost`: TPR **75.0%**, FPR **0.028%** (2.8 báo nhầm / 10.000 giao dịch hợp lệ), precision 76.5%, chặn 61.5% giá trị gian lận.
- Độ trễ suy luận 1 giao dịch: XGBoost 11.99 ms; toàn bộ API p50 ≈ 0.84 ms (yêu cầu < 50 ms).

## 2. Dữ liệu và thiết lập thí nghiệm

| Tập | Số giao dịch | Số gian lận | Tỉ lệ gian lận | Khoảng thời gian (giờ) |
|---|---:|---:|---:|---|
| Train | 198,608 | 366 | 0.184% | 0.0 → 36.9 |
| Validation | 42,559 | 55 | 0.129% | 36.9 → 42.0 |
| Test | 42,559 | 52 | 0.122% | 42.0 → 48.0 |

- 30 feature: V1–V28, `log(1 + Amount)`, giờ trong ngày suy từ `Time` (cùng hàm biến đổi `features/transform.py` cho training và serving).
- Chia theo thời gian (không xáo trộn) để mô phỏng đúng việc dự đoán tương lai.
- Ngưỡng luôn được chọn trên **validation** và đo trên **test**.
- PR-AUC (AUPRC) là thước đo chính: với dữ liệu mất cân bằng nặng, ROC-AUC dễ cao giả tạo vì số giao dịch hợp lệ (TN) quá lớn.

## 3. So sánh bốn mô hình

| Mô hình | Loại | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | TPR @ FPR 1% | Train (s) | Latency 1 GD (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | Có giám sát | **0.776** | 0.67–0.88 | 0.981 | 75.0% | 84.6% | 84.6% | 10.6 | 6.90 |
| XGBoost | Có giám sát | **0.751** | 0.64–0.86 | 0.981 | 75.0% | 78.8% | 78.8% | 0.9 | 11.99 |
| Autoencoder | Không giám sát | **0.264** | 0.17–0.39 | 0.936 | 36.5% | 59.6% | 65.4% | 4.5 | 2.93 |
| Isolation Forest | Không giám sát | **0.096** | 0.06–0.15 | 0.945 | 0.0% | 46.2% | 59.6% | 0.8 | 7.34 |

*TPR @ FPR x: ngưỡng chọn trên validation sao cho FPR ≤ x, sau đó đo TPR thực tế trên test. KTC 95%: khoảng tin cậy bootstrap của PR-AUC (test chỉ có 52 gian lận); chênh lệch nằm trong KTC chồng lấp không có ý nghĩa thống kê.*

Tại ngưỡng tối ưu F1 (chọn trên validation):

| Mô hình | Precision | Recall (TPR) | FPR | F1 | % giá trị gian lận chặn được |
|---|---:|---:|---:|---:|---:|
| Random Forest | 92.9% | 75.0% | 0.007% | 0.830 | 61.5% |
| XGBoost | 79.6% | 75.0% | 0.024% | 0.772 | 61.5% |
| Autoencoder | 46.0% | 44.2% | 0.064% | 0.451 | 11.0% |
| Isolation Forest | 12.1% | 57.7% | 0.513% | 0.200 | 49.9% |

![ROC](figures/roc_log_fpr.png)

![Precision-Recall](figures/precision_recall.png)

## 4. Xử lý mất cân bằng lớp (XGBoost)

| Chiến lược | Số mẫu train | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | Brier | Điểm TB giao dịch hợp lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Không xử lý (scale_pos_weight=1) | 198,608 | 0.751 | 0.64–0.86 | 0.981 | 75.0% | 78.8% | 0.00041 | 0.00053 |
| Trọng số lớp (scale_pos_weight=542) | 198,608 | 0.757 | 0.65–0.87 | 0.971 | 75.0% | 78.8% | 0.00057 | 0.00114 |
| Undersampling 1:20 | 7,686 | 0.754 | 0.65–0.87 | 0.977 | 73.1% | 78.8% | 0.00170 | 0.00855 |

- **Trọng số lớp (scale_pos_weight=542)**: PR-AUC +0.007 so với không xử lý (khoảng tin cậy chồng lấp → không khác biệt có ý nghĩa); điểm trung bình của giao dịch hợp lệ 0.00053 → 0.00114 (×2.2).
- **Undersampling 1:20**: PR-AUC +0.004 so với không xử lý (khoảng tin cậy chồng lấp → không khác biệt có ý nghĩa); điểm trung bình của giao dịch hợp lệ 0.00053 → 0.00855 (×16.1).
- Điểm số bị phóng đại thì ngưỡng DECLINE cố định (0,9) mất ý nghĩa nếu không hiệu chỉnh lại xác suất; production giữ `scale_pos_weight = 1` và xử lý mất cân bằng ở **bước chọn ngưỡng** (mục 5) cùng PR-AUC làm metric early-stopping.

## 5. Tối ưu hóa FPR/TPR (model production: XGBoost)

### 5.1 Các chiến lược chọn ngưỡng

| Chiến lược (chọn trên validation) | Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | Cảnh báo / ngày | % giá trị chặn | Chi phí test (EUR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tối đa F1 | 0.159 | 75.0% | 0.024% | 79.6% | 2.4 | 197.2 | 61.5% | 2,472 |
| FPR ≤ 0.1% | 0.041 | 75.0% | 0.085% | 52.0% | 8.5 | 301.8 | 61.5% | 2,732 |
| FPR ≤ 0.5% | 0.011 | 78.8% | 0.433% | 18.2% | 43.3 | 905.4 | 61.7% | 4,202 |
| TPR ≥ 80% | 0.160 | 75.0% | 0.024% | 79.6% | 2.4 | 197.2 | 61.5% | 2,472 |
| Tối thiểu chi phí (FP = 10 EUR) ✅ | 0.124 | 75.0% | 0.028% | 76.5% | 2.8 | 205.2 | 61.5% | 2,492 |

Chi phí = tiền gian lận bị bỏ lọt + 10 EUR × số báo nhầm (chi phí review + phiền hà khách hàng). ✅ = cấu hình đang dùng trong production.

![Threshold trade-off](figures/threshold_tradeoff.png)

### 5.2 Bảng điểm vận hành theo ngưỡng (test)

| Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | % giá trị chặn |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 75.0% | 0.216% | 29.8% | 21.6 | 61.5% |
| 0.05 | 75.0% | 0.073% | 55.7% | 7.3 | 61.5% |
| 0.10 | 75.0% | 0.033% | 73.6% | 3.3 | 61.5% |
| 0.20 | 73.1% | 0.019% | 82.6% | 1.9 | 61.5% |
| 0.30 | 73.1% | 0.016% | 84.4% | 1.6 | 61.5% |
| 0.40 | 69.2% | 0.009% | 90.0% | 0.9 | 60.8% |
| 0.50 | 69.2% | 0.005% | 94.7% | 0.5 | 60.8% |
| 0.60 | 69.2% | 0.005% | 94.7% | 0.5 | 60.8% |
| 0.70 | 67.3% | 0.002% | 97.2% | 0.2 | 56.8% |
| 0.80 | 59.6% | 0.002% | 96.9% | 0.2 | 50.6% |
| 0.90 | 34.6% | 0.000% | 100.0% | 0.0 | 47.4% |
| 0.95 | 11.5% | 0.000% | 100.0% | 0.0 | 29.0% |

### 5.3 Độ nhạy theo chi phí của một báo nhầm

| Chi phí 1 báo nhầm (EUR) | Ngưỡng tối ưu | TPR | FPR | Precision |
|---:|---:|---:|---:|---:|
| 2 | 0.124 | 75.0% | 0.028% | 76.5% |
| 5 | 0.124 | 75.0% | 0.028% | 76.5% |
| 10 | 0.124 | 75.0% | 0.028% | 76.5% |
| 25 | 0.124 | 75.0% | 0.028% | 76.5% |
| 50 | 0.124 | 75.0% | 0.028% | 76.5% |
| 100 | 0.124 | 75.0% | 0.028% | 76.5% |

![Cost curve](figures/cost_curve.png)

## 6. Độ trễ của service (yêu cầu < 50 ms)

Đo bằng `scripts/benchmark_latency.py`: request HTTP thật tới `/v1/predict` (biến đổi feature + XGBoost + SHAP), client chạy trên cùng máy.

| Client đồng thời | Worker | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server p99 (ms) | Đạt < 50 ms (p99) |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 4 | 1119 | 0.8 | 1.1 | 1.3 | 0.7 | ✅ |
| 4 | 4 | 2075 | 1.8 | 2.8 | 3.3 | 1.1 | ✅ |
| 8 | 4 | 2323 | 3.2 | 5.2 | 7.3 | 1.4 | ✅ |

## 7. Kết luận & khuyến nghị cấu hình

- Mô hình có giám sát vượt xa không giám sát (PR-AUC 0.776 so với 0.264), dù ROC-AUC chỉ chênh 0.046: ROC-AUC gây hiểu lầm khi gian lận chỉ ~0,17%, nên PR-AUC là thước đo chính.
- Random Forest nhỉnh hơn XGBoost (0.776 so với 0.751) nhưng khoảng tin cậy chồng lấp, nên không có bằng chứng để đổi model production; XGBoost vẫn được ưu tiên vì suy luận nhanh hơn và có giải thích SHAP gốc.
- Trọng số lớp / undersampling không cải thiện PR-AUC có ý nghĩa nhưng làm xác suất kém hiệu chỉnh hơn (Brier 0.00041 → tới 0.00170): giữ `scale_pos_weight = 1` và xử lý mất cân bằng ở bước chọn ngưỡng.
- Trên test, chiến lược rẻ nhất là **Tối đa F1** (2,472 EUR). Validation chỉ có 55 gian lận nên ngưỡng chọn được nhạy với vài mẫu; khi có thêm dữ liệu production đã gán nhãn, cửa sổ validation dài hơn sẽ cho ngưỡng ổn định hơn.
- **Hai ngưỡng:** `REVIEW` theo chiến lược tối thiểu chi phí (hoặc FPR mục tiêu nếu đội review có năng lực giới hạn); `DECLINE` ở 0,9 để chỉ tự động từ chối các ca gần như chắc chắn. Khi chi phí báo nhầm thay đổi, dịch ngưỡng theo bảng 5.3: chỉ cần sửa `configs/config.yaml` và retrain.
- Theo dõi TPR/FPR thực tế từ nhãn phản hồi (`/v1/feedback`); auto-retrain khi recall < 60% hoặc FPR > 3%.
